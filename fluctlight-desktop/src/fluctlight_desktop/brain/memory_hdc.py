"""Drift-free Torchhd (10,000-D) episodic memory with text binding, sequence chaining, and strict schema safety."""

from __future__ import annotations

from dataclasses import dataclass
import time
import torch
import torch.nn.functional as F
import torchhd


ROLE_ORDER = ("vis", "txt", "app", "time", "mood")  # order of the bound pairs in encode_episode
# Large keys regenerated from a CPU seed (device independent) instead of being written on every save.
REGENERATED_KEYS = ("proj_vis", "proj_txt")


def _plain(t: torch.Tensor) -> torch.Tensor:
    """Strip torchhd tensor subclasses so checkpoints load with torch.load(weights_only=True)."""
    return t.detach().cpu().as_subclass(torch.Tensor)


def _fingerprint(t: torch.Tensor) -> list[float]:
    x = _plain(t).double().flatten()
    return [float(x.sum()), float(x.abs().sum()), float((x * x).sum())] + [float(v) for v in x[:8]]


class SchemaMismatchError(ValueError):
    """Raised when checkpoint HDC schema dimensions do not match active runtime configuration."""


@dataclass
class MemoryRecall:
    novelty: float
    top_similarity: float
    top_episode: dict[str, object] | None
    memory_count: int
    query_hv: torch.Tensor


class HyperdimensionalMemory:
    """10,000-D MAP hypervector memory keyed on frozen L0 encoders (zero representation drift)."""

    SCHEMA_VERSION = 3  # v3: projection keys regenerated from seed (fingerprint-checked); v2 still loadable

    def __init__(
        self,
        vis_dim: int = 768,
        text_dim: int = 512,
        hdc_dim: int = 10000,
        max_episodes: int = 2000,
        write_novelty_threshold: float = 0.32,
        write_vfe_z_threshold: float = 1.4,
        consolidation_merge_sim: float = 0.85,
        sequence_chain_weight: float = 0.22,
        vision_model: str = "google/siglip2-base-patch16-224",
        text_model: str = "cl-nagoya/ruri-v3-130m",
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.vis_dim = vis_dim
        self.text_dim = text_dim
        self.hdc_dim = hdc_dim
        self.max_episodes = max_episodes
        self.write_novelty_threshold = write_novelty_threshold
        self.write_vfe_z_threshold = write_vfe_z_threshold
        self.consolidation_merge_sim = consolidation_merge_sim
        self.sequence_chain_weight = sequence_chain_weight
        self.vision_model = vision_model
        self.text_model = text_model
        self.device = torch.device(device)
        self.seed = seed

        gen_v = torch.Generator(device="cpu").manual_seed(seed + 101)
        self.proj_vis = torch.randn((vis_dim, hdc_dim), generator=gen_v, dtype=torch.float32).to(self.device)
        gen_t = torch.Generator(device="cpu").manual_seed(seed + 102)
        self.proj_txt = torch.randn((text_dim, hdc_dim), generator=gen_t, dtype=torch.float32).to(self.device)

        torch.manual_seed(seed + 202)
        roles = torchhd.random(5, hdc_dim, vsa="MAP", device=self.device, dtype=torch.float32)
        self.role_vis = roles[0]
        self.role_txt = roles[1]
        self.role_app = roles[2]
        self.role_time = roles[3]
        self.role_mood = roles[4]

        self.time_buckets = torchhd.random(24, hdc_dim, vsa="MAP", device=self.device, dtype=torch.float32)
        self.mood_basis = torchhd.random(4, hdc_dim, vsa="MAP", device=self.device, dtype=torch.float32)

        self.app_codebook: dict[str, torch.Tensor] = {}
        self.context_prototypes: dict[str, torch.Tensor] = {}

        self.episodes_hv = torch.empty((0, hdc_dim), dtype=torch.float32, device=self.device)
        self.episodes_meta: list[dict[str, object]] = []
        self.prev_episode_hv: torch.Tensor | None = None
        self._next_uid: int = 1

    def _bipolar_sign(self, x: torch.Tensor) -> torch.Tensor:
        signed = torch.sign(x)
        return torch.where(signed == 0, torch.ones_like(signed), signed)

    def _get_app_hv(self, app_name: str) -> torch.Tensor:
        key = app_name.strip().lower() or "unknown"
        if key not in self.app_codebook:
            app_seed = abs(hash(key)) % (2**31 - 1)
            gen_state = torch.get_rng_state()
            torch.manual_seed(app_seed)
            hv = torchhd.random(1, self.hdc_dim, vsa="MAP", device="cpu", dtype=torch.float32)[0]
            torch.set_rng_state(gen_state)
            self.app_codebook[key] = hv.to(self.device)
        return self.app_codebook[key]

    def _encode_mood_hv(self, mood_vec: torch.Tensor) -> torch.Tensor:
        m = mood_vec.to(device=self.device, dtype=torch.float32).view(4)
        weights = (m * 2.0 - 1.0).unsqueeze(1)
        return self._bipolar_sign(torch.sum(weights * self.mood_basis, dim=0))

    @torch.no_grad()
    def encode_episode(
        self,
        z_vis: torch.Tensor,
        z_txt: torch.Tensor,
        app_name: str,
        hour: int,
        mood_vec: torch.Tensor,
    ) -> torch.Tensor:
        vis_raw = z_vis.to(device=self.device, dtype=torch.float32).view(1, self.vis_dim) @ self.proj_vis
        txt_raw = z_txt.to(device=self.device, dtype=torch.float32).view(1, self.text_dim) @ self.proj_txt
        hv_vis = self._bipolar_sign(vis_raw.squeeze(0))
        hv_txt = self._bipolar_sign(txt_raw.squeeze(0))
        hv_app = self._get_app_hv(app_name)
        hv_time = self.time_buckets[int(hour) % 24]
        hv_mood = self._encode_mood_hv(mood_vec)

        bound = torch.stack(
            [
                torchhd.bind(self.role_vis, hv_vis),
                torchhd.bind(self.role_txt, hv_txt),
                torchhd.bind(self.role_app, hv_app),
                torchhd.bind(self.role_time, hv_time),
                torchhd.bind(self.role_mood, hv_mood),
            ],
            dim=0,
        )
        ep = F.normalize(torchhd.bundle_sequence(bound), dim=0, eps=1e-8)

        # Temporal sequence chaining via circular permutation of previous episode HV
        if self.prev_episode_hv is not None and self.sequence_chain_weight > 0.0:
            chained = torchhd.permute(self.prev_episode_hv, shifts=1)
            ep = F.normalize(
                (1.0 - self.sequence_chain_weight) * ep + self.sequence_chain_weight * chained,
                dim=0,
                eps=1e-8,
            )
        return ep

    @torch.no_grad()
    def query(
        self,
        z_vis: torch.Tensor,
        z_txt: torch.Tensor,
        app_name: str,
        hour: int,
        mood_vec: torch.Tensor,
    ) -> MemoryRecall:
        q_hv = self.encode_episode(z_vis, z_txt, app_name, hour, mood_vec)

        key = app_name.strip().lower() or "unknown"
        proto_sim = 0.0
        if key in self.context_prototypes:
            proto = F.normalize(self.context_prototypes[key], dim=0, eps=1e-8)
            proto_sim = float(torch.dot(q_hv, proto).item())

        top_sim = 0.0
        top_ep: dict[str, object] | None = None
        if self.episodes_hv.shape[0] > 0:
            sims = torch.mv(self.episodes_hv, q_hv)
            best_val, best_idx = torch.max(sims, dim=0)
            top_sim = float(best_val.item())
            if top_sim > 0.18:
                top_ep = self.episodes_meta[int(best_idx.item())]

        familiarity = max(0.0, max(top_sim, proto_sim))
        novelty = max(0.0, min(1.0, 1.0 - familiarity))
        return MemoryRecall(
            novelty=novelty,
            top_similarity=top_sim,
            top_episode=top_ep,
            memory_count=int(self.episodes_hv.shape[0]),
            query_hv=q_hv,
        )

    @torch.no_grad()
    def write_episode(
        self,
        hv: torch.Tensor,
        app_name: str,
        window_title: str,
        mood_label: str,
        vfe_z: float,
        summary: str,
        salience: float = 1.0,
        force: bool = False,
    ) -> bool:
        hv_norm = F.normalize(hv.to(device=self.device, dtype=torch.float32), dim=0, eps=1e-8)

        if not force and self.episodes_hv.shape[0] > 0:
            last_sim = float(torch.dot(self.episodes_hv[-1], hv_norm).item())
            if last_sim > 0.92 and abs(vfe_z) < 2.0:
                return False

        self.episodes_hv = torch.cat([self.episodes_hv, hv_norm.unsqueeze(0)], dim=0)
        self.episodes_meta.append(
            {
                "timestamp": time.time(),
                "app_name": app_name,
                "window_title": window_title,
                "mood_label": mood_label,
                "vfe_z": round(float(vfe_z), 3),
                "summary": summary,
                "salience": float(salience),
                "reinforcements": 1,
                "uid": self._next_uid,
                "protected": False,
            }
        )
        self._next_uid += 1
        self.prev_episode_hv = hv_norm.detach()

        key = app_name.strip().lower() or "unknown"
        if key not in self.context_prototypes:
            self.context_prototypes[key] = hv_norm.clone()
        else:
            self.context_prototypes[key] = F.normalize(
                torchhd.bundle(self.context_prototypes[key], hv_norm), dim=0, eps=1e-8
            )

        if self.episodes_hv.shape[0] > self.max_episodes:
            self.consolidate_sleep()
        return True

    @torch.no_grad()
    def maybe_remember(
        self,
        recall: MemoryRecall,
        app_name: str,
        window_title: str,
        mood_label: str,
        vfe_z: float,
        app_switched: bool,
        plasticity_gain: float = 1.0,
        spoke: bool = False,
        summary: str | None = None,
    ) -> bool:
        should_write = (
            recall.memory_count == 0
            or recall.novelty >= self.write_novelty_threshold
            or vfe_z >= self.write_vfe_z_threshold
            or app_switched
            or spoke
        )
        if not should_write:
            return False

        salience = (1.0 + max(0.0, vfe_z) * 0.5 + (0.8 if spoke else 0.0)) * max(0.5, plasticity_gain)
        text = summary or f"{app_name} ({window_title[:48]}) / {mood_label}"
        return self.write_episode(
            hv=recall.query_hv,
            app_name=app_name,
            window_title=window_title,
            mood_label=mood_label,
            vfe_z=vfe_z,
            summary=text,
            salience=salience,
        )

    @torch.no_grad()
    def consolidate_sleep(self) -> dict[str, int]:
        """Merge near-duplicate episodes via torchhd.bundle and retain highest-salience memories."""
        n = int(self.episodes_hv.shape[0])
        if n <= 1:
            return {"before": n, "after": n, "merged_count": 0}

        sim_matrix = self.episodes_hv @ self.episodes_hv.t()
        visited = [False] * n
        new_hvs: list[torch.Tensor] = []
        new_meta: list[dict[str, object]] = []
        merged_count = 0

        protected = [bool(m.get("protected", False)) for m in self.episodes_meta]
        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            cluster_indices = [i]
            if not protected[i]:
                matches = torch.nonzero(sim_matrix[i] > self.consolidation_merge_sim, as_tuple=False).view(-1).tolist()
                for j in matches:
                    if not visited[j] and not protected[j]:
                        visited[j] = True
                        cluster_indices.append(j)

            if len(cluster_indices) == 1:
                new_hvs.append(self.episodes_hv[i])
                new_meta.append(dict(self.episodes_meta[i]))
            else:
                merged_count += len(cluster_indices) - 1
                # multiset (plain superposition): bundle_sequence would permute members by position
                bundled = torchhd.multiset(self.episodes_hv[cluster_indices])
                new_hvs.append(F.normalize(bundled, dim=0, eps=1e-8))
                best_idx = max(cluster_indices, key=lambda idx: float(self.episodes_meta[idx].get("salience", 1.0)))
                rep = dict(self.episodes_meta[best_idx])
                rep["salience"] = sum(float(self.episodes_meta[idx].get("salience", 1.0)) for idx in cluster_indices)
                rep["reinforcements"] = sum(int(self.episodes_meta[idx].get("reinforcements", 1)) for idx in cluster_indices)
                new_meta.append(rep)

        if len(new_hvs) > self.max_episodes:
            ranked = sorted(
                range(len(new_meta)),
                key=lambda k: (
                    bool(new_meta[k].get("protected", False)),
                    float(new_meta[k].get("salience", 1.0)),
                    float(new_meta[k].get("timestamp", 0.0)),
                ),
                reverse=True,
            )[: max(self.max_episodes, sum(1 for m in new_meta if m.get("protected")))]
            ranked.sort()
            new_hvs = [new_hvs[k] for k in ranked]
            new_meta = [new_meta[k] for k in ranked]

        self.episodes_hv = torch.stack(new_hvs, dim=0) if new_hvs else torch.empty((0, self.hdc_dim), dtype=torch.float32, device=self.device)
        self.episodes_meta = new_meta
        if self.episodes_hv.shape[0] > 0:
            self.prev_episode_hv = self.episodes_hv[-1].detach()
        return {"before": n, "after": len(new_meta), "merged_count": merged_count}

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "hdc_dim": self.hdc_dim,
            "vis_dim": self.vis_dim,
            "text_dim": self.text_dim,
            "vision_model": self.vision_model,
            "text_model": self.text_model,
            "seed": self.seed,
            "regenerated_fingerprints": {k: _fingerprint(getattr(self, k)) for k in REGENERATED_KEYS},
            "role_vis": _plain(self.role_vis),
            "role_txt": _plain(self.role_txt),
            "role_app": _plain(self.role_app),
            "role_time": _plain(self.role_time),
            "role_mood": _plain(self.role_mood),
            "time_buckets": _plain(self.time_buckets),
            "mood_basis": _plain(self.mood_basis),
            "app_codebook": {k: _plain(v) for k, v in self.app_codebook.items()},
            "context_prototypes": {k: _plain(v) for k, v in self.context_prototypes.items()},
            "episodes_hv": _plain(self.episodes_hv).to(torch.float16),
            "episodes_meta": [dict(m) for m in self.episodes_meta],
            "prev_episode_hv": _plain(self.prev_episode_hv) if self.prev_episode_hv is not None else None,
            "next_uid": self._next_uid,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Strictly verify schema integrity so vectors and metadata can NEVER misalign (Bug I fix)."""
        version = int(state.get("schema_version", 0))
        if version not in (2, self.SCHEMA_VERSION):
            raise SchemaMismatchError(
                f"Expected HDC schema_version={self.SCHEMA_VERSION} (or legacy 2), got {state.get('schema_version')}"
            )
        if int(state.get("hdc_dim", -1)) != self.hdc_dim:
            raise SchemaMismatchError(f"Expected hdc_dim={self.hdc_dim}, got {state.get('hdc_dim')}")
        if int(state.get("vis_dim", -1)) != self.vis_dim or int(state.get("text_dim", -1)) != self.text_dim:
            raise SchemaMismatchError("L0 embedding dimension mismatch in checkpoint")

        eps = state.get("episodes_hv")
        meta = state.get("episodes_meta")
        if not isinstance(eps, torch.Tensor) or not isinstance(meta, list):
            raise SchemaMismatchError("Missing episodes_hv or episodes_meta in checkpoint")
        if eps.ndim != 2 or eps.shape[1] != self.hdc_dim or eps.shape[0] != len(meta):
            raise SchemaMismatchError(
                f"Corrupted episodes alignment: hv shape={getattr(eps, 'shape', None)} vs meta len={len(meta)}"
            )

        # Projection keys: stored in v2 files; in v3 regenerated from the seed and verified by fingerprint
        fps = state.get("regenerated_fingerprints")
        for attr in REGENERATED_KEYS:
            val = state.get(attr)
            if isinstance(val, torch.Tensor):
                if val.shape != getattr(self, attr).shape:
                    raise SchemaMismatchError(f"Tensor shape mismatch for {attr}")
                setattr(self, attr, _plain(val).to(device=self.device, dtype=torch.float32))
            else:
                saved = (fps or {}).get(attr) if isinstance(fps, dict) else None
                cur = _fingerprint(getattr(self, attr))
                if saved is None or len(saved) != len(cur) or any(
                    abs(a - b) > 1e-9 * max(1.0, abs(a)) for a, b in zip(saved, cur)
                ):
                    raise SchemaMismatchError(
                        f"Regenerated {attr} does not match the checkpoint (seed {state.get('seed')} vs {self.seed})"
                    )
        for attr in ("role_vis", "role_txt", "role_app", "role_time", "role_mood", "time_buckets", "mood_basis"):
            val = state.get(attr)
            if not isinstance(val, torch.Tensor) or val.shape != getattr(self, attr).shape:
                raise SchemaMismatchError(f"Tensor shape mismatch for {attr}")
            setattr(self, attr, _plain(val).to(device=self.device, dtype=torch.float32))

        cb = state.get("app_codebook")
        if isinstance(cb, dict):
            self.app_codebook = {k: _plain(v).to(device=self.device, dtype=torch.float32) for k, v in cb.items()}
        protos = state.get("context_prototypes")
        if isinstance(protos, dict):
            self.context_prototypes = {k: _plain(v).to(device=self.device, dtype=torch.float32) for k, v in protos.items()}

        eps = _plain(eps)
        self.episodes_hv = (
            eps.to(device=self.device, dtype=torch.float32)
            if eps.shape[0] > 0
            else torch.empty((0, self.hdc_dim), dtype=torch.float32, device=self.device)
        )
        self.episodes_meta = [dict(m) for m in meta]
        # Stable uids for the memory explorer (v2.0 episodes carry none)
        next_uid = int(state.get("next_uid", 1))
        for m in self.episodes_meta:
            if not isinstance(m.get("uid"), int):
                m["uid"] = next_uid
                next_uid += 1
            m.setdefault("protected", False)
            next_uid = max(next_uid, int(m["uid"]) + 1)
        self._next_uid = next_uid
        prev = state.get("prev_episode_hv")
        if isinstance(prev, torch.Tensor) and prev.shape == (self.hdc_dim,):
            self.prev_episode_hv = prev.to(device=self.device, dtype=torch.float32)
        elif self.episodes_hv.shape[0] > 0:
            self.prev_episode_hv = self.episodes_hv[-1].detach()

    # ------------------------------------------------------------------ memory explorer API
    def _index_of(self, uid: int) -> int | None:
        for i, m in enumerate(self.episodes_meta):
            if int(m.get("uid", -1)) == int(uid):
                return i
        return None

    def list_episodes(self) -> list[dict[str, object]]:
        return [dict(m) for m in self.episodes_meta]

    def search_keyword(self, keyword: str, limit: int = 100) -> list[dict[str, object]]:
        kw = (keyword or "").strip().lower()
        if not kw:
            return self.list_episodes()[-limit:]
        out = []
        for m in self.episodes_meta:
            hay = " ".join(str(m.get(k, "")) for k in ("summary", "window_title", "app_name", "mood_label")).lower()
            if kw in hay:
                out.append(dict(m))
        return out[-limit:]

    @torch.no_grad()
    def search_by_text(self, z_txt: torch.Tensor, top_k: int = 20) -> list[tuple[dict[str, object], float]]:
        """HDC unbinding query: probe = role_txt (x) sign(P_txt z) is compared with every stored bundle."""
        if self.episodes_hv.shape[0] == 0:
            return []
        txt_raw = z_txt.to(device=self.device, dtype=torch.float32).view(1, self.text_dim) @ self.proj_txt
        probe = torchhd.bind(self.role_txt, self._bipolar_sign(txt_raw.squeeze(0)))
        # encode_episode bundles with bundle_sequence, which rolls item i by (n - 1 - i)
        probe = torchhd.permute(probe, shifts=len(ROLE_ORDER) - 1 - ROLE_ORDER.index("txt"))
        probe = F.normalize(probe.as_subclass(torch.Tensor), dim=0, eps=1e-8)
        sims = torch.mv(self.episodes_hv.as_subclass(torch.Tensor), probe)
        k = min(int(top_k), int(sims.shape[0]))
        vals, idxs = torch.topk(sims, k)
        return [(dict(self.episodes_meta[int(i)]), float(v)) for v, i in zip(vals.tolist(), idxs.tolist())]

    def set_protected(self, uid: int, protected: bool) -> bool:
        idx = self._index_of(uid)
        if idx is None:
            return False
        self.episodes_meta[idx]["protected"] = bool(protected)
        return True

    def delete_episode(self, uid: int) -> bool:
        """Delete one episode by uid. Protected episodes are refused (unprotect first)."""
        idx = self._index_of(uid)
        if idx is None or bool(self.episodes_meta[idx].get("protected", False)):
            return False
        keep = [i for i in range(self.episodes_hv.shape[0]) if i != idx]
        self.episodes_hv = (
            self.episodes_hv[keep]
            if keep
            else torch.empty((0, self.hdc_dim), dtype=torch.float32, device=self.device)
        )
        app_key = str(self.episodes_meta[idx].get("app_name", "")).strip().lower() or "unknown"
        del self.episodes_meta[idx]
        # Rebuild that app's context prototype so the deleted episode leaves no trace there
        same_app = [
            i for i, m in enumerate(self.episodes_meta)
            if (str(m.get("app_name", "")).strip().lower() or "unknown") == app_key
        ]
        if same_app:
            self.context_prototypes[app_key] = F.normalize(
                torch.sum(self.episodes_hv[same_app], dim=0), dim=0, eps=1e-8
            )
        else:
            self.context_prototypes.pop(app_key, None)
        if self.episodes_hv.shape[0] > 0:
            self.prev_episode_hv = self.episodes_hv[-1].detach()
        else:
            self.prev_episode_hv = None
        return True
