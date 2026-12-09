"""Shared-Projection HDC Causal Graph & Self-Competence Ledger — strict IEEE FP32.

Reuses HyperdimensionalMemory's existing `proj_vis`, `proj_txt`, and `app_codebook` by reference
(zero duplicate projection matrices; < 1 MB additional GPU VRAM).

Stores up to 512 causal triples (cause, action, effect) as normalized MAP hypervectors in FP32 CPU RAM
(0 MB GPU VRAM for the edge bank) and tracks self-competence across up to 64 context clusters.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import torch
import torch.nn.functional as F
import torchhd

from fluctlight_desktop.brain.memory_hdc import HyperdimensionalMemory


@dataclass
class CausalTripleMatch:
    similarity: float
    unbind_effect_hv: torch.Tensor
    meta: dict[str, object]


@dataclass
class CompetenceEntry:
    cluster: str
    pred_err_ema: float = 0.30
    accept_alpha: float = 1.0
    accept_beta: float = 1.0
    misrecognitions: int = 0
    visits: int = 0
    last_ts: float = 0.0

    @property
    def acceptance_mean(self) -> float:
        return self.accept_alpha / max(1e-6, self.accept_alpha + self.accept_beta)

    @property
    def competence(self) -> float:
        err_score = max(0.0, min(1.0, 1.0 - self.pred_err_ema))
        penalty = min(0.4, 0.05 * self.misrecognitions)
        return max(0.0, min(1.0, 0.55 * err_score + 0.45 * self.acceptance_mean - penalty))


class SelfCompetenceLedger:
    """Tracks prediction-error EMA, intervention acceptance Beta(a,b), and misrecognition corrections."""

    def __init__(self, max_clusters: int = 64, ema_alpha: float = 0.15) -> None:
        self.max_clusters = int(max_clusters)
        self.ema_alpha = float(ema_alpha)
        self.entries: dict[str, CompetenceEntry] = {}

    def _get_or_create(self, cluster: str) -> CompetenceEntry:
        key = (cluster or "unknown").strip().lower()[:64]
        if key not in self.entries:
            if len(self.entries) >= self.max_clusters:
                oldest = min(self.entries.items(), key=lambda kv: kv[1].last_ts)[0]
                del self.entries[oldest]
            self.entries[key] = CompetenceEntry(cluster=key, last_ts=time.time())
        return self.entries[key]

    def update_prediction_error(self, cluster: str, pred_err: float) -> float:
        e = self._get_or_create(cluster)
        e.pred_err_ema = (1.0 - self.ema_alpha) * e.pred_err_ema + self.ema_alpha * float(pred_err)
        e.visits += 1
        e.last_ts = time.time()
        return e.competence

    def record_intervention(self, cluster: str, accepted: bool) -> float:
        e = self._get_or_create(cluster)
        if accepted:
            e.accept_alpha += 1.0
        else:
            e.accept_beta += 1.0
        e.last_ts = time.time()
        return e.competence

    def record_misrecognition(self, cluster: str) -> float:
        e = self._get_or_create(cluster)
        e.misrecognitions += 1
        e.last_ts = time.time()
        return e.competence

    def competence_score(self, cluster: str) -> float:
        key = (cluster or "unknown").strip().lower()[:64]
        e = self.entries.get(key)
        return e.competence if e is not None else 0.5

    def global_competence(self) -> float:
        if not self.entries:
            return 0.5
        return float(sum(e.competence for e in self.entries.values()) / len(self.entries))

    def state_dict(self) -> dict[str, object]:
        return {
            "entries": {
                k: {
                    "pred_err_ema": v.pred_err_ema,
                    "accept_alpha": v.accept_alpha,
                    "accept_beta": v.accept_beta,
                    "misrecognitions": v.misrecognitions,
                    "visits": v.visits,
                    "last_ts": v.last_ts,
                }
                for k, v in self.entries.items()
            }
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not state:
            return
        raw = state.get("entries", {})
        if not isinstance(raw, dict):
            return
        self.entries.clear()
        for k, v in raw.items():
            if isinstance(v, dict):
                self.entries[str(k)] = CompetenceEntry(
                    cluster=str(k),
                    pred_err_ema=float(v.get("pred_err_ema", 0.30)),
                    accept_alpha=float(v.get("accept_alpha", 1.0)),
                    accept_beta=float(v.get("accept_beta", 1.0)),
                    misrecognitions=int(v.get("misrecognitions", 0)),
                    visits=int(v.get("visits", 0)),
                    last_ts=float(v.get("last_ts", 0.0)),
                )


class CausalSelfGraph:
    """Shared-projection 10,000-D MAP HDC causal graph (max 512 edges) + SelfCompetenceLedger."""

    def __init__(
        self,
        memory_hdc: HyperdimensionalMemory,
        max_edges: int = 512,
        max_competence_clusters: int = 64,
        ema_alpha: float = 0.15,
        seed: int = 42,
    ) -> None:
        # Share projections by reference — zero duplicate matrices!
        self.memory_hdc = memory_hdc
        self.proj_vis = memory_hdc.proj_vis
        self.proj_txt = memory_hdc.proj_txt
        self.app_codebook = memory_hdc.app_codebook
        self.hdc_dim = memory_hdc.hdc_dim
        self.max_edges = int(max_edges)

        # Compact role & action vectors on CPU (strict FP32, 0 extra GPU VRAM!)
        gen_state = torch.get_rng_state()
        torch.manual_seed(seed + 808)
        roles = torchhd.random(3, self.hdc_dim, vsa="MAP", device="cpu", dtype=torch.float32)
        self.role_cause = roles[0].as_subclass(torch.Tensor)
        self.role_action = roles[1].as_subclass(torch.Tensor)
        self.role_effect = roles[2].as_subclass(torch.Tensor)
        self.action_hvs = torchhd.random(8, self.hdc_dim, vsa="MAP", device="cpu", dtype=torch.float32).as_subclass(torch.Tensor)
        torch.set_rng_state(gen_state)

        self.edges_hv = torch.empty((0, self.hdc_dim), dtype=torch.float32, device="cpu")
        self.edges_meta: list[dict[str, object]] = []
        self.competence = SelfCompetenceLedger(max_clusters=max_competence_clusters, ema_alpha=ema_alpha)

    @staticmethod
    def _bipolar(x: torch.Tensor) -> torch.Tensor:
        s = torch.sign(x)
        return torch.where(s == 0, torch.ones_like(s), s)

    @torch.no_grad()
    def encode_visual(self, z_vis: torch.Tensor) -> torch.Tensor:
        """Encode 768-D visual vector using shared memory_hdc.proj_vis -> CPU bipolar 10,000-D FP32."""
        v = z_vis.detach().to(device=self.proj_vis.device, dtype=torch.float32).view(1, -1)
        hv = self._bipolar((v @ self.proj_vis).squeeze(0)).cpu()
        return hv

    @torch.no_grad()
    def encode_text(self, z_txt: torch.Tensor) -> torch.Tensor:
        """Encode 512-D text vector using shared memory_hdc.proj_txt -> CPU bipolar 10,000-D FP32."""
        t = z_txt.detach().to(device=self.proj_txt.device, dtype=torch.float32).view(1, -1)
        hv = self._bipolar((t @ self.proj_txt).squeeze(0)).cpu()
        return hv

    def encode_action(self, action_idx: int) -> torch.Tensor:
        return self.action_hvs[int(action_idx) % self.action_hvs.shape[0]]

    @torch.no_grad()
    def add_causal_edge(
        self,
        cause_hv: torch.Tensor,
        action_idx: int,
        effect_hv: torch.Tensor,
        strength: float = 1.0,
        meta: dict[str, object] | None = None,
    ) -> int:
        """Bind (cause, action, effect) into a normalized MAP triple and prune if > max_edges."""
        c = cause_hv.detach().cpu().to(torch.float32).flatten()
        a = self.encode_action(action_idx)
        e = effect_hv.detach().cpu().to(torch.float32).flatten()

        triple = F.normalize(
            (self.role_cause * c) + (self.role_action * a) + (self.role_effect * e),
            dim=0,
            eps=1e-8,
        )

        rec = dict(meta or {})
        rec["action_idx"] = int(action_idx)
        rec["strength"] = float(strength)
        rec["ts"] = time.time()

        self.edges_hv = torch.cat([self.edges_hv, triple.unsqueeze(0)], dim=0)
        self.edges_meta.append(rec)

        # Prune lowest-strength (tie-break oldest) when exceeding max_edges
        if self.edges_hv.shape[0] > self.max_edges:
            excess = self.edges_hv.shape[0] - self.max_edges
            scores = [
                (float(m.get("strength", 1.0)), float(m.get("ts", 0.0)), idx)
                for idx, m in enumerate(self.edges_meta)
            ]
            scores.sort(key=lambda x: (x[0], x[1]))
            drop = {x[2] for x in scores[:excess]}
            keep = [i for i in range(self.edges_hv.shape[0]) if i not in drop]
            self.edges_hv = self.edges_hv[keep].contiguous()
            self.edges_meta = [self.edges_meta[i] for i in keep]

        return int(self.edges_hv.shape[0])

    @torch.no_grad()
    def query_effect(
        self,
        cause_hv: torch.Tensor,
        action_idx: int,
        top_k: int = 1,
    ) -> list[CausalTripleMatch]:
        """Retrieve best matching causal triple(s) for (cause, action) and unbind the predicted effect HV."""
        if self.edges_hv.shape[0] == 0:
            return []
        c = cause_hv.detach().cpu().to(torch.float32).flatten()
        a = self.encode_action(action_idx)
        query = F.normalize((self.role_cause * c) + (self.role_action * a), dim=0, eps=1e-8)
        sims = self.edges_hv @ query
        k = min(int(top_k), self.edges_hv.shape[0])
        vals, idxs = torch.topk(sims, k=k)

        matches: list[CausalTripleMatch] = []
        for val, idx in zip(vals.tolist(), idxs.tolist()):
            edge = self.edges_hv[idx]
            # Standard MAP VSA unbind: role_effect is bipolar self-inverse (role * role = 1)
            unbound_effect = F.normalize(self.role_effect * edge, dim=0, eps=1e-8)
            matches.append(
                CausalTripleMatch(
                    similarity=float(val),
                    unbind_effect_hv=unbound_effect,
                    meta=dict(self.edges_meta[idx]),
                )
            )
        return matches

    @property
    def edge_count(self) -> int:
        return int(self.edges_hv.shape[0])

    def state_dict(self) -> dict[str, object]:
        return {
            "hdc_dim": self.hdc_dim,
            "edges_hv": self.edges_hv.detach().cpu(),
            "edges_meta": list(self.edges_meta),
            "competence": self.competence.state_dict(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not state:
            return
        if int(state.get("hdc_dim", self.hdc_dim)) != self.hdc_dim:
            return
        ehv = state.get("edges_hv")
        emeta = state.get("edges_meta")
        if isinstance(ehv, torch.Tensor) and ehv.ndim == 2 and ehv.shape[1] == self.hdc_dim:
            self.edges_hv = ehv.detach().cpu().to(torch.float32)[: self.max_edges]
            self.edges_meta = list(emeta[: self.edges_hv.shape[0]]) if isinstance(emeta, list) else []
        comp = state.get("competence")
        if isinstance(comp, dict):
            self.competence.load_state_dict(comp)
