"""Taught concept map (v3.5): SigLIP 2 screen key <-> the user's explanation (ruri-v3 + short label).

Screen key: the 4x3 SigLIP 2 cell embeddings (MAP head per cell), unit-normalised per cell; similarity is the
mean per-cell cosine (spatial layout aware).

Adaptive recognition threshold (v3.5): instead of a fixed 0.92 tuned on synthetic images, the memory keeps
running statistics of two observed populations and puts the threshold at the equal-z point between them:
    same screen  consecutive frames of the same app and window title (scrolling, typing, selections)
    different    the first frame after an app switch against the last frame before it
A pair is only counted when the current statistics agree with its context label (smaller z to that population),
so a video or a tab change inside one window does not drag the 'same' population down.
Prior (pseudo-count 20 each) from a probe on this machine's real windows (scroll / typed text / highlight /
crop edits vs other apps): same mean 0.93 (min 0.86), different mean 0.61 (max 0.75).
A match also needs a margin over the second-best concept with a different label.

Asking about a screen (v3.5 warm-up): the value of a concept question is scaled by a readiness in [0, 1]:
    warm-up   min(1, frames observed since the memory was created / warmup_ticks)
    reuse     1 - exp(-(revisits + dwell / dwell_scale)): a screen seen once in passing is not worth a question
and a screen whose question was declined or ignored is not asked about again for `reask_after_sec`.

Flow:
    1. The brain is uncertain about an unfamiliar screen and chooses ASK_QUESTION -> `expect_answer()`.
    2. The user's next explanatory message within the answer window -> `learn()` binds the screen key
       to the ruri-v3 document embedding of the explanation and a label cut from the user's own words.
       Any other reply (e.g. "静かにして") cancels the pending question.
    3. Later frames are matched; a match lowers the decision-level uncertainty of that screen and injects
       "以前教わった画面" into the AST self-report and the SpeechIntent facts.

Visual familiarity (`visit()`): a small prototype store counts how many separate *visits* each screen
has had (staying on a screen is one visit), so the first visit to a screen is maximally novel.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

_LEAD = re.compile(r"^(えっと|えーと|うーん|あー|ああ|これは|それは|ここは|あれは|この画面は|今は|いまは|これ|それ)[、,\s]*")
_TAIL = re.compile(r"(だよ|ですよ|です|だね|ですね|だ|よ|ね|かな|な|！|!|。|\.|〜|ー)+$")


def clean_label(text: str, max_len: int = 24) -> str:
    """A label cut from the user's own words: drop fillers / demonstratives and sentence-final copulas."""
    t = (text or "").strip()
    for _ in range(3):
        t2 = _TAIL.sub("", _LEAD.sub("", t)).strip()
        if t2 == t:
            break
        t = t2
    return (t or (text or "").strip())[:max_len]


def screen_key(z_patches: torch.Tensor) -> torch.Tensor:
    return F.normalize(z_patches.detach().to("cpu", torch.float32), dim=-1, eps=1e-8)


def key_similarity(key: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """key (P, D), keys (N, P, D) -> (N,) mean per-patch cosine."""
    if keys.shape[0] == 0:
        return torch.zeros(0)
    return torch.einsum("pd,npd->np", key, keys).mean(dim=-1)


class SimStats:
    """Running mean / variance with a prior (pseudo-count n0) and a cap so old data is slowly forgotten."""

    def __init__(self, mean: float, std: float, n0: float = 20.0, n_max: float = 400.0) -> None:
        self.mean, self.var, self.n, self.n_max = float(mean), float(std) ** 2, float(n0), float(n_max)

    def add(self, x: float) -> None:
        self.n = min(self.n + 1.0, self.n_max)
        a = 1.0 / self.n
        d = float(x) - self.mean
        self.mean += a * d
        self.var = (1.0 - a) * (self.var + a * d * d)

    @property
    def std(self) -> float:
        return max(0.01, self.var ** 0.5)

    def as_list(self) -> list[float]:
        return [self.mean, self.var, self.n]

    @classmethod
    def from_list(cls, v: list[float], n_max: float = 400.0) -> "SimStats":
        st = cls(0.0, 0.0, n_max=n_max)
        st.mean, st.var, st.n = float(v[0]), float(v[1]), float(v[2])
        return st


class ConceptMemory:
    SCHEMA_VERSION = 3

    def __init__(
        self,
        num_patches: int = 12,
        vis_dim: int = 768,
        text_dim: int = 512,
        max_concepts: int = 256,
        prior_same: tuple[float, float] = (0.93, 0.035),
        prior_diff: tuple[float, float] = (0.61, 0.07),
        answer_window_sec: float = 180.0,
        max_prototypes: int = 128,
        warmup_ticks: int = 200,
        dwell_scale_ticks: float = 20.0,
        reask_after_sec: float = 1800.0,
        min_threshold: float = 0.70,
        max_threshold: float = 0.97,
    ) -> None:
        self.num_patches = num_patches
        self.vis_dim = vis_dim
        self.text_dim = text_dim
        self.max_concepts = max_concepts
        self.same = SimStats(*prior_same)
        self.diff = SimStats(*prior_diff)
        self.min_threshold, self.max_threshold = min_threshold, max_threshold
        self.warmup_ticks = warmup_ticks
        self.dwell_scale_ticks = dwell_scale_ticks
        self.reask_after_sec = reask_after_sec
        self.observed_ticks = 0
        self._dwell = 0
        self._prev_key: torch.Tensor | None = None
        self._prev_ctx: tuple[str, str] | None = None
        self.answer_window_sec = answer_window_sec
        self.max_prototypes = max_prototypes
        self.keys = torch.zeros((0, num_patches, vis_dim), dtype=torch.float32)
        self.z_txt = torch.zeros((0, text_dim), dtype=torch.float32)
        self.meta: list[dict[str, Any]] = []
        self._next_uid = 1
        self.pending_question: dict[str, Any] | None = None
        # visual familiarity prototypes
        self.proto_keys = torch.zeros((0, num_patches, vis_dim), dtype=torch.float32)
        self.proto_visits: list[int] = []
        self.proto_last: list[float] = []
        self.proto_asked: list[float] = []  # last time the agent asked about this screen (0 = never)
        self._current_proto: int | None = None

    def __len__(self) -> int:
        return len(self.meta)

    # ------------------------------------------------------------------ adaptive threshold
    @property
    def match_threshold(self) -> float:
        """Equal-z point between the 'different' and 'same' similarity populations."""
        ms, ss, md, sd = self.same.mean, self.same.std, self.diff.mean, self.diff.std
        thr = (md * ss + ms * sd) / (ss + sd) if ms > md else ms - ss
        return max(self.min_threshold, min(self.max_threshold, thr))

    @property
    def merge_threshold(self) -> float:
        """Teaching a screen again refines the existing concept when it looks like the same screen."""
        return max(self.match_threshold, min(self.max_threshold, self.same.mean - self.same.std))

    @property
    def margin(self) -> float:
        return max(0.01, 0.5 * self.same.std)

    def observe_pair(self, z_patches: torch.Tensor, app_name: str, window_title: str) -> float | None:
        """Feed the threshold statistics from consecutive frames. Returns the similarity used (or None)."""
        key = screen_key(z_patches)
        ctx = (app_name or "", window_title or "")
        sim = None
        if self._prev_key is not None and self._prev_ctx is not None:
            sim = float(key_similarity(key, self._prev_key.unsqueeze(0))[0])
            z_same = abs(sim - self.same.mean) / self.same.std
            z_diff = abs(sim - self.diff.mean) / self.diff.std
            # the context gives the label, the current statistics must agree (a video or a tab switch inside one
            # window is not 'the same screen'; two look-alike editors are not clearly 'different')
            if ctx == self._prev_ctx and z_same <= z_diff:
                self.same.add(sim)
            elif ctx[0] != self._prev_ctx[0] and z_diff <= z_same:
                self.diff.add(sim)
        self._prev_key, self._prev_ctx = key, ctx
        self.observed_ticks += 1
        return sim

    def readiness(self, visits: int, now: float) -> float:
        """How worthwhile a concept question about the current screen is (0 = not now)."""
        warm = min(1.0, self.observed_ticks / max(1, self.warmup_ticks))
        reuse = 1.0 - math.exp(-(max(0, visits - 1) + self._dwell / max(1e-6, self.dwell_scale_ticks)))
        i = self._current_proto
        if i is not None and i < len(self.proto_asked) and self.proto_asked[i] > 0:
            if now - self.proto_asked[i] < self.reask_after_sec:
                return 0.0
        return warm * reuse

    def mark_asked(self, now: float) -> None:
        i = self._current_proto
        if i is not None and i < len(self.proto_asked):
            self.proto_asked[i] = float(now)

    # ------------------------------------------------------------------ familiarity
    @torch.no_grad()
    def visit(self, z_patches: torch.Tensor, now: float) -> int:
        """Count separate visits to this screen (dwelling is one visit). Returns visits incl. the current one."""
        key = screen_key(z_patches)
        sims = key_similarity(key, self.proto_keys)
        idx = int(torch.argmax(sims).item()) if sims.numel() else -1
        if idx < 0 or float(sims[idx].item()) < self.match_threshold:
            if len(self.proto_visits) >= self.max_prototypes:  # forget the least visited, least recent screen
                drop = min(range(len(self.proto_visits)), key=lambda i: (self.proto_visits[i], self.proto_last[i]))
                keep = [i for i in range(len(self.proto_visits)) if i != drop]
                self.proto_keys = self.proto_keys[keep]
                self.proto_visits = [self.proto_visits[i] for i in keep]
                self.proto_last = [self.proto_last[i] for i in keep]
                self.proto_asked = [self.proto_asked[i] for i in keep]
                if self._current_proto is not None:
                    self._current_proto = None if self._current_proto == drop else (
                        self._current_proto - (1 if self._current_proto > drop else 0))
            self.proto_keys = torch.cat([self.proto_keys, key.unsqueeze(0)], dim=0)
            self.proto_visits.append(0)
            self.proto_last.append(float(now))
            self.proto_asked.append(0.0)
            idx = len(self.proto_visits) - 1
        else:
            self.proto_keys[idx] = F.normalize(0.9 * self.proto_keys[idx] + 0.1 * key, dim=-1)
        if idx != self._current_proto:
            self.proto_visits[idx] += 1
            self._current_proto = idx
            self._dwell = 0
        else:
            self._dwell += 1
        self.proto_last[idx] = float(now)
        return self.proto_visits[idx]

    # ------------------------------------------------------------------ query
    @torch.no_grad()
    def match(self, z_patches: torch.Tensor) -> tuple[dict[str, Any] | None, float]:
        """Best concept for a screen; (None, best_sim) below threshold."""
        if not self.meta:
            return None, 0.0
        sims = key_similarity(screen_key(z_patches), self.keys)
        best = int(torch.argmax(sims).item())
        sim = float(sims[best].item())
        if sim < self.match_threshold:
            return None, sim
        label = self.meta[best]["label"]
        others = [float(v) for i, v in enumerate(sims.tolist()) if i != best and self.meta[i]["label"] != label]
        if others and sim - max(others) < self.margin:
            return None, sim  # two different concepts fit about equally well: do not claim either
        return self.meta[best], sim

    def confidence(self, sim: float) -> float:
        """0 at the threshold, 1 at the typical same-screen similarity or above."""
        span = max(1e-6, self.same.mean - self.match_threshold)
        return max(0.0, min(1.0, (sim - self.match_threshold) / span))

    def update_confidence_from_fovea(
        self,
        concept: dict[str, Any] | None,
        fovea_kl_gain: float,
        base_conf: float,
    ) -> float:
        """Incorporate semantic fovea KL gain (nats) into concept confidence and concept metadata."""
        conf = max(0.0, min(1.0, float(base_conf)))
        gain = max(0.0, float(fovea_kl_gain))
        if concept is None or gain <= 0.0:
            return conf
        prev_ema = float(concept.get("fovea_kl_ema", 0.0))
        ema = 0.7 * prev_ema + 0.3 * min(2.0, gain)
        concept["fovea_kl_ema"] = round(ema, 5)
        concept["fovea_checks"] = int(concept.get("fovea_checks", 0)) + 1
        boost = 0.15 * min(1.0, gain)
        return max(0.0, min(1.0, conf + boost))

    def mark_seen(self, concept: dict[str, Any], now: float | None = None) -> None:
        concept["hits"] = int(concept.get("hits", 0)) + 1
        concept["last_seen"] = float(now if now is not None else time.time())

    # ------------------------------------------------------------------ teaching
    def expect_answer(self, z_patches: torch.Tensor, app_name: str, now: float) -> None:
        self.pending_question = {"key": screen_key(z_patches), "app_name": app_name, "ts": float(now)}

    def cancel_question(self) -> None:
        self.pending_question = None

    def answer_pending(self, now: float) -> bool:
        p = self.pending_question
        return p is not None and (now - float(p["ts"])) <= self.answer_window_sec

    @torch.no_grad()
    def learn(self, z_txt: torch.Tensor, description: str, label: str, now: float) -> dict[str, Any] | None:
        """Bind the pending screen to the user's explanation. Returns the stored (or refined) concept."""
        if not self.answer_pending(now):
            self.pending_question = None
            return None
        p = self.pending_question
        self.pending_question = None
        key = p["key"]
        zt = F.normalize(z_txt.detach().to("cpu", torch.float32).view(-1), dim=0, eps=1e-8)
        label = clean_label(label or description) or "（名前なし）"
        if self.meta:
            sims = key_similarity(key, self.keys)
            best = int(torch.argmax(sims).item())
            if float(sims[best].item()) >= self.merge_threshold:  # same screen taught again -> refine
                c = self.meta[best]
                n = int(c.get("taught", 1))
                self.keys[best] = F.normalize(self.keys[best] * n + key, dim=-1)
                self.z_txt[best] = F.normalize(self.z_txt[best] * n + zt, dim=0)
                c.update(taught=n + 1, label=label, description=description[:120], updated=float(now))
                return c
        if len(self.meta) >= self.max_concepts:  # forget the least used, oldest concept
            drop = min(range(len(self.meta)), key=lambda i: (self.meta[i].get("hits", 0), self.meta[i]["created"]))
            keep = [i for i in range(len(self.meta)) if i != drop]
            self.keys, self.z_txt = self.keys[keep], self.z_txt[keep]
            self.meta = [self.meta[i] for i in keep]
        c = {
            "uid": self._next_uid, "label": label, "description": description[:120], "app_name": p["app_name"],
            "created": float(now), "updated": float(now), "hits": 0, "last_seen": 0.0, "taught": 1,
        }
        self._next_uid += 1
        self.keys = torch.cat([self.keys, key.unsqueeze(0)], dim=0)
        self.z_txt = torch.cat([self.z_txt, zt.view(1, -1)], dim=0)
        self.meta.append(c)
        return c

    def delete(self, uid: int) -> bool:
        for i, c in enumerate(self.meta):
            if int(c["uid"]) == int(uid):
                keep = [j for j in range(len(self.meta)) if j != i]
                self.keys, self.z_txt = self.keys[keep], self.z_txt[keep]
                self.meta.pop(i)
                return True
        return False

    def list_concepts(self) -> list[dict[str, Any]]:
        return [dict(m) for m in self.meta]

    # ------------------------------------------------------------------ persistence (fp16 keys: ~9 KB / screen)
    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "num_patches": self.num_patches,
            "vis_dim": self.vis_dim,
            "text_dim": self.text_dim,
            "keys": self.keys.to(torch.float16),
            "z_txt": self.z_txt.to(torch.float16),
            "meta": [dict(m) for m in self.meta],
            "next_uid": self._next_uid,
            "proto_keys": self.proto_keys.to(torch.float16),
            "proto_visits": list(self.proto_visits),
            "proto_last": list(self.proto_last),
            "proto_asked": list(self.proto_asked),
            "stats_same": self.same.as_list(),
            "stats_diff": self.diff.as_list(),
            "observed_ticks": int(self.observed_ticks),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state.get("schema_version", -1)) != self.SCHEMA_VERSION:
            raise ValueError("concept memory schema mismatch")
        keys, zt, meta = state.get("keys"), state.get("z_txt"), state.get("meta")
        if not (isinstance(keys, torch.Tensor) and isinstance(zt, torch.Tensor) and isinstance(meta, list)):
            raise ValueError("concept memory section incomplete")
        n = len(meta)
        if keys.shape != (n, self.num_patches, self.vis_dim) or zt.shape != (n, self.text_dim):
            raise ValueError(f"concept memory count/dim mismatch: {tuple(keys.shape)} / {n} concepts")
        pk, pv, pl = state.get("proto_keys"), state.get("proto_visits"), state.get("proto_last")
        pa = state.get("proto_asked")
        if not (isinstance(pk, torch.Tensor) and isinstance(pv, list) and isinstance(pl, list) and isinstance(pa, list)
                and pk.shape == (len(pv), self.num_patches, self.vis_dim) and len(pl) == len(pv) == len(pa)):
            raise ValueError("concept familiarity section mismatch")
        ss, sd = state.get("stats_same"), state.get("stats_diff")
        if not (isinstance(ss, list) and isinstance(sd, list) and len(ss) == 3 and len(sd) == 3):
            raise ValueError("concept threshold statistics missing")
        self.keys = keys.to(torch.float32)
        self.z_txt = zt.to(torch.float32)
        self.meta = [dict(m) for m in meta]
        self._next_uid = int(state.get("next_uid", n + 1))
        self.proto_keys = pk.to(torch.float32)
        self.proto_visits = [int(v) for v in pv]
        self.proto_last = [float(v) for v in pl]
        self.proto_asked = [float(v) for v in pa]
        self.same = SimStats.from_list(ss, self.same.n_max)
        self.diff = SimStats.from_list(sd, self.diff.n_max)
        self.observed_ticks = int(state.get("observed_ticks", 0))
        self._current_proto = None
        self._prev_key = None
        self._prev_ctx = None
