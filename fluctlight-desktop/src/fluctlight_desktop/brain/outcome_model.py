"""L1.5 action-outcome model (v3.0): what tends to happen a while AFTER each act.

The JEPA world model forecasts the next frame (1.5 s). Most consequences of a communicative act arrive
later: the user answers or dismisses it, the agent's own valence / fatigue drift, the screen becomes
predictable once it has been looked at or explained. This module learns those mid-term outcomes from
the agent's own experience:

    record opened at tick t:  x_t = [belief_t, context_t, onehot(a_t)]
    closed when the outcome is known:
        * a user reaction arrives (message / dismissal)      -> engaged / dismissed label
        * speech acts: no reaction within the feedback window -> ignored (engaged = dismissed = 0)
        * other acts: after `horizon_ticks` ticks
    y = [engaged, dismissed, d_valence, d_fatigue, info_gain]

Credit assignment for reactions: a reaction is credited to the open speech records when there are any
(the agent's most recent communicative acts), otherwise to every open record.

A small ensemble (bootstrap-masked) is trained online in strict FP32 with a local `enable_grad()`
and a RAM replay buffer; its disagreement is an epistemic signal, and per-action experience counts
give a confidence gate so an untrained model cannot move the policy.
"""

from __future__ import annotations

from collections import deque
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

OUTCOME_DIMS = ("engaged", "dismissed", "d_valence", "d_fatigue", "info_gain")
CTX_FEATURES = ("busy", "surprise", "novelty", "unknown", "fatigue", "valence", "arousal", "concept_known")


class ActionOutcomeModel:
    def __init__(
        self,
        belief_dim: int = 64,
        n_actions: int = 5,
        hidden: int = 48,
        ensemble: int = 3,
        lr: float = 3e-3,
        horizon_ticks: int = 4,
        replay_size: int = 512,
        conf_n0: float = 6.0,
        speech_actions: tuple[int, ...] = (2, 3, 4),
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.belief_dim = belief_dim
        self.n_actions = n_actions
        self.ctx_dim = len(CTX_FEATURES)
        self.out_dim = len(OUTCOME_DIMS)
        self.in_dim = belief_dim + self.ctx_dim + n_actions
        self.hidden = hidden
        self.ensemble = ensemble
        self.lr = lr
        self.horizon_ticks = horizon_ticks
        self.conf_n0 = conf_n0
        self.speech_actions = tuple(speech_actions)
        self.device = torch.device(device)
        self.seed = seed

        gen_state = torch.random.get_rng_state()
        torch.manual_seed(seed + 909)
        self.heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(self.in_dim, hidden), nn.SiLU(), nn.Linear(hidden, self.out_dim))
             for _ in range(ensemble)]
        ).to(device=self.device, dtype=torch.float32)
        torch.random.set_rng_state(gen_state)
        self.opt = torch.optim.AdamW(self.heads.parameters(), lr=lr, weight_decay=1e-4)
        self._rng = random.Random(seed + 77)
        self._gen = torch.Generator(device="cpu").manual_seed(seed + 78)  # instance-local: engines never share RNG

        self.pending: list[dict[str, Any]] = []
        self.replay: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=replay_size)
        self.counts = [0] * n_actions
        self.closed_total = 0
        self.last_loss = 0.0

    # ------------------------------------------------------------------ features
    def _x(self, belief: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """All candidate actions at once: (U, in_dim)."""
        b = belief.detach().to(device=self.device, dtype=torch.float32).view(1, -1)
        c = ctx.detach().to(device=self.device, dtype=torch.float32).view(1, -1)
        eye = torch.eye(self.n_actions, dtype=torch.float32, device=self.device)
        return torch.cat([b.expand(self.n_actions, -1), c.expand(self.n_actions, -1), eye], dim=-1)

    @staticmethod
    def _squash(raw: torch.Tensor) -> torch.Tensor:
        """Logits -> probabilities for the two event dims, tanh-bounded deltas for the rest."""
        return torch.cat([torch.sigmoid(raw[..., :2]), torch.tanh(raw[..., 2:])], dim=-1)

    def confidence(self) -> list[float]:
        return [n / (n + self.conf_n0) for n in self.counts]

    @torch.no_grad()
    def predict(self, belief: torch.Tensor, ctx: torch.Tensor) -> dict[str, Any]:
        x = self._x(belief, ctx)
        outs = torch.stack([self._squash(h(x)) for h in self.heads], dim=0)  # (E, U, D)
        mean = outs.mean(dim=0)
        disagreement = outs.var(dim=0, unbiased=False).mean(dim=-1)
        return {
            "mean": mean.detach().cpu(),
            "disagreement": disagreement.detach().cpu(),
            "confidence": torch.tensor(self.confidence(), dtype=torch.float32),
        }

    # ------------------------------------------------------------------ experience
    def open(self, belief: torch.Tensor, ctx: torch.Tensor, action_idx: int, now: float,
             valence: float, fatigue: float, err: float, window_sec: float) -> None:
        x = self._x(belief, ctx)[action_idx].detach().cpu()
        self.pending.append({
            "x": x, "a": int(action_idx), "ts": float(now), "ticks": 0,
            "v0": float(valence), "f0": float(fatigue), "e0": float(err), "errs": [],
            "speech": action_idx in self.speech_actions, "window": float(window_sec),
        })
        if len(self.pending) > 64:  # never let a stalled loop grow RAM
            self.pending = self.pending[-64:]

    def observe(self, now: float, valence: float, fatigue: float, err: float,
                engaged: bool = False, dismissed: bool = False, learn: bool = True) -> list[dict[str, Any]]:
        """Advance open records by one tick; close and learn from those whose outcome is now known."""
        reaction = engaged or dismissed
        speech_open = [r for r in self.pending if r["speech"]]
        # a reaction answers the most recent utterance; earlier unanswered utterances close as "no reaction".
        # With nothing said, a spontaneous reaction is credited to the recent non-speech acts.
        credited: set[int] = set()
        superseded: set[int] = set()
        if reaction:
            if speech_open:
                credited = {id(speech_open[-1])}
                superseded = {id(r) for r in speech_open[:-1]}
            else:
                credited = {id(r) for r in self.pending}
        closed, keep = [], []
        for r in self.pending:
            r["ticks"] += 1
            r["errs"].append(float(err))
            if id(r) in credited:
                done, eng, dis = True, float(engaged and not dismissed), float(dismissed)
            elif id(r) in superseded:
                done, eng, dis = True, 0.0, 0.0
            elif r["speech"]:
                done, eng, dis = (now - r["ts"]) >= r["window"], 0.0, 0.0
            else:
                done, eng, dis = r["ticks"] >= self.horizon_ticks, 0.0, 0.0
            if not done:
                keep.append(r)
                continue
            e_after = sum(r["errs"]) / len(r["errs"])
            info = max(-1.0, min(1.0, (r["e0"] - e_after) / max(1e-3, r["e0"])))
            y = torch.tensor([eng, dis, max(-1.0, min(1.0, valence - r["v0"])),
                              max(-1.0, min(1.0, fatigue - r["f0"])), info], dtype=torch.float32)
            closed.append({"x": r["x"], "y": y, "a": r["a"]})
        self.pending = keep
        if closed:
            for c in closed:
                self.replay.append((c["x"], c["y"]))
                self.counts[c["a"]] += 1
            self.closed_total += len(closed)
            if learn:
                self.train_step([(c["x"], c["y"]) for c in closed])
        return closed

    def train_step(self, fresh: list[tuple[torch.Tensor, torch.Tensor]], replay_k: int = 24, repeats: int = 2) -> float:
        extra = self._rng.sample(list(self.replay), k=min(replay_k, len(self.replay))) if self.replay else []
        batch = fresh + extra
        if not batch:
            return 0.0
        x = torch.stack([b[0] for b in batch]).to(device=self.device, dtype=torch.float32)
        y = torch.stack([b[1] for b in batch]).to(device=self.device, dtype=torch.float32)
        loss_val = 0.0
        with torch.enable_grad():
            self.heads.train()
            for _ in range(repeats):
                self.opt.zero_grad(set_to_none=True)
                total = torch.zeros((), dtype=torch.float32, device=self.device)
                for h in self.heads:
                    mask = (torch.rand(x.shape[0], generator=self._gen) < 0.8).float().to(self.device)  # bootstrap
                    mask[: len(fresh)] = 1.0
                    raw = h(x)
                    bce = F.binary_cross_entropy_with_logits(raw[:, :2], y[:, :2], reduction="none").mean(dim=-1)
                    mse = ((torch.tanh(raw[:, 2:]) - y[:, 2:]) ** 2).mean(dim=-1)
                    total = total + ((bce + 2.0 * mse) * mask).sum() / mask.sum().clamp(min=1.0)
                if torch.isfinite(total):
                    total.backward()
                    nn.utils.clip_grad_norm_(self.heads.parameters(), max_norm=1.0)
                    self.opt.step()
                    loss_val = float(total.item()) / self.ensemble
                self.opt.zero_grad(set_to_none=True)
            self.heads.eval()
        self.last_loss = loss_val
        return loss_val

    def replay_consolidate(self, steps: int = 8) -> float:
        """Nap-time replay of the outcome buffer (cheap; called with the world-model nap)."""
        loss = 0.0
        for _ in range(steps if len(self.replay) >= 8 else 0):
            loss = self.train_step([], replay_k=32, repeats=1)
        return loss

    # ------------------------------------------------------------------ persistence
    def reinitialize(self, seed: int) -> None:
        """Ablation helper: replace the learned weights by fresh random ones (counts are kept)."""
        gen_state = torch.random.get_rng_state()
        torch.manual_seed(seed + 909)
        for h in self.heads:
            for m in h:
                if isinstance(m, nn.Linear):
                    m.reset_parameters()
        torch.random.set_rng_state(gen_state)

    def state_dict(self) -> dict[str, Any]:
        xs = torch.stack([r[0] for r in self.replay]) if self.replay else torch.zeros((0, self.in_dim))
        ys = torch.stack([r[1] for r in self.replay]) if self.replay else torch.zeros((0, self.out_dim))
        return {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "ensemble": self.ensemble,
            "heads": {k: v.detach().cpu() for k, v in self.heads.state_dict().items()},
            "replay_x": xs.to(torch.float16),
            "replay_y": ys.to(torch.float16),
            "counts": list(self.counts),
            "closed_total": self.closed_total,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state.get("in_dim", -1)) != self.in_dim or int(state.get("out_dim", -1)) != self.out_dim \
                or int(state.get("ensemble", -1)) != self.ensemble:
            raise ValueError("outcome model dimensions mismatch checkpoint")
        self.heads.load_state_dict(state["heads"], strict=True)
        xs, ys = state.get("replay_x"), state.get("replay_y")
        self.replay.clear()
        if isinstance(xs, torch.Tensor) and isinstance(ys, torch.Tensor) and xs.shape[0] == ys.shape[0]:
            for i in range(xs.shape[0]):
                self.replay.append((xs[i].float(), ys[i].float()))
        counts = state.get("counts")
        if isinstance(counts, list) and len(counts) == self.n_actions:
            self.counts = [int(c) for c in counts]
        self.closed_total = int(state.get("closed_total", sum(self.counts)))


def utility(mean: torch.Tensor, w_engaged: float, w_dismissed: float, w_valence: float,
            w_fatigue: float, w_info: float) -> torch.Tensor:
    """Expected value of predicted outcomes (U,) — engaged/dismissed weighted by the learned preferences C."""
    w = torch.tensor([w_engaged, w_dismissed, w_valence, w_fatigue, w_info], dtype=torch.float32)
    return mean.float() @ w

