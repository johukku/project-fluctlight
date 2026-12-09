"""Pessimistic LCB Counterfactual Nap — strict IEEE FP32, pure @torch.no_grad().

During nap consolidation:
  1. Selects top B_cf=16 high-regret / high-surprise trajectory points.
  2. Branches alternative actions a' != a_t over horizon H=4.
  3. Enforces L1.5 confidence mask: n >= 5 and n / (n + 6) >= 0.45.
  4. Computes pessimistic LCB improvement dG_cf = LCB(a') - UCB(a_t) and distills positive
     improvements into a Slow-belief-conditioned habit prior E(a | b_slow).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import torch


@dataclass
class CounterfactualPoint:
    b_slow: torch.Tensor       # (slow_dim,) CPU float32
    action_idx: int            # 0..num_actions-1
    regret: float
    surprise: float
    realized_value: float


@dataclass
class CounterfactualNapReport:
    considered: int
    accepted: int
    masked_out: int
    mean_delta_g: float
    habit_shift_l1: float
    nap_count: int


class CounterfactualNapDistiller:
    """Offline counterfactual branching and pessimistic LCB habit distillation."""

    def __init__(
        self,
        num_actions: int = 5,
        slow_dim: int = 32,
        batch_size: int = 16,
        horizon: int = 4,
        min_samples: int = 5,
        min_confidence: float = 0.45,
        lcb_z: float = 1.0,
        habit_lr: float = 0.25,
        max_points: int = 256,
        device: str = "cuda",
    ) -> None:
        self.num_actions = int(num_actions)
        self.slow_dim = int(slow_dim)
        self.batch_size = int(batch_size)
        self.horizon = int(horizon)
        self.min_samples = int(min_samples)
        self.min_confidence = float(min_confidence)
        self.lcb_z = float(lcb_z)
        self.habit_lr = float(habit_lr)
        self.device = torch.device(device)

        self.points: deque[CounterfactualPoint] = deque(maxlen=int(max_points))

        # Per-action empirical outcome statistics (for L1.5 confidence & LCB)
        self.action_n = torch.zeros(self.num_actions, dtype=torch.float32)
        self.action_mean = torch.zeros(self.num_actions, dtype=torch.float32)
        self.action_m2 = torch.ones(self.num_actions, dtype=torch.float32) * 0.25

        # Slow-conditioned habit prior logits: E(a | b_slow) = softmax(W_habit @ b_slow + b_habit)
        self.W_habit = torch.zeros((self.num_actions, self.slow_dim), dtype=torch.float32, device=self.device)
        self.b_habit = torch.zeros(self.num_actions, dtype=torch.float32, device=self.device)
        self.nap_count: int = 0

    @staticmethod
    def confidence(n: float) -> float:
        return float(n) / (float(n) + 6.0) if n > 0.0 else 0.0

    @torch.no_grad()
    def record_outcome(
        self,
        b_slow: torch.Tensor,
        action_idx: int,
        realized_value: float,
        regret: float = 0.0,
        surprise: float = 0.0,
    ) -> None:
        """Record a transition's realized value, regret, and surprise for future counterfactual naps."""
        a = int(action_idx) % self.num_actions
        val = float(realized_value)
        n_old = float(self.action_n[a].item())
        n_new = n_old + 1.0
        delta = val - float(self.action_mean[a].item())
        mean_new = float(self.action_mean[a].item()) + delta / n_new
        delta2 = val - mean_new
        self.action_n[a] = n_new
        self.action_mean[a] = mean_new
        self.action_m2[a] = float(self.action_m2[a].item()) + delta * delta2

        bs = b_slow.detach().cpu().to(torch.float32).flatten()
        if bs.numel() != self.slow_dim:
            out = torch.zeros(self.slow_dim, dtype=torch.float32)
            k = min(self.slow_dim, bs.numel())
            out[:k] = bs[:k]
            bs = out
        self.points.append(
            CounterfactualPoint(
                b_slow=bs,
                action_idx=a,
                regret=max(0.0, float(regret)),
                surprise=max(0.0, float(surprise)),
                realized_value=val,
            )
        )

    @torch.no_grad()
    def habit_prior(self, b_slow: torch.Tensor) -> torch.Tensor:
        """Return E(a | b_slow) probability distribution over actions (strict FP32)."""
        bs = b_slow.detach().to(device=self.device, dtype=torch.float32).flatten()
        if bs.numel() != self.slow_dim:
            tmp = torch.zeros(self.slow_dim, dtype=torch.float32, device=self.device)
            k = min(self.slow_dim, bs.numel())
            tmp[:k] = bs[:k]
            bs = tmp
        logits = self.W_habit @ bs + self.b_habit
        return torch.softmax(logits, dim=0)

    @torch.no_grad()
    def _action_lcb_ucb(self, a: int, horizon_bonus: float = 0.0) -> tuple[float, float, float, float]:
        """Return (n, conf, lcb, ucb) for action a."""
        n = float(self.action_n[a].item())
        conf = self.confidence(n)
        mean = float(self.action_mean[a].item()) + float(horizon_bonus)
        var = float(self.action_m2[a].item()) / max(1.0, n - 1.0) if n > 1.0 else 0.25
        se = math.sqrt(max(1e-6, var) / max(1.0, n))
        lcb = conf * (mean - self.lcb_z * se)
        ucb = mean + 0.5 * self.lcb_z * se
        return n, conf, lcb, ucb

    @torch.no_grad()
    def consolidate(
        self,
        horizon_values: dict[int, float] | None = None,
    ) -> CounterfactualNapReport:
        """Select top-B_cf high-regret points, branch H=4 alternatives, mask n<5, distill LCB gains."""
        if not self.points:
            return CounterfactualNapReport(0, 0, 0, 0.0, 0.0, self.nap_count)

        # Rank by regret + 0.5 * surprise
        ranked = sorted(self.points, key=lambda p: (p.regret + 0.5 * p.surprise), reverse=True)
        selected = ranked[: self.batch_size]

        # Snapshot pre-nap mean habit distribution over selected points
        bs_stack = torch.stack([p.b_slow for p in selected], dim=0).to(device=self.device, dtype=torch.float32)
        p_before = torch.softmax(bs_stack @ self.W_habit.T + self.b_habit, dim=-1)

        considered = 0
        accepted = 0
        masked_out = 0
        gains: list[float] = []

        # Horizon discount factor for H=4 counterfactual rollout
        h_scale = sum(0.85**h for h in range(self.horizon)) / float(self.horizon)

        for pt in selected:
            a_taken = pt.action_idx
            _, _, _, ucb_taken = self._action_lcb_ucb(
                a_taken,
                horizon_bonus=float((horizon_values or {}).get(a_taken, 0.0)) * h_scale,
            )
            # Also anchor against the realized value of this high-regret point
            baseline_val = min(ucb_taken, pt.realized_value + 0.15)

            best_alt = -1
            best_dg = 0.0

            for a_alt in range(self.num_actions):
                if a_alt == a_taken:
                    continue
                considered += 1
                bonus = float((horizon_values or {}).get(a_alt, 0.0)) * h_scale
                n_alt, conf_alt, lcb_alt, _ = self._action_lcb_ucb(a_alt, horizon_bonus=bonus)
                if n_alt < self.min_samples or conf_alt < self.min_confidence:
                    masked_out += 1
                    continue
                dg = lcb_alt - baseline_val
                if dg > best_dg:
                    best_dg = dg
                    best_alt = a_alt

            if best_alt >= 0 and best_dg > 0.0:
                accepted += 1
                gains.append(best_dg)
                bs_dev = pt.b_slow.to(device=self.device, dtype=torch.float32)
                bs_norm = bs_dev / (bs_dev.norm().clamp_min(1e-4))
                step = self.habit_lr * min(2.0, best_dg)
                # Reinforce better alternative, suppress regretted action
                self.W_habit[best_alt].add_(bs_norm, alpha=step)
                self.b_habit[best_alt].add_(step * 0.6)
                self.W_habit[a_taken].add_(bs_norm, alpha=-step * 0.7)
                self.b_habit[a_taken].add_(-step * 0.4)

        # Bound habit weights for stability
        self.W_habit.clamp_(-4.0, 4.0)
        self.b_habit.clamp_(-4.0, 4.0)

        p_after = torch.softmax(bs_stack @ self.W_habit.T + self.b_habit, dim=-1)
        shift_l1 = float(torch.mean(torch.sum(torch.abs(p_after - p_before), dim=-1)).item())
        self.nap_count += 1
        mean_dg = float(sum(gains) / len(gains)) if gains else 0.0
        return CounterfactualNapReport(
            considered=considered,
            accepted=accepted,
            masked_out=masked_out,
            mean_delta_g=mean_dg,
            habit_shift_l1=shift_l1,
            nap_count=self.nap_count,
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "num_actions": self.num_actions,
            "slow_dim": self.slow_dim,
            "action_n": self.action_n.detach().cpu(),
            "action_mean": self.action_mean.detach().cpu(),
            "action_m2": self.action_m2.detach().cpu(),
            "W_habit": self.W_habit.detach().cpu(),
            "b_habit": self.b_habit.detach().cpu(),
            "nap_count": self.nap_count,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not state:
            return
        if (
            int(state.get("num_actions", self.num_actions)) != self.num_actions
            or int(state.get("slow_dim", self.slow_dim)) != self.slow_dim
        ):
            return
        self.action_n.copy_(state["action_n"].to(torch.float32))
        self.action_mean.copy_(state["action_mean"].to(torch.float32))
        self.action_m2.copy_(state["action_m2"].to(torch.float32))
        self.W_habit.copy_(state["W_habit"].to(device=self.device, dtype=torch.float32))
        self.b_habit.copy_(state["b_habit"].to(device=self.device, dtype=torch.float32))
        self.nap_count = int(state.get("nap_count", 0))
