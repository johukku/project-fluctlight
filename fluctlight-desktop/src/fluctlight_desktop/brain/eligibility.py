"""Continuous-time three-factor eligibility traces — strict IEEE FP32, pure @torch.no_grad().

Solves delayed credit assignment across irregular dt in [0.05, 30.0]s:

    E_ij(t + dt) = exp(-dt / tau_e) * E_ij(t) + Post_i(t) * Pre_j(t)
    M_t          = clip(DA_t + 0.5 * delta_valence_t, -1.0, 1.0)
    dW_ij        = eta_3f * M_t * E_ij(t)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass
class EligibilityStepResult:
    modulator: float
    max_abs_dw: float
    applied_keys: list[str]
    trace_norm: float


class ContinuousEligibilityTrace:
    """Manages continuous-time decaying Hebbian eligibility traces for local three-factor plasticity."""

    def __init__(
        self,
        tau_sec: float = 12.0,
        eta_3f: float = 0.015,
        mod_threshold: float = 0.02,
        trace_clip: float = 5.0,
        device: str = "cuda",
    ) -> None:
        self.tau_sec = max(0.5, float(tau_sec))
        self.eta_3f = float(eta_3f)
        self.mod_threshold = float(mod_threshold)
        self.trace_clip = float(trace_clip)
        self.device = torch.device(device)
        self.traces: dict[str, torch.Tensor] = {}
        self.last_valence: float = 0.0
        self.total_updates: int = 0
        self.last_max_dw: float = 0.0

    @torch.no_grad()
    def decay(self, dt: float) -> float:
        """Exponentially decay all active eligibility traces for elapsed continuous time dt."""
        eff_dt = max(0.0, min(60.0, float(dt)))
        factor = math.exp(-eff_dt / self.tau_sec)
        for key, tr in self.traces.items():
            tr.mul_(factor)
        return factor

    @torch.no_grad()
    def accumulate(
        self,
        key: str,
        pre: torch.Tensor,
        post: torch.Tensor,
        dt: float | None = None,
        scale: float = 1.0,
    ) -> torch.Tensor:
        """Accumulate local outer product Post (out,) x Pre (in,) into trace[key]."""
        p_pre = pre.detach().to(device=self.device, dtype=torch.float32)
        p_post = post.detach().to(device=self.device, dtype=torch.float32)
        if p_pre.ndim == 1:
            outer = torch.outer(p_post, p_pre)
        else:
            outer = (p_post.T @ p_pre) / max(1, p_pre.shape[0])

        # Normalize per-event outer product so high-dim layers don't overwhelm low-dim layers
        norm = float(outer.norm().item())
        if norm > 1.0:
            outer = outer / norm

        if key not in self.traces or self.traces[key].shape != outer.shape:
            self.traces[key] = torch.zeros_like(outer, dtype=torch.float32, device=self.device)
        elif dt is not None:
            eff_dt = max(0.0, min(60.0, float(dt)))
            self.traces[key].mul_(math.exp(-eff_dt / self.tau_sec))

        self.traces[key].add_(outer, alpha=float(scale))
        self.traces[key].clamp_(-self.trace_clip, self.trace_clip)
        return self.traces[key]

    def compute_modulator(self, da: float = 0.0, valence: float | None = None, delta_valence: float | None = None) -> float:
        """Compute M_t = clip(DA_t + 0.5 * d_valence, -1, 1)."""
        if delta_valence is None:
            if valence is not None:
                dv = float(valence) - self.last_valence
                self.last_valence = float(valence)
            else:
                dv = 0.0
        else:
            dv = float(delta_valence)
            if valence is not None:
                self.last_valence = float(valence)
        m = float(da) + 0.5 * dv
        return max(-1.0, min(1.0, m))

    @torch.no_grad()
    def apply_modulator(
        self,
        weights_map: dict[str, torch.Tensor],
        modulator: float,
        lr_scale: float = 1.0,
    ) -> EligibilityStepResult:
        """Apply dW = eta_3f * lr_scale * M_t * E[key] in-place to each matching weight tensor."""
        m = max(-1.0, min(1.0, float(modulator)))
        total_norm = float(sum(float(tr.norm().item()) for tr in self.traces.values()))
        if abs(m) < self.mod_threshold or not self.traces:
            self.last_max_dw = 0.0
            return EligibilityStepResult(modulator=m, max_abs_dw=0.0, applied_keys=[], trace_norm=total_norm)

        step_lr = self.eta_3f * float(lr_scale) * m
        max_dw = 0.0
        applied: list[str] = []
        for key, w in weights_map.items():
            tr = self.traces.get(key)
            if tr is None or w.shape != tr.shape:
                continue
            dw = tr.to(device=w.device, dtype=torch.float32) * step_lr
            w.data.add_(dw)
            dmax = float(dw.abs().max().item())
            if dmax > max_dw:
                max_dw = dmax
            applied.append(key)

        if applied:
            self.total_updates += 1
        self.last_max_dw = max_dw
        return EligibilityStepResult(
            modulator=m,
            max_abs_dw=max_dw,
            applied_keys=applied,
            trace_norm=total_norm,
        )

    def reset(self) -> None:
        self.traces.clear()
        self.last_max_dw = 0.0

    def state_dict(self) -> dict[str, object]:
        return {
            "tau_sec": self.tau_sec,
            "eta_3f": self.eta_3f,
            "last_valence": self.last_valence,
            "total_updates": self.total_updates,
            "traces": {k: v.detach().cpu() for k, v in self.traces.items()},
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not state:
            return
        self.last_valence = float(state.get("last_valence", 0.0))
        self.total_updates = int(state.get("total_updates", 0))
        raw = state.get("traces", {})
        if isinstance(raw, dict):
            self.traces = {
                str(k): v.to(device=self.device, dtype=torch.float32)
                for k, v in raw.items()
                if isinstance(v, torch.Tensor)
            }
