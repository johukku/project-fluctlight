"""Fast-Slow Hierarchical CfC (H-JEPA), Event-Boundary Gate, CTM Synchronization,
Flow/Struggle Estimator, and Slow Rank-Collapse Rollback (v4.0 Phase 2).

All computations run strictly in IEEE FP32 (no autocast / FP16 / BF16 / TF32).
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import math
from typing import Any
from ncps.torch import CfC
import torch
import torch.nn as nn
import torch.nn.functional as F

HIERARCHICAL_SCHEMA_VERSION = 6


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass
class CollapseHealth:
    slow_min_std: float
    slow_eff_rank: float
    collapsed: bool
    rollback_triggered: bool
    rollback_count: int
    snapshot_age_ticks: int


@dataclass
class LongHorizonOutput:
    pred_b_fast_30: torch.Tensor
    pred_b_fast_30_fast_only: torch.Tensor
    long_mse_slow_cond: float
    long_mse_fast_only: float
    long_mse_gain_ratio: float


@dataclass
class HierarchicalStepOutput:
    b_slow: torch.Tensor
    h_slow_norm: float
    g_event: float
    alpha_eff: float
    delta_ratio: float
    flow_score: float
    struggle_score: float
    long_horizon: LongHorizonOutput
    health: CollapseHealth


class HierarchicalFastSlowCfC(nn.Module):
    """L1.2 Slow CfC + Event-Boundary Gate + 30-tick FiLM Predictor + CTM Sync + Flow/Struggle."""

    def __init__(
        self,
        fast_dim: int = 64,
        slow_units: int = 64,
        slow_dim: int = 32,
        tau_slow: float = 24.0,
        alpha_event: float = 0.65,
        alpha_max: float = 0.80,
        event_w_app: float = 2.4,
        event_w_vfe: float = 1.1,
        event_w_delta: float = 1.0,
        event_theta: float = 1.4,
        event_beta: float = 1.2,
        long_horizon_ticks: int = 30,
        long_head_lr: float = 0.001,
        sigreg_weight: float = 0.25,
        ctm_sync_decay: float = 0.35,
        ctm_align_weight: float = 0.55,
        rho_halt: float = 0.82,
        flow_struggle_window: int = 20,
        flow_struggle_ema: float = 0.25,
        slow_std_floor: float = 0.04,
        slow_eff_rank_floor: float = 4.0,
        collapse_history_len: int = 32,
        snapshot_interval_ticks: int = 10,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.fast_dim = int(fast_dim)
        self.slow_units = int(slow_units)
        self.slow_dim = int(slow_dim)
        self.tau_slow = max(20.0, float(tau_slow))
        self.alpha_event = float(alpha_event)
        self.alpha_max = float(alpha_max)
        self.event_w_app = float(event_w_app)
        self.event_w_vfe = float(event_w_vfe)
        self.event_w_delta = float(event_w_delta)
        self.event_theta = float(event_theta)
        self.event_beta = float(event_beta)
        self.long_horizon_ticks = max(1, int(long_horizon_ticks))
        self.long_head_lr = float(long_head_lr)
        self.sigreg_weight = float(sigreg_weight)
        self.ctm_sync_decay = float(ctm_sync_decay)
        self.ctm_align_weight = float(ctm_align_weight)
        self.rho_halt = float(rho_halt)
        self.flow_struggle_window = max(4, int(flow_struggle_window))
        self.flow_struggle_ema = float(flow_struggle_ema)
        self.slow_std_floor = float(slow_std_floor)
        self.slow_eff_rank_floor = float(slow_eff_rank_floor)
        self.collapse_history_len = max(12, int(collapse_history_len))
        self.snapshot_interval_ticks = max(1, int(snapshot_interval_ticks))
        self.device_obj = torch.device(device)

        torch.manual_seed(seed + 707)
        self.cfc_slow = CfC(
            input_size=self.fast_dim,
            units=self.slow_units,
            proj_size=self.slow_dim,
            batch_first=True,
        )
        self.proj_out = nn.Linear(self.slow_units, self.slow_dim)
        nn.init.orthogonal_(self.proj_out.weight, gain=0.85)
        nn.init.zeros_(self.proj_out.bias)

        # Slow-conditioned FiLM 30-tick long-horizon predictor
        self.film_mlp = nn.Sequential(
            nn.Linear(self.slow_dim, 64),
            nn.SiLU(),
            nn.Linear(64, self.fast_dim * 2),
        )
        self.long_pred_mlp = nn.Sequential(
            nn.Linear(self.fast_dim + self.slow_dim, 128),
            nn.SiLU(),
            nn.Linear(128, self.fast_dim),
        )
        # Parallel Fast-only 30-tick baseline head (for ablation & telemetry gain tracking)
        self.fast_only_pred_mlp = nn.Sequential(
            nn.Linear(self.fast_dim, 128),
            nn.SiLU(),
            nn.Linear(128, self.fast_dim),
        )
        # CTM synchronization projection: fast_dim -> slow_dim
        self.sync_proj = nn.Linear(self.fast_dim, self.slow_dim, bias=False)
        nn.init.orthogonal_(self.sync_proj.weight)

        self.to(device=self.device_obj, dtype=torch.float32)

        slow_params = (
            list(self.cfc_slow.parameters())
            + list(self.proj_out.parameters())
            + list(self.film_mlp.parameters())
            + list(self.long_pred_mlp.parameters())
        )
        self.slow_opt = torch.optim.AdamW(slow_params, lr=self.long_head_lr, weight_decay=1e-4)
        self.fast_only_opt = torch.optim.AdamW(
            self.fast_only_pred_mlp.parameters(), lr=self.long_head_lr, weight_decay=1e-4
        )

        # Live FP32 temporal states (all detached)
        self.h_slow = torch.zeros((1, self.slow_units), dtype=torch.float32, device=self.device_obj)
        self.b_slow = torch.zeros(self.slow_dim, dtype=torch.float32, device=self.device_obj)
        self._prev_b_fast: torch.Tensor | None = None
        self._delta_ema: float = 0.15
        self._delta_var: float = 0.02

        # 30-tick delayed queue + small CPU replay buffer to prevent single-regime forgetting
        self._long_queue: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=self.long_horizon_ticks)
        self._long_pairs: deque[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = deque(maxlen=256)
        self.last_long_mse_slow: float = 0.0
        self.last_long_mse_fast: float = 0.0
        self.last_long_gain_ratio: float = 0.0

        # CTM synchronization state
        self._ctm_sync_mat: torch.Tensor | None = None
        self._ctm_prev_sync_mat: torch.Tensor | None = None
        self.last_rho_sync: float = 0.0

        # Flow / Struggle running statistics
        self._vfe_hist: deque[float] = deque(maxlen=self.flow_struggle_window)
        self._gev_hist: deque[float] = deque(maxlen=self.flow_struggle_window)
        self._vfe_ema: float = 0.0
        self._vfe_ema_prev: float = 0.0
        self.flow_score: float = 0.0
        self.struggle_score: float = 0.0
        self.last_g_event: float = 0.0
        self.last_delta_ratio: float = 0.0

        # Slow rank-collapse monitor & healthy snapshot
        self._b_slow_hist: deque[torch.Tensor] = deque(maxlen=self.collapse_history_len)
        self._healthy_snapshot: dict[str, Any] | None = None
        self._snapshot_tick: int = 0
        self.step_count: int = 0
        self.rollback_count: int = 0
        self.last_slow_min_std: float = 0.20
        self.last_slow_eff_rank: float = float(self.slow_dim)
        self._take_healthy_snapshot()

    def _to_train_tensor(self, x: torch.Tensor) -> torch.Tensor:
        return x.detach().clone().to(device=self.device_obj, dtype=torch.float32)

    @torch.no_grad()
    def _take_healthy_snapshot(self) -> None:
        self._healthy_snapshot = {
            "cfc_slow": {k: v.detach().cpu().clone() for k, v in self.cfc_slow.state_dict().items()},
            "proj_out": {k: v.detach().cpu().clone() for k, v in self.proj_out.state_dict().items()},
            "film_mlp": {k: v.detach().cpu().clone() for k, v in self.film_mlp.state_dict().items()},
            "long_pred_mlp": {k: v.detach().cpu().clone() for k, v in self.long_pred_mlp.state_dict().items()},
            "h_slow": self.h_slow.detach().cpu().clone(),
            "b_slow": self.b_slow.detach().cpu().clone(),
        }
        self._snapshot_tick = self.step_count

    @torch.no_grad()
    def _restore_healthy_snapshot(self) -> bool:
        if self._healthy_snapshot is None:
            return False
        snap = self._healthy_snapshot
        self.cfc_slow.load_state_dict({k: v.to(self.device_obj, torch.float32) for k, v in snap["cfc_slow"].items()})
        self.proj_out.load_state_dict({k: v.to(self.device_obj, torch.float32) for k, v in snap["proj_out"].items()})
        self.film_mlp.load_state_dict({k: v.to(self.device_obj, torch.float32) for k, v in snap["film_mlp"].items()})
        self.long_pred_mlp.load_state_dict(
            {k: v.to(self.device_obj, torch.float32) for k, v in snap["long_pred_mlp"].items()}
        )
        self.h_slow = snap["h_slow"].to(self.device_obj, torch.float32).clone()
        self.b_slow = snap["b_slow"].to(self.device_obj, torch.float32).clone()
        self._b_slow_hist.clear()
        return True

    @torch.no_grad()
    def compute_event_gate(
        self,
        b_fast: torch.Tensor,
        vfe_z: float,
        app_switched: bool,
    ) -> tuple[float, float]:
        bf = b_fast.detach().to(device=self.device_obj, dtype=torch.float32).view(-1)
        if self._prev_b_fast is None:
            delta_fast = 0.0
            delta_z = 0.0
        else:
            delta_fast = float(torch.norm(bf - self._prev_b_fast).item())
            std_d = math.sqrt(max(self._delta_var, 1e-4))
            delta_z = (delta_fast - self._delta_ema) / std_d
            if not app_switched:
                diff = delta_fast - self._delta_ema
                self._delta_ema += 0.1 * diff
                self._delta_var = 0.9 * self._delta_var + 0.1 * diff * diff
        z_ev = (
            (self.event_w_app if app_switched else 0.0)
            + self.event_w_vfe * max(0.0, float(vfe_z) - 1.2)
            + self.event_w_delta * max(0.0, float(delta_z) - 1.2)
            - self.event_theta
        )
        g_event = _sigmoid(self.event_beta * z_ev)
        return float(g_event), float(delta_fast)

    def predict_long_horizon(
        self,
        b_fast: torch.Tensor,
        b_slow: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bf = b_fast.to(device=self.device_obj, dtype=torch.float32)
        single = bf.ndim == 1
        if single:
            bf = bf.unsqueeze(0)
        bs = self.b_slow.unsqueeze(0).expand(bf.shape[0], -1) if b_slow is None else b_slow.to(
            device=self.device_obj, dtype=torch.float32
        )
        if bs.ndim == 1:
            bs = bs.unsqueeze(0)
        gamma_beta = self.film_mlp(bs)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        # Slow-conditioned FiLM gate: sigmoid(gamma) lets Slow attenuate noisy instantaneous b_fast
        modulated = torch.sigmoid(gamma) * bf + beta
        pred_slow = self.long_pred_mlp(torch.cat([modulated, bs], dim=-1))
        pred_fast = self.fast_only_pred_mlp(bf)
        if single:
            return pred_slow.squeeze(0), pred_fast.squeeze(0)
        return pred_slow, pred_fast

    def reset_ctm_sync(self) -> None:
        self._ctm_sync_mat = None
        self._ctm_prev_sync_mat = None
        self.last_rho_sync = 0.0

    @torch.no_grad()
    def step_ctm_sync(
        self,
        depth: int,
        b_fast_imagined: torch.Tensor,
        b_slow_override: torch.Tensor | None = None,
    ) -> float:
        """Compute CTM-inspired internal synchronization rho_sync in [0, 1] across deliberation depth."""
        bf = b_fast_imagined.detach().to(device=self.device_obj, dtype=torch.float32).view(-1)
        bs = (self.b_slow if b_slow_override is None else b_slow_override).detach().to(
            device=self.device_obj, dtype=torch.float32
        ).view(-1)
        pf = F.normalize(self.sync_proj(bf), p=2, dim=0, eps=1e-8)
        ps = F.normalize(bs, p=2, dim=0, eps=1e-8)
        outer = torch.outer(pf, ps)
        dec = math.exp(-self.ctm_sync_decay)
        if self._ctm_sync_mat is None or int(depth) <= 1:
            self._ctm_prev_sync_mat = None
            self._ctm_sync_mat = outer.clone()
            align = 0.5 * (1.0 + float(torch.dot(pf, ps).item()))
            self.last_rho_sync = max(0.0, min(1.0, align))
            return self.last_rho_sync
        self._ctm_prev_sync_mat = self._ctm_sync_mat.clone()
        self._ctm_sync_mat = dec * self._ctm_sync_mat + (1.0 - dec) * outer
        align = 0.5 * (1.0 + float(torch.dot(pf, ps).item()))
        cos_stab = float(
            F.cosine_similarity(
                self._ctm_sync_mat.reshape(1, -1), self._ctm_prev_sync_mat.reshape(1, -1), dim=-1, eps=1e-8
            ).item()
        )
        stab = 0.5 * (1.0 + cos_stab)
        w_align = min(0.25, max(0.0, 1.0 - self.ctm_align_weight) * 0.5)
        rho = w_align * align + (1.0 - w_align) * stab
        self.last_rho_sync = max(0.0, min(1.0, float(rho)))
        return self.last_rho_sync

    @torch.no_grad()
    def _compute_slow_health_stats(self) -> tuple[float, float]:
        # Weight-space capacity of Slow projection (immune to user sitting calmly on one screen)
        w = self.proj_out.weight.detach().to(device="cpu", dtype=torch.float32)
        w_svals = torch.linalg.svdvals(w)
        w_eigs = w_svals * w_svals
        w_tot = float(w_eigs.sum().item())
        w_eff_rank = (w_tot * w_tot / float((w_eigs * w_eigs).sum().item() + 1e-12)) if w_tot > 1e-12 else 0.0
        w_min_row = float(torch.min(torch.norm(w, dim=1)).item())

        n = len(self._b_slow_hist)
        if n < 4:
            return w_min_row, float(w_eff_rank)
        mat = torch.stack(list(self._b_slow_hist), dim=0).to(device="cpu", dtype=torch.float32)
        act_min_std = float(torch.min(torch.std(mat, dim=0, unbiased=False)).item())
        centered = mat - mat.mean(dim=0, keepdim=True)
        svals = torch.linalg.svdvals(centered)
        eigs = svals * svals
        tot = float(eigs.sum().item())
        act_eff_rank = (tot * tot / float((eigs * eigs).sum().item() + 1e-12)) if tot > 1e-12 else 0.0

        # If projection weights themselves collapsed (rank-1 or near-zero), report weight stats directly;
        # otherwise use the healthier of weight capacity and activation spread so calm steady Flow never
        # triggers a false-positive rollback.
        if w_eff_rank < self.slow_eff_rank_floor or w_min_row < self.slow_std_floor:
            return float(min(act_min_std, w_min_row)), float(min(act_eff_rank, w_eff_rank))
        return float(max(act_min_std, min(w_min_row, 0.25))), float(max(act_eff_rank, w_eff_rank))

    @torch.no_grad()
    def check_health_and_maybe_rollback(self, min_history: int = 8) -> CollapseHealth:
        min_std, eff_rank = self._compute_slow_health_stats()
        self.last_slow_min_std = min_std
        self.last_slow_eff_rank = eff_rank
        enough = len(self._b_slow_hist) >= min_history
        collapsed = bool(enough and (min_std < self.slow_std_floor or eff_rank < self.slow_eff_rank_floor))
        rollback_triggered = False
        if collapsed:
            if self._restore_healthy_snapshot():
                self.rollback_count += 1
                rollback_triggered = True
                # Restore healthy stats
                self.last_slow_min_std = max(self.slow_std_floor, 0.15)
                self.last_slow_eff_rank = max(self.slow_eff_rank_floor, 8.0)
                min_std = self.last_slow_min_std
                eff_rank = self.last_slow_eff_rank
        elif enough and (self.step_count - self._snapshot_tick) >= self.snapshot_interval_ticks:
            self._take_healthy_snapshot()
        return CollapseHealth(
            slow_min_std=float(min_std),
            slow_eff_rank=float(eff_rank),
            collapsed=collapsed,
            rollback_triggered=rollback_triggered,
            rollback_count=self.rollback_count,
            snapshot_age_ticks=max(0, self.step_count - self._snapshot_tick),
        )

    @torch.no_grad()
    def inject_slow_collapse(self, mode: str = "rank1", scale: float = 1e-4) -> None:
        """Test hook: inject rank-1 / near-constant collapse into Slow projection & history."""
        if mode == "rank1":
            u = torch.ones((self.slow_dim, 1), dtype=torch.float32, device=self.device_obj)
            v = torch.ones((1, self.slow_units), dtype=torch.float32, device=self.device_obj)
            self.proj_out.weight.copy_((u @ v) * float(scale))
            self.proj_out.bias.zero_()
        else:
            self.proj_out.weight.mul_(float(scale))
            self.proj_out.bias.zero_()
        const_b = torch.full((self.slow_dim,), float(scale), dtype=torch.float32, device="cpu")
        self._b_slow_hist.clear()
        for _ in range(max(10, self.collapse_history_len // 2)):
            self._b_slow_hist.append(const_b.clone())
        self.b_slow = const_b.to(self.device_obj, torch.float32)

    def _update_flow_struggle(
        self,
        delta_slow: float,
        vfe_z: float,
        g_event: float,
        idle_seconds: float,
    ) -> tuple[float, float]:
        self._vfe_hist.append(float(vfe_z))
        self._gev_hist.append(float(g_event))
        self._vfe_ema_prev = self._vfe_ema
        self._vfe_ema = 0.75 * self._vfe_ema + 0.25 * float(vfe_z)
        vfe_trend = self._vfe_ema - self._vfe_ema_prev

        w = max(1, len(self._vfe_hist))
        err_rep = sum(1 for z in self._vfe_hist if z >= 1.4) / w
        ev_freq = sum(self._gev_hist) / w
        slow_stab = math.exp(-float(delta_slow) / 0.25)
        m_act = 1.0 if float(idle_seconds) < 60.0 else 0.0
        m_flow = math.exp(-max(0.0, float(idle_seconds) - 12.0) / 25.0)

        flow_raw = m_act * m_flow * _sigmoid(
            2.9 * slow_stab - 1.0 * max(0.0, self._vfe_ema) - 1.6 * err_rep - 1.8 * ev_freq - 0.25
        )
        struggle_raw = m_act * _sigmoid(
            2.8 * err_rep
            + 1.1 * max(0.0, self._vfe_ema - 0.6)
            + 1.4 * max(0.0, vfe_trend)
            + 0.9 * ev_freq
            - 0.7 * slow_stab
            - 1.5
        )
        a = self.flow_struggle_ema
        self.flow_score = max(0.0, min(1.0, (1.0 - a) * self.flow_score + a * flow_raw))
        self.struggle_score = max(0.0, min(1.0, (1.0 - a) * self.struggle_score + a * struggle_raw))
        return self.flow_score, self.struggle_score

    def step(
        self,
        b_fast: torch.Tensor,
        dt: float,
        vfe_z: float,
        app_switched: bool,
        idle_seconds: float,
        plasticity_gain: float = 1.0,
        learn: bool = True,
    ) -> HierarchicalStepOutput:
        eff_dt = max(0.05, min(30.0, float(dt) if math.isfinite(float(dt)) else 1.5))
        bf = b_fast.detach().clone().to(device=self.device_obj, dtype=torch.float32).view(-1)
        g_event, delta_fast = self.compute_event_gate(bf, vfe_z, app_switched)

        # Effective slow integration rate: small under steady noise, opens on event boundary
        alpha_base = 1.0 - math.exp(-eff_dt / self.tau_slow)
        gate_excess = max(0.0, (g_event - 0.35) / 0.65)
        alpha_eff = max(
            0.0,
            min(self.alpha_max, alpha_base + gate_excess * max(0.0, self.alpha_event - alpha_base)),
        )

        with torch.no_grad():
            self.eval()
            ts_slow = torch.tensor([[eff_dt / self.tau_slow]], dtype=torch.float32, device=self.device_obj)
            h_cand, _ = self.cfc_slow.rnn_cell(bf.unsqueeze(0), self.h_slow, ts_slow)
            h_new = (1.0 - alpha_eff) * self.h_slow + alpha_eff * h_cand
            b_new = torch.tanh(self.proj_out(h_new)).squeeze(0)
            delta_slow = float(torch.norm(b_new - self.b_slow).item())
            delta_ratio = delta_slow / max(delta_fast, 1e-6) if self._prev_b_fast is not None else 0.0

            self.h_slow = h_new.detach()
            self.b_slow = b_new.detach()
            self._prev_b_fast = bf.detach()
            self._b_slow_hist.append(self.b_slow.detach().cpu())

            pred_slow_now, pred_fast_now = self.predict_long_horizon(bf, self.b_slow)

        # Online 30-tick delayed long-horizon supervision (strict IEEE FP32, inference_mode-safe)
        if len(self._long_queue) >= self.long_horizon_ticks:
            old_bf, old_bs = self._long_queue[0]
            # 1. Measure genuine prequential (pre-update) 30-tick-ahead MSE on the newly realized target
            with torch.no_grad():
                p_slow_eval, p_fast_eval = self.predict_long_horizon(
                    old_bf.to(self.device_obj, torch.float32),
                    old_bs.to(self.device_obj, torch.float32),
                )
                self.last_long_mse_slow = float(F.mse_loss(p_slow_eval, bf).item())
                self.last_long_mse_fast = float(F.mse_loss(p_fast_eval, bf).item())
            denom = max(self.last_long_mse_fast, 1e-8)
            self.last_long_gain_ratio = (self.last_long_mse_fast - self.last_long_mse_slow) / denom

            # 2. Mini-batch replay update from CPU pair buffer to prevent single-regime forgetting
            self._long_pairs.append((old_bf, old_bs, bf.detach().cpu()))
            if learn:
                n_pairs = len(self._long_pairs)
                bsz = min(16, n_pairs)
                if bsz == n_pairs:
                    idxs = list(range(n_pairs))
                else:
                    perm = torch.randperm(n_pairs - 1)[: bsz - 1].tolist()
                    idxs = perm + [n_pairs - 1]
                obf_b = torch.stack([self._long_pairs[i][0] for i in idxs], dim=0)
                obs_b = torch.stack([self._long_pairs[i][1] for i in idxs], dim=0)
                tgt_b = torch.stack([self._long_pairs[i][2] for i in idxs], dim=0)
                with torch.inference_mode(False), torch.enable_grad():
                    self.train()
                    obf = self._to_train_tensor(obf_b)
                    obs = self._to_train_tensor(obs_b)
                    tgt = self._to_train_tensor(tgt_b)
                    scale = max(0.25, min(2.5, float(plasticity_gain)))
                    for g in self.slow_opt.param_groups:
                        g["lr"] = self.long_head_lr * scale
                    for g in self.fast_only_opt.param_groups:
                        g["lr"] = self.long_head_lr * scale
                    self.slow_opt.zero_grad(set_to_none=True)
                    self.fast_only_opt.zero_grad(set_to_none=True)
                    p_slow, p_fast = self.predict_long_horizon(obf, obs)
                    loss_slow = F.mse_loss(p_slow, tgt)
                    loss_fast = F.mse_loss(p_fast, tgt)
                    if torch.isfinite(loss_slow):
                        loss_slow.backward()
                        nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                        self.slow_opt.step()
                    if torch.isfinite(loss_fast):
                        loss_fast.backward()
                        nn.utils.clip_grad_norm_(self.fast_only_pred_mlp.parameters(), max_norm=1.0)
                        self.fast_only_opt.step()
                    self.slow_opt.zero_grad(set_to_none=True)
                    self.fast_only_opt.zero_grad(set_to_none=True)
                    self.eval()

        self._long_queue.append((bf.detach().cpu(), self.b_slow.detach().cpu()))
        self.step_count += 1
        self.last_g_event = float(g_event)
        self.last_delta_ratio = float(delta_ratio)

        flow, struggle = self._update_flow_struggle(delta_slow, vfe_z, g_event, idle_seconds)
        health = self.check_health_and_maybe_rollback()

        return HierarchicalStepOutput(
            b_slow=self.b_slow.detach(),
            h_slow_norm=float(torch.norm(self.h_slow).item()),
            g_event=float(g_event),
            alpha_eff=float(alpha_eff),
            delta_ratio=float(delta_ratio),
            flow_score=float(flow),
            struggle_score=float(struggle),
            long_horizon=LongHorizonOutput(
                pred_b_fast_30=pred_slow_now.detach(),
                pred_b_fast_30_fast_only=pred_fast_now.detach(),
                long_mse_slow_cond=float(self.last_long_mse_slow),
                long_mse_fast_only=float(self.last_long_mse_fast),
                long_mse_gain_ratio=float(self.last_long_gain_ratio),
            ),
            health=health,
        )

    # ------------------------------------------------------------------ persistence (Schema v6)
    def export_state(self) -> dict[str, Any]:
        return {
            "schema_version": HIERARCHICAL_SCHEMA_VERSION,
            "fast_dim": self.fast_dim,
            "slow_units": self.slow_units,
            "slow_dim": self.slow_dim,
            "tau_slow": self.tau_slow,
            "model_state": {k: v.detach().cpu().to(torch.float32) for k, v in self.state_dict().items()},
            "h_slow": self.h_slow.detach().cpu().to(torch.float32),
            "b_slow": self.b_slow.detach().cpu().to(torch.float32),
            "flow_score": float(self.flow_score),
            "struggle_score": float(self.struggle_score),
            "vfe_ema": float(self._vfe_ema),
            "delta_ema": float(self._delta_ema),
            "delta_var": float(self._delta_var),
            "step_count": int(self.step_count),
            "rollback_count": int(self.rollback_count),
        }

    def import_state(self, state: dict[str, Any]) -> bool:
        if not isinstance(state, dict):
            return False
        if int(state.get("schema_version", -1)) != HIERARCHICAL_SCHEMA_VERSION:
            return False
        if (
            int(state.get("fast_dim", -1)) != self.fast_dim
            or int(state.get("slow_units", -1)) != self.slow_units
            or int(state.get("slow_dim", -1)) != self.slow_dim
        ):
            return False
        ms = state.get("model_state")
        if not isinstance(ms, dict):
            return False
        for v in ms.values():
            if not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or not bool(torch.isfinite(v).all().item()):
                return False
        try:
            self.load_state_dict(ms, strict=True)
        except Exception:
            return False
        h_s = state.get("h_slow")
        b_s = state.get("b_slow")
        if (
            not isinstance(h_s, torch.Tensor)
            or h_s.shape != (1, self.slow_units)
            or not bool(torch.isfinite(h_s).all().item())
        ):
            return False
        if (
            not isinstance(b_s, torch.Tensor)
            or b_s.shape != (self.slow_dim,)
            or not bool(torch.isfinite(b_s).all().item())
        ):
            return False
        self.h_slow = h_s.detach().to(device=self.device_obj, dtype=torch.float32).clone()
        self.b_slow = b_s.detach().to(device=self.device_obj, dtype=torch.float32).clone()
        self.flow_score = float(state.get("flow_score", 0.0))
        self.struggle_score = float(state.get("struggle_score", 0.0))
        self._vfe_ema = float(state.get("vfe_ema", 0.0))
        self._delta_ema = float(state.get("delta_ema", 0.15))
        self._delta_var = float(state.get("delta_var", 0.02))
        self.step_count = int(state.get("step_count", 0))
        self.rollback_count = int(state.get("rollback_count", 0))
        self._b_slow_hist.clear()
        self._take_healthy_snapshot()
        return True
