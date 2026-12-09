"""L1 JEPA x Adaptive-CfC Latent World Model (v2.2).

v2.2 changes
- Tick is split into perceive -> learn_transition -> dream -> commit so the forecast of o_{t+1}
  is conditioned on the action a_t actually executed after observing o_t (v2.0 conditioned the
  forecast on a_{t-1}, i.e. off by one tick).
- dream(): horizon-H latent rollouts for every candidate action (batched), returning per-action
  ensemble disagreement (epistemic), predicted interoception trajectory and predicted visual change.
- consolidate_nap(mode="adamw" | "local"): "local" trains the 5 predictor heads with a
  predictive-coding relaxation + layer-local Hebbian rule (no backprop); obs_proj/CfC stay fixed.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import math
import random
from ncps.torch import CfC
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PerceptOutput:
    z_vis_fused: torch.Tensor        # (vis_dim,)
    z_patches_fused: torch.Tensor    # (num_patches, vis_dim)
    vis_pred_err: float
    patch_pred_errors: torch.Tensor  # (num_patches,)
    extero_err: float
    vfe_zscore: float                # exteroceptive surprise z-score
    intero_prior_mean: torch.Tensor | None  # (intero_dim,) forecast of interoception for this tick
    intero_prior_var: torch.Tensor | None   # (intero_dim,) ensemble variance of that forecast


WORLD_MODEL_SCHEMA_VERSION = 6


@dataclass
class DreamOutput:
    epistemic: torch.Tensor          # (U,) mean ensemble disagreement over the horizon
    intero_traj_mean: torch.Tensor   # (U, intero_dim)
    intero_final: torch.Tensor       # (U, intero_dim)
    vis_change: torch.Tensor         # (U,) 1 - cos(pred z_{t+1}, z_t)
    patch_epistemic: torch.Tensor    # (U, num_patches) disagreement at the first imagined step
    horizon: int
    final_belief: torch.Tensor | None = None  # (U, belief_dim) FP32 terminal imagined belief for CTM sync


@dataclass
class CommitOutput:
    belief: torch.Tensor             # (belief_dim,)
    epistemic_global: float
    patch_epistemic: torch.Tensor    # (num_patches,)
    cfc_hidden_norm: float


@dataclass
class WorldModelOutput:
    """Legacy single-call output (step_and_learn) kept for tests and simple callers."""

    z_vis_fused: torch.Tensor
    z_patches_fused: torch.Tensor
    belief: torch.Tensor
    vis_pred_err: float
    intero_pred_err: float
    total_pred_err: float
    vfe_zscore: float
    patch_pred_errors: torch.Tensor
    epistemic_global: float
    patch_epistemic: torch.Tensor
    dream_epistemic: float
    cfc_hidden_norm: float
    online_loss: float


class _EnsemblePredictorHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, prior_scale: float = 0.50) -> None:
        super().__init__()
        self.prior_scale = float(prior_scale)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # Osband et al. (2018) frozen randomized prior for reliable OOD epistemic disagreement
        self.prior = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )
        for p in self.prior.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.prior_scale * self.prior(x)


def _silu_grad(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


class JEPACfCWorldModel(nn.Module):
    """Latent JEPA world model with trainable CfC beliefs and dual-speed (online + nap) plasticity."""

    def __init__(
        self,
        vis_dim: int = 768,
        text_dim: int = 512,
        intero_dim: int = 4,
        action_dim: int = 8,
        num_patches: int = 12,
        patch_proj_dim: int = 32,
        cfc_input_dim: int = 128,
        cfc_units: int = 96,
        belief_dim: int = 64,
        ensemble_size: int = 5,
        online_lr: float = 0.0015,
        nap_lr: float = 0.001,
        nap_weight_decay: float = 0.0001,
        sigreg_weight: float = 0.35,
        ring_buffer_size: int = 2048,
        nap_local_lr: float = 0.01,
        nap_local_infer_steps: int = 20,
        nap_local_eta_x: float = 0.1,
        nominal_dt: float = 1.5,
        nap_neff_target: float = 3.0,
        nap_dist_target: float = 0.03,
        nap_std_floor: float = 0.05,
        nap_repair_steps: int = 40,
        cfc_online_lr_scale: float = 0.25,
        cfc_grad_clip: float = 0.5,
        min_dt: float = 0.05,
        max_dt: float = 30.0,
        nap_chunk_len: int = 8,
        nap_chunk_batch: int = 16,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.nap_neff_target = nap_neff_target
        self.nap_dist_target = nap_dist_target
        self.nap_std_floor = nap_std_floor
        self.nap_repair_steps = nap_repair_steps
        self.cfc_online_lr_scale = float(cfc_online_lr_scale)
        self.cfc_grad_clip = float(cfc_grad_clip)
        self.min_dt = float(min_dt)
        self.max_dt = float(max_dt)
        self.nap_chunk_len = max(1, int(nap_chunk_len))
        self.nap_chunk_batch = max(4, int(nap_chunk_batch))
        self.vis_dim = vis_dim
        self.text_dim = text_dim
        self.intero_dim = intero_dim
        self.action_dim = action_dim
        self.num_patches = num_patches
        self.patch_proj_dim = patch_proj_dim
        self.cfc_input_dim = cfc_input_dim
        self.cfc_units = cfc_units
        self.belief_dim = belief_dim
        self.ensemble_size = ensemble_size
        self.online_lr = online_lr
        self.nap_lr = nap_lr
        self.nap_weight_decay = nap_weight_decay
        self.sigreg_weight = sigreg_weight
        self.nap_local_lr = nap_local_lr
        self.nap_local_infer_steps = nap_local_infer_steps
        self.nap_local_eta_x = nap_local_eta_x
        self.nominal_dt = nominal_dt
        self.device_obj = torch.device(device)

        torch.manual_seed(seed + 404)
        in_total = vis_dim + text_dim + intero_dim + action_dim + 1  # +1 for obs_mask
        self.obs_proj = nn.Sequential(
            nn.Linear(in_total, cfc_input_dim),
            nn.LayerNorm(cfc_input_dim),
            nn.SiLU(),
        )
        self.cfc = CfC(
            input_size=cfc_input_dim,
            units=cfc_units,
            proj_size=belief_dim,
            batch_first=True,
        )

        gen = torch.Generator(device="cpu").manual_seed(seed + 505)
        rand_mat = torch.randn((vis_dim, patch_proj_dim), generator=gen, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(rand_mat, mode="reduced")
        self.register_buffer("patch_proj", q_mat)

        pred_in = belief_dim + action_dim + 1
        self.pred_out = vis_dim + intero_dim + num_patches * patch_proj_dim
        self.ensemble_heads = nn.ModuleList(
            [_EnsemblePredictorHead(pred_in, 128, self.pred_out) for _ in range(ensemble_size)]
        )

        self.to(device=self.device_obj, dtype=torch.float32)

        self.online_opt = torch.optim.SGD(
            [
                {
                    "params": list(self.obs_proj.parameters()) + list(self.ensemble_heads.parameters()),
                    "lr": self.online_lr,
                    "lr_mult": 1.0,
                },
                {
                    "params": list(self.cfc.parameters()),
                    "lr": self.online_lr * self.cfc_online_lr_scale,
                    "lr_mult": self.cfc_online_lr_scale,
                },
            ],
            lr=self.online_lr,
        )
        self.nap_opt = torch.optim.AdamW(
            [
                {
                    "params": list(self.obs_proj.parameters()) + list(self.ensemble_heads.parameters()),
                    "lr": self.nap_lr,
                    "lr_mult": 1.0,
                },
                {
                    "params": list(self.cfc.parameters()),
                    "lr": self.nap_lr * self.cfc_online_lr_scale,
                    "lr_mult": self.cfc_online_lr_scale,
                },
            ],
            lr=self.nap_lr,
            weight_decay=self.nap_weight_decay,
        )

        # Live temporal state (all detached)
        self.hx: torch.Tensor | None = None
        self.last_belief = torch.zeros(belief_dim, dtype=torch.float32, device=self.device_obj)
        self._cur: dict[str, object] | None = None        # current observation awaiting commit
        self._prev_rec: dict[str, object] | None = None   # committed (z_t, a_t, hx_{t-1}) awaiting o_{t+1}
        self._prev_pred: dict[str, torch.Tensor] | None = None  # forecast of o_{t+1}

        self.vfe_ema_mean: float = 0.35
        self.vfe_ema_var: float = 0.04
        self.step_count: int = 0
        self.nap_count: int = 0
        self.local_nap_count: int = 0
        self.last_min_std_b: float = 0.25
        self.episode_seq_id: int = 0
        self.last_cfc_grad_norm: float = 0.0

        # RAM ring buffer for nap consolidation (float16 on CPU, zero SSD wear)
        self.ring_buffer: deque[dict[str, object]] = deque(maxlen=ring_buffer_size)
        # v3.5 deliberation: posterior over ensemble members (log-weights), forgetting factor, evidence gain
        self.member_logw = torch.zeros(ensemble_size, dtype=torch.float32, device=self.device_obj)
        self.member_decay = 0.9
        self.member_kappa = 1.0
        self.last_member_err: torch.Tensor | None = None

    # ------------------------------------------------------------------ helpers
    def fuse_fovea(
        self,
        z_global: torch.Tensor,
        z_patches: torch.Tensor,
        z_fovea: torch.Tensor | None,
        target_patch: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zg = F.normalize(z_global.to(device=self.device_obj, dtype=torch.float32), dim=0, eps=1e-8)
        zp = F.normalize(z_patches.to(device=self.device_obj, dtype=torch.float32), dim=1, eps=1e-8).clone()
        if z_fovea is not None and 0 <= target_patch < self.num_patches:
            zf = F.normalize(z_fovea.to(device=self.device_obj, dtype=torch.float32), dim=0, eps=1e-8)
            zg = F.normalize(0.65 * zg + 0.35 * zf, dim=0, eps=1e-8)
            zp[target_patch] = F.normalize(0.40 * zp[target_patch] + 0.60 * zf, dim=0, eps=1e-8)
        return zg, zp

    def _split_pred(self, raw_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_hat = F.normalize(raw_pred[..., : self.vis_dim], dim=-1, eps=1e-8)
        i_start = self.vis_dim
        i_end = i_start + self.intero_dim
        intero_hat = torch.sigmoid(raw_pred[..., i_start:i_end])
        p_hat = raw_pred[..., i_end:].reshape(*raw_pred.shape[:-1], self.num_patches, self.patch_proj_dim)
        return z_hat, intero_hat, p_hat

    def _to_train_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Materialize a normal autograd-capable FP32 tensor even if x came from inference_mode()."""
        return x.detach().clone().to(device=self.device_obj, dtype=torch.float32)

    def reset_episode(self, reset_hx: bool = True) -> None:
        """Start a new contiguous episode sequence (e.g. after sleep or long discontinuity)."""
        self.episode_seq_id += 1
        self._prev_rec = None
        self._prev_pred = None
        if reset_hx:
            self.hx = None

    def _encode_step(
        self,
        z_vis: torch.Tensor,
        z_txt: torch.Tensor,
        intero: torch.Tensor,
        action_vec: torch.Tensor,
        dt_in: torch.Tensor,
        hx: torch.Tensor | None,
        obs_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, ...) -> belief (B, belief_dim), new hx (B, cfc_units). Supports irregular dt in [min_dt, max_dt] and obs_mask."""
        bsz = z_vis.shape[0]
        if obs_mask is None:
            m = torch.ones((bsz, 1), dtype=torch.float32, device=z_vis.device)
        else:
            m = obs_mask.to(device=z_vis.device, dtype=torch.float32).clamp(0.0, 1.0).view(bsz, 1)
        cat = torch.cat([z_vis * m, z_txt * m, intero, action_vec, m], dim=-1)
        proj = self.obs_proj(cat)
        h_state = (
            torch.zeros((proj.shape[0], self.cfc.state_size), dtype=torch.float32, device=proj.device)
            if hx is None
            else hx.to(device=proj.device, dtype=torch.float32)
        )
        ts = torch.clamp(dt_in.to(device=proj.device, dtype=torch.float32), self.min_dt, self.max_dt).view(-1, 1)
        h_out, new_hx = self.cfc.rnn_cell(proj, h_state, ts)
        return self.cfc.fc(h_out), new_hx

    def _head_input(self, belief: torch.Tensor, action_vec: torch.Tensor, dt_out: torch.Tensor) -> torch.Tensor:
        dt_clamped = torch.clamp(dt_out.to(device=belief.device, dtype=torch.float32), self.min_dt, self.max_dt)
        dt_norm = (torch.log1p(dt_clamped) / math.log1p(self.max_dt)).view(-1, 1)
        return torch.cat([belief, action_vec, dt_norm], dim=-1)

    def _predict_ensemble(
        self,
        belief: torch.Tensor,
        action_vec: torch.Tensor,
        dt_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        head_in = self._head_input(belief, action_vec, dt_out)
        stacked = torch.stack([head(head_in) for head in self.ensemble_heads], dim=0)  # (E, B, out)
        return self._split_pred(stacked)

    def _compute_loss(
        self,
        z_vis: torch.Tensor,
        z_txt: torch.Tensor,
        intero: torch.Tensor,
        action_vec: torch.Tensor,
        dt_in: torch.Tensor,
        dt_out: torch.Tensor,
        next_z_vis: torch.Tensor,
        next_intero: torch.Tensor,
        next_p_target: torch.Tensor,
        hx: torch.Tensor | None,
        with_sigreg: bool,
        pred_weight: float = 1.0,
        sigreg_scale: float = 1.0,
        obs_mask: torch.Tensor | None = None,
        next_obs_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        belief, _ = self._encode_step(z_vis, z_txt, intero, action_vec, dt_in, hx, obs_mask=obs_mask)
        z_hats, intero_hats, p_hats = self._predict_ensemble(belief, action_vec, dt_out)

        nz = F.normalize(next_z_vis, dim=-1, eps=1e-8).unsqueeze(0)
        ni = next_intero.unsqueeze(0)
        np_t = next_p_target.unsqueeze(0)

        if next_obs_mask is None:
            vis_loss = (1.0 - torch.sum(z_hats * nz, dim=-1)).mean()
            patch_loss = F.mse_loss(p_hats, np_t.expand_as(p_hats))
        else:
            nm = next_obs_mask.to(device=z_vis.device, dtype=torch.float32).clamp(0.0, 1.0).view(1, -1)
            denom = nm.sum().clamp(min=1.0)
            vis_loss = ((1.0 - torch.sum(z_hats * nz, dim=-1)) * nm).sum() / (denom * z_hats.shape[0])
            p_err = torch.mean((p_hats - np_t.expand_as(p_hats)) ** 2, dim=(-2, -1))
            patch_loss = (p_err * nm).sum() / (denom * p_hats.shape[0])
        intero_loss = F.mse_loss(intero_hats, ni.expand_as(intero_hats))
        total = pred_weight * (vis_loss + 0.5 * intero_loss + 0.5 * patch_loss)

        min_std_b = float(torch.min(torch.std(belief, dim=0, unbiased=False)).item()) if belief.shape[0] > 1 else 0.25
        if with_sigreg and belief.shape[0] >= 4:
            std_b = torch.std(belief, dim=0, unbiased=False)
            var_loss = torch.mean(F.relu(0.30 - std_b) ** 2) + 2.0 * F.relu(0.12 - torch.min(std_b))
            b_centered = belief - torch.mean(belief, dim=0, keepdim=True)
            cov = (b_centered.t() @ b_centered) / max(1, belief.shape[0] - 1)
            off_diag = cov - torch.diag(torch.diag(cov))
            cov_loss = torch.mean(off_diag * off_diag)
            total = total + self.sigreg_weight * sigreg_scale * (var_loss + 0.2 * cov_loss)
        return total, min_std_b

    # ------------------------------------------------------------------ live tick API
    @torch.no_grad()
    def perceive(
        self,
        z_global: torch.Tensor,
        z_patches: torch.Tensor,
        z_txt: torch.Tensor,
        z_fovea: torch.Tensor | None = None,
        target_patch: int = 0,
        obs_mask: float = 1.0,
    ) -> PerceptOutput:
        """Phase 1: fuse fovea, score o_t against the forecast committed at t-1 (no learning)."""
        mask_val = 1.0 if float(obs_mask) >= 0.5 else 0.0
        z_vis_fused, z_patches_fused = self.fuse_fovea(z_global, z_patches, z_fovea, target_patch)
        p_target = z_patches_fused @ self.patch_proj
        z_txt_f = F.normalize(z_txt.to(device=self.device_obj, dtype=torch.float32), dim=0, eps=1e-8)

        prior_mean: torch.Tensor | None = None
        prior_var: torch.Tensor | None = None
        if mask_val < 0.5:
            vis_err = 0.0
            patch_errs = torch.zeros((self.num_patches,), dtype=torch.float32, device=self.device_obj)
            if self._prev_pred is not None:
                prior_mean = self._prev_pred["i"].detach().cpu()
                prior_var = self._prev_pred["i_var"].detach().cpu()
                z_vis_fused = self._prev_pred["z"].detach().clone()
            extero_err = 0.0
            vfe_z = 0.0
        else:
            if self._prev_pred is not None:
                vis_err = float((1.0 - torch.sum(self._prev_pred["z"] * z_vis_fused)).item())
                zm = self._prev_pred.get("z_members")
                if isinstance(zm, torch.Tensor):
                    self.update_member_belief(1.0 - zm @ z_vis_fused)
                patch_errs = torch.mean((self._prev_pred["p"] - p_target) ** 2, dim=-1)
                prior_mean = self._prev_pred["i"].detach().cpu()
                prior_var = self._prev_pred["i_var"].detach().cpu()
            else:
                vis_err = 0.25
                patch_errs = torch.full((self.num_patches,), 0.02, dtype=torch.float32, device=self.device_obj)
            extero_err = vis_err + 0.35 * float(torch.mean(patch_errs).item())

            if self.step_count == 0:
                self.vfe_ema_mean = extero_err
                self.vfe_ema_var = max(0.02, (extero_err * 0.25) ** 2)
                vfe_z = 0.0
            else:
                std = math.sqrt(max(self.vfe_ema_var, 1e-5))
                vfe_z = max(-4.0, min(8.0, (extero_err - self.vfe_ema_mean) / std))
                alpha = 0.1
                diff = extero_err - self.vfe_ema_mean
                self.vfe_ema_mean += alpha * diff
                self.vfe_ema_var = (1.0 - alpha) * self.vfe_ema_var + alpha * (diff * diff)

        self._cur = {
            "z_vis": z_vis_fused.detach().clone(),
            "z_txt": z_txt_f.detach().clone(),
            "p_target": p_target.detach().clone(),
            "intero": None,
            "dt_in": self.nominal_dt,
            "obs_mask": mask_val,
        }
        return PerceptOutput(
            z_vis_fused=z_vis_fused.detach(),
            z_patches_fused=z_patches_fused.detach(),
            vis_pred_err=vis_err,
            patch_pred_errors=patch_errs.detach(),
            extero_err=extero_err,
            vfe_zscore=float(vfe_z),
            intero_prior_mean=prior_mean,
            intero_prior_var=prior_var,
        )

    def learn_transition(
        self,
        intero_now: torch.Tensor,
        dt: float,
        plasticity_gain: float = 1.0,
        salience_hint: float = 1.0,
        vfe_z: float = 0.0,
        learn: bool = True,
        obs_mask: float | None = None,
    ) -> tuple[float, float]:
        """Phase 2: close the transition (o_{t-1}, a_{t-1}) -> o_t, store it, and learn online.

        Returns (intero_pred_err, online_loss).
        """
        if self._cur is None:
            raise RuntimeError("perceive() must be called before learn_transition()")
        raw_dt = float(dt)
        discontinuous = (not math.isfinite(raw_dt)) or (raw_dt > self.max_dt)
        if discontinuous:
            self.episode_seq_id += 1
            self.hx = None
            eff_dt = self.max_dt if math.isfinite(raw_dt) else self.nominal_dt
        else:
            eff_dt = max(self.min_dt, min(self.max_dt, raw_dt))

        intero_f = intero_now.detach().clone().to(device=self.device_obj, dtype=torch.float32).view(self.intero_dim)
        self._cur["intero"] = intero_f
        self._cur["dt_in"] = eff_dt
        if obs_mask is not None:
            self._cur["obs_mask"] = 1.0 if float(obs_mask) >= 0.5 else 0.0
        cur_mask = float(self._cur.get("obs_mask", 1.0))

        intero_err = 0.01
        if self._prev_pred is not None and not discontinuous:
            intero_err = float(F.mse_loss(self._prev_pred["i"], intero_f).item())

        online_loss = 0.0
        prev = None if discontinuous else self._prev_rec
        if discontinuous:
            self._prev_rec = None
        if prev is not None:
            sal = max(0.2, float(salience_hint) + max(0.0, vfe_z) * 0.5)
            prev_hx = prev.get("hx")
            if isinstance(prev_hx, torch.Tensor):
                hx_fp16 = prev_hx.detach().view(-1).clamp(-1e4, 1e4).to(device="cpu", dtype=torch.float16)
            else:
                hx_fp16 = torch.zeros((self.cfc_units,), dtype=torch.float16)
            prev_mask = float(prev.get("obs_mask", 1.0))
            self.ring_buffer.append(
                {
                    "z_vis": prev["z_vis"].detach().cpu().to(torch.float16),
                    "z_txt": prev["z_txt"].detach().cpu().to(torch.float16),
                    "intero": prev["intero"].detach().cpu().to(torch.float16),
                    "action": prev["action"].detach().cpu().to(torch.float16),
                    "dt": float(prev["dt_in"]),
                    "dt_out": float(eff_dt),
                    "next_z_vis": self._cur["z_vis"].detach().cpu().to(torch.float16),
                    "next_intero": intero_f.detach().cpu().to(torch.float16),
                    "next_p_target": self._cur["p_target"].detach().cpu().to(torch.float16),
                    "hx_fp16": hx_fp16,
                    "episode_seq_id": int(prev.get("episode_seq_id", self.episode_seq_id)),
                    "obs_mask": prev_mask,
                    "next_obs_mask": cur_mask,
                    "salience": sal,
                }
            )
            if learn:
                with torch.inference_mode(False), torch.enable_grad():
                    self.train()
                    gain = max(0.25, min(2.5, float(plasticity_gain)))
                    for g in self.online_opt.param_groups:
                        g["lr"] = self.online_lr * float(g.get("lr_mult", 1.0)) * gain
                    self.online_opt.zero_grad(set_to_none=True)
                    hx_t = self._to_train_tensor(prev_hx) if isinstance(prev_hx, torch.Tensor) else None
                    loss_t, _ = self._compute_loss(
                        z_vis=self._to_train_tensor(prev["z_vis"]).unsqueeze(0),
                        z_txt=self._to_train_tensor(prev["z_txt"]).unsqueeze(0),
                        intero=self._to_train_tensor(prev["intero"]).unsqueeze(0),
                        action_vec=self._to_train_tensor(prev["action"]).unsqueeze(0),
                        dt_in=torch.tensor([float(prev["dt_in"])], dtype=torch.float32, device=self.device_obj),
                        dt_out=torch.tensor([eff_dt], dtype=torch.float32, device=self.device_obj),
                        next_z_vis=self._to_train_tensor(self._cur["z_vis"]).unsqueeze(0),
                        next_intero=self._to_train_tensor(intero_f).unsqueeze(0),
                        next_p_target=self._to_train_tensor(self._cur["p_target"]).unsqueeze(0),
                        hx=hx_t,
                        with_sigreg=False,
                        obs_mask=torch.tensor([prev_mask], dtype=torch.float32, device=self.device_obj),
                        next_obs_mask=torch.tensor([cur_mask], dtype=torch.float32, device=self.device_obj),
                    )
                    if torch.isfinite(loss_t):
                        loss_t.backward()
                        cfc_norm = nn.utils.clip_grad_norm_(self.cfc.parameters(), max_norm=self.cfc_grad_clip)
                        nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                        grads_ok = all(
                            p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in self.parameters()
                        )
                        if grads_ok:
                            self.online_opt.step()
                            online_loss = float(loss_t.item())
                            self.last_cfc_grad_norm = float(cfc_norm.item()) if torch.isfinite(cfc_norm) else 0.0
                    self.online_opt.zero_grad(set_to_none=True)
                    self.eval()
        return intero_err, online_loss

    @torch.no_grad()
    def update_member_belief(self, member_err: torch.Tensor) -> None:
        """Belief over which ensemble member (world hypothesis) predicts best: a forgetting Bayes update with
        likelihood exp(-kappa * relative error). Used by deliberation; the normal 1-step tick averages members."""
        err = member_err.detach().float().view(-1)
        if self.member_logw.numel() != err.numel():
            self.member_logw = torch.zeros_like(err)
        rel = (err - err.min()) / (err.mean() + 1e-6)
        self.member_logw = self.member_decay * self.member_logw.to(err.device) - self.member_kappa * rel
        self.member_logw = self.member_logw - self.member_logw.max()
        self.last_member_err = err

    @property
    def member_weights(self) -> torch.Tensor:
        return torch.softmax(self.member_logw, dim=0)

    def _resolve_schedule(
        self,
        schedule: torch.Tensor | list[float] | None,
        horizon: int,
        default_val: float,
        lo: float,
        hi: float,
    ) -> list[float]:
        if schedule is None:
            return [default_val] * horizon
        vals = schedule.detach().cpu().tolist() if isinstance(schedule, torch.Tensor) else list(schedule)
        if not vals:
            return [default_val] * horizon
        out: list[float] = []
        for k in range(horizon):
            raw = float(vals[min(k, len(vals) - 1)])
            out.append(max(lo, min(hi, raw if math.isfinite(raw) else default_val)))
        return out

    @torch.no_grad()
    def dream_deep(
        self,
        action_vecs: torch.Tensor,
        horizon: int = 6,
        policy: str = "act_then_quiet",
        quiet_vec: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        dt_schedule: torch.Tensor | list[float] | None = None,
        obs_mask_schedule: torch.Tensor | list[float] | None = None,
    ) -> DreamOutput:
        """Deliberation: every ensemble member imagines its *own* trajectory (no averaging between steps) for
        `horizon` steps; epistemic value = posterior-weighted trajectory disagreement, intero = weighted mean."""
        if self._cur is None or self._cur.get("intero") is None:
            raise RuntimeError("perceive() and learn_transition() must run before dream_deep()")
        self.eval()
        acts = action_vecs.to(device=self.device_obj, dtype=torch.float32)
        n_u, n_e = acts.shape[0], len(self.ensemble_heads)
        w = (weights if weights is not None else self.member_weights).to(self.device_obj, torch.float32).view(n_e, 1)
        horizon = max(1, int(horizon))
        dt_list = self._resolve_schedule(dt_schedule, horizon, self.nominal_dt, self.min_dt, self.max_dt)
        mask_list = self._resolve_schedule(obs_mask_schedule, horizon, 1.0, 0.0, 1.0)
        if quiet_vec is None:
            quiet_vec = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device_obj)
            quiet_vec[0] = 1.0
        rep_eu = lambda t: t.view(1, *t.shape).expand(n_e, *t.shape).reshape(n_e * t.shape[0], *t.shape[1:])  # noqa: E731
        acts_b = rep_eu(acts)
        quiet_b = quiet_vec.to(self.device_obj, torch.float32).view(1, -1).expand(n_e * n_u, -1)
        z0 = self._cur["z_vis"].view(1, -1).expand(n_u, -1)
        z_in = rep_eu(z0)
        txt = self._cur["z_txt"].view(1, -1).expand(n_e * n_u, -1)
        intero_last = self._cur["intero"].view(1, -1).expand(n_e * n_u, -1)
        hx = self.hx.expand(n_e * n_u, -1).contiguous() if self.hx is not None else None
        dt_in0 = torch.full((n_e * n_u,), float(self._cur["dt_in"]), dtype=torch.float32, device=self.device_obj)
        mask0 = float(self._cur.get("obs_mask", 1.0))

        ep_sum = torch.zeros(n_u, dtype=torch.float32, device=self.device_obj)
        intero_sum = torch.zeros((n_u, self.intero_dim), dtype=torch.float32, device=self.device_obj)
        vis_change = torch.zeros(n_u, dtype=torch.float32, device=self.device_obj)
        patch_ep0 = torch.zeros((n_u, self.num_patches), dtype=torch.float32, device=self.device_obj)
        i_mean = intero_last[:n_u]
        final_belief_u = self.last_belief.view(1, -1).expand(n_u, -1).clone()

        def wvar(x: torch.Tensor) -> torch.Tensor:  # x (E, U, ...) -> weighted variance over members (U, ...)
            ww = w.view(n_e, *([1] * (x.dim() - 1)))
            mu = torch.sum(ww * x, dim=0)
            return torch.sum(ww * (x - mu) ** 2, dim=0)

        for k in range(horizon):
            a_k = acts_b if (k == 0 or policy == "repeat") else quiet_b
            dt_in_k = dt_in0 if k == 0 else torch.full(
                (n_e * n_u,), dt_list[k - 1], dtype=torch.float32, device=self.device_obj
            )
            dt_out_k = torch.full((n_e * n_u,), dt_list[k], dtype=torch.float32, device=self.device_obj)
            m_k = mask0 if k == 0 else mask_list[k]
            m_t = torch.full((n_e * n_u,), m_k, dtype=torch.float32, device=self.device_obj)
            belief, hx = self._encode_step(z_in, txt, intero_last, a_k, dt_in_k, hx, obs_mask=m_t)
            b_eu = belief.view(n_e, n_u, -1)
            final_belief_u = torch.sum(w.view(n_e, 1, 1) * b_eu, dim=0)
            head_in = self._head_input(belief, a_k, dt_out_k).view(n_e, n_u, -1)
            raw = torch.stack([self.ensemble_heads[e](head_in[e]) for e in range(n_e)], dim=0)  # (E, U, out)
            z_h, i_h, p_h = self._split_pred(raw)
            ep_sum += torch.mean(wvar(z_h), dim=-1)
            i_mean = torch.sum(w.view(n_e, 1, 1) * i_h, dim=0)
            intero_sum += i_mean
            if k == 0:
                vis_change = torch.sum(w.view(n_e, 1) * (1.0 - torch.sum(z_h * z0.unsqueeze(0), dim=-1)), dim=0)
                patch_ep0 = torch.mean(wvar(p_h), dim=-1)
            if m_k >= 0.5:
                z_in = z_h.reshape(n_e * n_u, -1)
            intero_last = i_h.reshape(n_e * n_u, -1)

        return DreamOutput(
            epistemic=(ep_sum / horizon).detach(),
            intero_traj_mean=(intero_sum / horizon).detach(),
            intero_final=i_mean.detach(),
            vis_change=vis_change.detach(),
            patch_epistemic=patch_ep0.detach(),
            horizon=horizon,
            final_belief=final_belief_u.detach(),
        )

    @torch.no_grad()
    def dream(
        self,
        action_vecs: torch.Tensor,
        horizon: int = 3,
        policy: str = "act_then_quiet",
        quiet_vec: torch.Tensor | None = None,
        dt_schedule: torch.Tensor | list[float] | None = None,
        obs_mask_schedule: torch.Tensor | list[float] | None = None,
    ) -> DreamOutput:
        """Phase 3: imagine H steps ahead for each candidate action (batched over U actions)."""
        if self._cur is None or self._cur.get("intero") is None:
            raise RuntimeError("perceive() and learn_transition() must run before dream()")
        self.eval()
        acts = action_vecs.to(device=self.device_obj, dtype=torch.float32)
        n_u = acts.shape[0]
        horizon = max(1, int(horizon))
        dt_list = self._resolve_schedule(dt_schedule, horizon, self.nominal_dt, self.min_dt, self.max_dt)
        mask_list = self._resolve_schedule(obs_mask_schedule, horizon, 1.0, 0.0, 1.0)
        if quiet_vec is None:
            quiet_vec = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device_obj)
            quiet_vec[0] = 1.0
        quiet = quiet_vec.to(device=self.device_obj, dtype=torch.float32).view(1, -1).expand(n_u, -1)

        z0 = self._cur["z_vis"].view(1, -1).expand(n_u, -1)
        txt = self._cur["z_txt"].view(1, -1).expand(n_u, -1)
        intero = self._cur["intero"].view(1, -1).expand(n_u, -1)
        hx = self.hx.expand(n_u, -1).contiguous() if self.hx is not None else None
        dt_in0 = torch.full((n_u,), float(self._cur["dt_in"]), dtype=torch.float32, device=self.device_obj)
        mask0 = float(self._cur.get("obs_mask", 1.0))

        z_in = z0
        ep_sum = torch.zeros(n_u, dtype=torch.float32, device=self.device_obj)
        intero_sum = torch.zeros((n_u, self.intero_dim), dtype=torch.float32, device=self.device_obj)
        vis_change = torch.zeros(n_u, dtype=torch.float32, device=self.device_obj)
        patch_ep0 = torch.zeros((n_u, self.num_patches), dtype=torch.float32, device=self.device_obj)
        intero_last = intero
        final_belief_u = self.last_belief.view(1, -1).expand(n_u, -1).clone()
        for k in range(horizon):
            a_k = acts if (k == 0 or policy == "repeat") else quiet
            dt_in_k = dt_in0 if k == 0 else torch.full((n_u,), dt_list[k - 1], dtype=torch.float32, device=self.device_obj)
            dt_out_k = torch.full((n_u,), dt_list[k], dtype=torch.float32, device=self.device_obj)
            m_k = mask0 if k == 0 else mask_list[k]
            m_t = torch.full((n_u,), m_k, dtype=torch.float32, device=self.device_obj)
            belief, hx = self._encode_step(z_in, txt, intero_last, a_k, dt_in_k, hx, obs_mask=m_t)
            final_belief_u = belief
            z_hats, i_hats, p_hats = self._predict_ensemble(belief, a_k, dt_out_k)  # (E, U, ...)
            ep_sum += torch.mean(torch.var(z_hats, dim=0, unbiased=False), dim=-1)
            z_mean = F.normalize(torch.mean(z_hats, dim=0), dim=-1, eps=1e-8)
            i_mean = torch.mean(i_hats, dim=0)
            intero_sum += i_mean
            if k == 0:
                vis_change = 1.0 - torch.sum(z_mean * z0, dim=-1)
                patch_ep0 = torch.mean(torch.var(p_hats, dim=0, unbiased=False), dim=-1)
            if m_k >= 0.5:
                z_in = z_mean
            intero_last = i_mean

        return DreamOutput(
            epistemic=(ep_sum / horizon).detach(),
            intero_traj_mean=(intero_sum / horizon).detach(),
            intero_final=intero_last.detach(),
            vis_change=vis_change.detach(),
            patch_epistemic=patch_ep0.detach(),
            horizon=horizon,
            final_belief=final_belief_u.detach(),
        )

    @torch.no_grad()
    def commit(self, action_vec: torch.Tensor) -> CommitOutput:
        """Phase 4: advance the CfC belief with the executed action a_t and forecast o_{t+1}."""
        if self._cur is None or self._cur.get("intero") is None:
            raise RuntimeError("perceive() and learn_transition() must run before commit()")
        self.eval()
        act = action_vec.to(device=self.device_obj, dtype=torch.float32).view(1, self.action_dim)
        hx_before = self.hx.detach().clone() if self.hx is not None else None
        dt_in = torch.tensor([float(self._cur["dt_in"])], dtype=torch.float32, device=self.device_obj)
        cur_mask = float(self._cur.get("obs_mask", 1.0))
        m_t = torch.tensor([cur_mask], dtype=torch.float32, device=self.device_obj)
        belief_b, new_hx = self._encode_step(
            self._cur["z_vis"].unsqueeze(0),
            self._cur["z_txt"].unsqueeze(0),
            self._cur["intero"].unsqueeze(0),
            act,
            dt_in,
            self.hx,
            obs_mask=m_t,
        )
        self.hx = new_hx.detach().clone()
        self.last_belief = belief_b.squeeze(0).detach().clone()

        dt_nom = torch.tensor([self.nominal_dt], dtype=torch.float32, device=self.device_obj)
        z_hats, i_hats, p_hats = self._predict_ensemble(belief_b, act, dt_nom)
        z_h = z_hats.squeeze(1)
        i_h = i_hats.squeeze(1)
        p_h = p_hats.squeeze(1)
        epistemic_global = float(torch.mean(torch.var(z_h, dim=0, unbiased=False)).item())
        patch_epistemic = torch.mean(torch.var(p_h, dim=0, unbiased=False), dim=-1)
        self._prev_pred = {
            "z_members": z_h.detach(),
            "z": F.normalize(torch.mean(z_h, dim=0), dim=0, eps=1e-8).detach(),
            "i": torch.mean(i_h, dim=0).detach(),
            "i_var": torch.var(i_h, dim=0, unbiased=False).detach(),
            "p": torch.mean(p_h, dim=0).detach(),
        }
        self._prev_rec = {
            "z_vis": self._cur["z_vis"],
            "z_txt": self._cur["z_txt"],
            "intero": self._cur["intero"],
            "action": act.squeeze(0).detach().clone(),
            "dt_in": float(self._cur["dt_in"]),
            "hx": hx_before,
            "episode_seq_id": int(self.episode_seq_id),
            "obs_mask": cur_mask,
        }
        self.step_count += 1
        return CommitOutput(
            belief=self.last_belief,
            epistemic_global=epistemic_global,
            patch_epistemic=patch_epistemic.detach(),
            cfc_hidden_norm=float(torch.norm(self.hx).item()),
        )

    def step_and_learn(
        self,
        z_global: torch.Tensor,
        z_patches: torch.Tensor,
        z_txt: torch.Tensor,
        intero_vec: torch.Tensor,
        action_vec: torch.Tensor,
        dt: float,
        z_fovea: torch.Tensor | None = None,
        target_patch: int = 0,
        plasticity_gain: float = 1.0,
        salience_hint: float = 1.0,
        learn: bool = True,
    ) -> WorldModelOutput:
        """Convenience wrapper: perceive -> learn_transition -> commit(action_vec) -> quiet dream."""
        per = self.perceive(z_global, z_patches, z_txt, z_fovea=z_fovea, target_patch=target_patch)
        intero_err, online_loss = self.learn_transition(
            intero_vec, dt, plasticity_gain=plasticity_gain, salience_hint=salience_hint,
            vfe_z=per.vfe_zscore, learn=learn,
        )
        act = action_vec.to(device=self.device_obj, dtype=torch.float32).view(1, self.action_dim)
        dream = self.dream(act, horizon=2)
        com = self.commit(action_vec)
        return WorldModelOutput(
            z_vis_fused=per.z_vis_fused,
            z_patches_fused=per.z_patches_fused,
            belief=com.belief,
            vis_pred_err=per.vis_pred_err,
            intero_pred_err=intero_err,
            total_pred_err=per.extero_err + 0.5 * intero_err,
            vfe_zscore=per.vfe_zscore,
            patch_pred_errors=per.patch_pred_errors,
            epistemic_global=com.epistemic_global,
            patch_epistemic=com.patch_epistemic,
            dream_epistemic=float(dream.epistemic[0].item()),
            cfc_hidden_norm=com.cfc_hidden_norm,
            online_loss=online_loss,
        )

    # ------------------------------------------------------------------ nap consolidation
    def _batch_from(self, batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        def stack(key: str) -> torch.Tensor:
            return torch.stack([b[key] for b in batch]).to(device=self.device_obj, dtype=torch.float32)

        hx_list = [
            b["hx_fp16"].to(device=self.device_obj, dtype=torch.float32)
            if isinstance(b.get("hx_fp16"), torch.Tensor)
            else torch.zeros((self.cfc_units,), dtype=torch.float32, device=self.device_obj)
            for b in batch
        ]
        hx = torch.nan_to_num(torch.stack(hx_list, dim=0), nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "z_vis": stack("z_vis"),
            "z_txt": stack("z_txt"),
            "intero": stack("intero"),
            "action": stack("action"),
            "dt_in": torch.tensor([float(b["dt"]) for b in batch], dtype=torch.float32, device=self.device_obj),
            "dt_out": torch.tensor(
                [float(b.get("dt_out", b["dt"])) for b in batch], dtype=torch.float32, device=self.device_obj
            ),
            "nz": stack("next_z_vis"),
            "ni": stack("next_intero"),
            "np": stack("next_p_target"),
            "hx": hx,
            "obs_mask": torch.tensor(
                [float(b.get("obs_mask", 1.0)) for b in batch], dtype=torch.float32, device=self.device_obj
            ),
            "next_obs_mask": torch.tensor(
                [float(b.get("next_obs_mask", 1.0)) for b in batch], dtype=torch.float32, device=self.device_obj
            ),
        }

    def _find_contiguous_chunk_starts(
        self,
        items: list[dict[str, object]],
        chunk_len: int,
    ) -> tuple[list[int], int]:
        n = len(items)
        if n == 0:
            return [], 0
        for length in range(min(int(chunk_len), n), 1, -1):
            starts = [
                s
                for s in range(n - length + 1)
                if all(
                    int(items[s + t].get("episode_seq_id", 0)) == int(items[s].get("episode_seq_id", 0))
                    for t in range(1, length)
                )
            ]
            if starts:
                return starts, length
        return list(range(n)), 1

    def _chunk_batch_from(
        self,
        items: list[dict[str, object]],
        starts: list[int],
        chunk_len: int,
    ) -> dict[str, torch.Tensor]:
        def stack_seq(key: str) -> torch.Tensor:
            rows = [
                torch.stack([items[s + t][key] for t in range(chunk_len)], dim=0)
                for s in starts
            ]
            return torch.stack(rows, dim=0).to(device=self.device_obj, dtype=torch.float32)

        hx0_list = [
            items[s]["hx_fp16"].to(device=self.device_obj, dtype=torch.float32)
            if isinstance(items[s].get("hx_fp16"), torch.Tensor)
            else torch.zeros((self.cfc_units,), dtype=torch.float32, device=self.device_obj)
            for s in starts
        ]
        hx0 = torch.nan_to_num(torch.stack(hx0_list, dim=0), nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "z_vis": stack_seq("z_vis"),
            "z_txt": stack_seq("z_txt"),
            "intero": stack_seq("intero"),
            "action": stack_seq("action"),
            "dt_in": torch.tensor(
                [[float(items[s + t]["dt"]) for t in range(chunk_len)] for s in starts],
                dtype=torch.float32,
                device=self.device_obj,
            ),
            "dt_out": torch.tensor(
                [[float(items[s + t].get("dt_out", items[s + t]["dt"])) for t in range(chunk_len)] for s in starts],
                dtype=torch.float32,
                device=self.device_obj,
            ),
            "nz": stack_seq("next_z_vis"),
            "ni": stack_seq("next_intero"),
            "np": stack_seq("next_p_target"),
            "obs_mask": torch.tensor(
                [[float(items[s + t].get("obs_mask", 1.0)) for t in range(chunk_len)] for s in starts],
                dtype=torch.float32,
                device=self.device_obj,
            ),
            "next_obs_mask": torch.tensor(
                [[float(items[s + t].get("next_obs_mask", 1.0)) for t in range(chunk_len)] for s in starts],
                dtype=torch.float32,
                device=self.device_obj,
            ),
            "hx0": hx0,
        }

    def _compute_chunk_loss(
        self,
        chunk: dict[str, torch.Tensor],
        with_sigreg: bool,
        pred_weight: float = 1.0,
        sigreg_scale: float = 1.0,
    ) -> tuple[torch.Tensor, float]:
        bsz, seq_len = chunk["z_vis"].shape[0], chunk["z_vis"].shape[1]
        hx = chunk["hx0"].detach().clone().to(device=self.device_obj, dtype=torch.float32)
        beliefs: list[torch.Tensor] = []
        pred_loss_sum = torch.tensor(0.0, dtype=torch.float32, device=self.device_obj)
        for t in range(seq_len):
            b_t, hx = self._encode_step(
                chunk["z_vis"][:, t],
                chunk["z_txt"][:, t],
                chunk["intero"][:, t],
                chunk["action"][:, t],
                chunk["dt_in"][:, t],
                hx,
                obs_mask=chunk["obs_mask"][:, t],
            )
            z_hats, intero_hats, p_hats = self._predict_ensemble(b_t, chunk["action"][:, t], chunk["dt_out"][:, t])
            nz = F.normalize(chunk["nz"][:, t], dim=-1, eps=1e-8).unsqueeze(0)
            ni = chunk["ni"][:, t].unsqueeze(0)
            np_t = chunk["np"][:, t].unsqueeze(0)
            nm = chunk["next_obs_mask"][:, t].clamp(0.0, 1.0).view(1, bsz)
            denom = nm.sum().clamp(min=1.0)
            vis_loss = ((1.0 - torch.sum(z_hats * nz, dim=-1)) * nm).sum() / (denom * z_hats.shape[0])
            p_err = torch.mean((p_hats - np_t.expand_as(p_hats)) ** 2, dim=(-2, -1))
            patch_loss = (p_err * nm).sum() / (denom * p_hats.shape[0])
            intero_loss = F.mse_loss(intero_hats, ni.expand_as(intero_hats))
            pred_loss_sum = pred_loss_sum + (vis_loss + 0.5 * intero_loss + 0.5 * patch_loss)
            beliefs.append(b_t)

        total = pred_weight * (pred_loss_sum / max(1, seq_len))
        b_flat = torch.cat(beliefs, dim=0)  # (B*L, belief_dim)
        min_std_b = float(torch.min(torch.std(b_flat, dim=0, unbiased=False)).item()) if b_flat.shape[0] > 1 else 0.25
        if with_sigreg and b_flat.shape[0] >= 4:
            std_b = torch.std(b_flat, dim=0, unbiased=False)
            var_loss = torch.mean(F.relu(0.30 - std_b) ** 2) + 2.0 * F.relu(0.12 - torch.min(std_b))
            b_centered = b_flat - torch.mean(b_flat, dim=0, keepdim=True)
            cov = (b_centered.t() @ b_centered) / max(1, b_flat.shape[0] - 1)
            off_diag = cov - torch.diag(torch.diag(cov))
            cov_loss = torch.mean(off_diag * off_diag)
            total = total + self.sigreg_weight * sigreg_scale * (var_loss + 0.2 * cov_loss)
        return total, min_std_b

    def evaluate_buffer_loss(self, sample_indices: list[int] | None = None) -> tuple[float, float]:
        if len(self.ring_buffer) < 4:
            return (0.0, self.last_min_std_b)
        items = list(self.ring_buffer)
        if sample_indices is None:
            sample_indices = list(range(min(len(items), 32)))
        bt = self._batch_from([items[i] for i in sample_indices])
        with torch.no_grad():
            self.eval()
            loss_t, min_std_b = self._compute_loss(
                bt["z_vis"], bt["z_txt"], bt["intero"], bt["action"], bt["dt_in"], bt["dt_out"],
                bt["nz"], bt["ni"], bt["np"], hx=bt["hx"], with_sigreg=True,
                obs_mask=bt["obs_mask"], next_obs_mask=bt["next_obs_mask"],
            )
        return (float(loss_t.item()), min_std_b)

    def _nap_adamw_step(self, bt: dict[str, torch.Tensor], pred_weight: float = 1.0,
                        sigreg_scale: float = 1.0) -> float | None:
        with torch.inference_mode(False), torch.enable_grad():
            self.train()
            self.nap_opt.zero_grad(set_to_none=True)
            loss_t, min_std_b = self._compute_loss(
                self._to_train_tensor(bt["z_vis"]),
                self._to_train_tensor(bt["z_txt"]),
                self._to_train_tensor(bt["intero"]),
                self._to_train_tensor(bt["action"]),
                self._to_train_tensor(bt["dt_in"]),
                self._to_train_tensor(bt["dt_out"]),
                self._to_train_tensor(bt["nz"]),
                self._to_train_tensor(bt["ni"]),
                self._to_train_tensor(bt["np"]),
                hx=self._to_train_tensor(bt["hx"]),
                with_sigreg=True,
                pred_weight=pred_weight,
                sigreg_scale=sigreg_scale,
                obs_mask=self._to_train_tensor(bt["obs_mask"]),
                next_obs_mask=self._to_train_tensor(bt["next_obs_mask"]),
            )
            ok = bool(torch.isfinite(loss_t))
            if ok:
                loss_t.backward()
                cfc_norm = nn.utils.clip_grad_norm_(self.cfc.parameters(), max_norm=self.cfc_grad_clip)
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in self.parameters())
                if grads_ok:
                    self.nap_opt.step()
                    self.last_cfc_grad_norm = float(cfc_norm.item()) if torch.isfinite(cfc_norm) else 0.0
                else:
                    ok = False
            self.nap_opt.zero_grad(set_to_none=True)
            self.eval()
        return min_std_b if ok else None

    def _nap_adamw_chunk_step(
        self,
        chunk: dict[str, torch.Tensor],
        pred_weight: float = 1.0,
        sigreg_scale: float = 1.0,
    ) -> float | None:
        with torch.inference_mode(False), torch.enable_grad():
            self.train()
            self.nap_opt.zero_grad(set_to_none=True)
            clean = {k: self._to_train_tensor(v) for k, v in chunk.items()}
            loss_t, min_std_b = self._compute_chunk_loss(
                clean, with_sigreg=True, pred_weight=pred_weight, sigreg_scale=sigreg_scale
            )
            ok = bool(torch.isfinite(loss_t))
            if ok:
                loss_t.backward()
                cfc_norm = nn.utils.clip_grad_norm_(self.cfc.parameters(), max_norm=self.cfc_grad_clip)
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in self.parameters())
                if grads_ok:
                    self.nap_opt.step()
                    self.last_cfc_grad_norm = float(cfc_norm.item()) if torch.isfinite(cfc_norm) else 0.0
                else:
                    ok = False
            self.nap_opt.zero_grad(set_to_none=True)
            self.eval()
        return min_std_b if ok else None

    @torch.no_grad()
    def _nap_local_step(self, bt: dict[str, torch.Tensor]) -> float:
        """Predictive-coding consolidation of the predictor heads with layer-local updates (no BP).

        Per head:  x0 = [belief, a, dt] (clamped), mu1 = W1 x0 + b1, x1 relaxes, mu2 = W2 f(x1) + b2,
        y = target in pre-activation space (clamped).  E = 1/2 |x1 - mu1|^2 + 1/2 sum_k pi_k |y_k - mu2_k|^2
        Inference:  dx1 = -(x1 - mu1) + f'(x1) * W2^T (pi * (y - mu2))
        Learning:   dW2 = lr * (pi*eps2)^T f(x1) / B,  dW1 = lr * eps1^T x0 / B   (local to each layer)
        """
        self.eval()
        belief, _ = self._encode_step(
            bt["z_vis"], bt["z_txt"], bt["intero"], bt["action"], bt["dt_in"], bt["hx"], obs_mask=bt["obs_mask"]
        )
        x0 = self._head_input(belief, bt["action"], bt["dt_out"])  # (B, in)
        bsz = x0.shape[0]

        i0, i1 = self.vis_dim, self.vis_dim + self.intero_dim
        pi = torch.ones(self.pred_out, dtype=torch.float32, device=self.device_obj)
        pi[i0:i1] = 0.25
        pi[i1:] = 0.5
        ni = torch.clamp(bt["ni"], 0.02, 0.98)
        y_intero = torch.log(ni) - torch.log1p(-ni)
        y_patch = bt["np"].reshape(bsz, -1)
        nz = F.normalize(bt["nz"], dim=-1, eps=1e-8)

        for head in self.ensemble_heads:
            lin1: nn.Linear = head.net[0]
            lin2: nn.Linear = head.net[2]
            mu1 = x0 @ lin1.weight.t() + lin1.bias
            x1 = mu1.clone()
            mu2 = F.silu(x1) @ lin2.weight.t() + lin2.bias
            # Vision target keeps the current magnitude, aligned to the next latent direction
            vis_norm = torch.norm(mu2[:, :i0], dim=-1, keepdim=True).clamp(min=1e-3)
            y = torch.cat([nz * vis_norm, y_intero, y_patch], dim=-1)
            for _ in range(self.nap_local_infer_steps):
                mu2 = F.silu(x1) @ lin2.weight.t() + lin2.bias
                eps2 = pi * (y - mu2)
                eps1 = x1 - mu1
                dx1 = -eps1 + _silu_grad(x1) * (eps2 @ lin2.weight)
                x1 = x1 + self.nap_local_eta_x * dx1
            mu2 = F.silu(x1) @ lin2.weight.t() + lin2.bias
            eps2 = pi * (y - mu2)
            eps1 = x1 - mu1
            f1 = F.silu(x1)
            lr = self.nap_local_lr
            lin2.weight += lr * (eps2.t() @ f1) / bsz
            lin2.bias += lr * eps2.mean(dim=0)
            lin1.weight += lr * (eps1.t() @ x0) / bsz
            lin1.bias += lr * eps1.mean(dim=0)
        return float(torch.min(torch.std(belief, dim=0, unbiased=False)).item()) if bsz > 1 else self.last_min_std_b

    @torch.no_grad()
    def buffer_diversity(self, items: list[dict[str, object]] | None = None, max_items: int = 256) -> dict[str, float]:
        """State diversity of the replay buffer: mean pairwise cosine distance and the participation-ratio
        effective dimensionality of the (z_vis, z_txt, intero) states."""
        items = list(self.ring_buffer)[-max_items:] if items is None else items[-max_items:]
        n = len(items)
        if n < 2:
            return {"n": float(n), "mean_dist": 0.0, "n_eff": 0.0, "factor": 0.0}
        x = torch.stack([
            torch.cat([it["z_vis"].float(), 0.5 * it["z_txt"].float(), it["intero"].float()]) for it in items
        ])
        xn = F.normalize(x, dim=1, eps=1e-8)
        g = xn @ xn.t()
        mean_dist = float(1.0 - (g.sum() - n) / (n * (n - 1)))
        lam = torch.linalg.svdvals(xn - xn.mean(dim=0, keepdim=True)) ** 2
        tot = float(lam.sum())
        n_eff = (tot * tot / float((lam * lam).sum())) if tot > 1e-10 else 0.0
        factor = min(1.0, n_eff / self.nap_neff_target) * min(1.0, mean_dist / self.nap_dist_target)
        return {"n": float(n), "mean_dist": mean_dist, "n_eff": float(n_eff), "factor": float(max(0.0, factor))}

    def _snapshot_params(self) -> dict[str, object]:
        return {
            "model": {k: v.detach().clone() for k, v in self.state_dict().items()},
            "opt": copy.deepcopy(self.nap_opt.state_dict()),
        }

    def _restore_params(self, snap: dict[str, object]) -> None:
        self.load_state_dict(snap["model"])  # type: ignore[arg-type]
        self.nap_opt.load_state_dict(snap["opt"])  # type: ignore[arg-type]

    def consolidate_nap(
        self,
        steps: int = 12,
        batch_size: int = 32,
        mode: str = "adamw",
        chunk_len: int | None = None,
        bpc_layer: object | None = None,
    ) -> dict[str, float | str]:
        """Slow consolidation from the RAM ring buffer: 'adamw' (Chunk BPTT + SIGReg), 'local' (PC), or 'bpc' (BP-free bPC).

        v4.0 Phase 2: unrolls contiguous chunks of length L=nap_chunk_len (default 8) from the
        ring buffer using stored initial hidden states `hx_fp16` (cast to FP32) while preserving
        v3.0 diversity scaling and collapse rollback guards.
        v4.0 Phase 3: supports `mode="bpc"` delegating to BidirectionalPCLayer (zero autograd + holdout rollback).
        """
        mode = mode if mode in ("adamw", "local", "bpc") else "adamw"
        n_buf = len(self.ring_buffer)
        div = self.buffer_diversity()
        req_chunk_len = max(1, int(self.nap_chunk_len if chunk_len is None else chunk_len))
        base: dict[str, float | str] = {
            "mode": mode, "steps": 0.0, "loss_before": 0.0, "loss_after": 0.0,
            "min_std_b": self.last_min_std_b, "buffer_size": float(n_buf),
            "diversity": div["factor"], "n_eff": div["n_eff"],
            "mean_dist": div["mean_dist"], "guard": "none",
            "std_before": self.last_min_std_b, "chunk_len": 1.0,
            "cfc_grad_norm": float(self.last_cfc_grad_norm),
        }
        if n_buf < 4:
            return dict(base, guard="skipped_small_buffer")
        if div["n_eff"] < 1.5 or div["mean_dist"] < 1e-3:
            return dict(base, guard="skipped_low_diversity")

        if mode == "bpc" and bpc_layer is not None:
            items = list(self.ring_buffer)
            bt_all = self._batch_from(items[-min(len(items), max(batch_size * 4, 128)):])
            with torch.no_grad():
                b_all, _ = self._encode_step(
                    bt_all["z_vis"],
                    bt_all["z_txt"],
                    bt_all["intero"],
                    bt_all["action"],
                    bt_all["dt_in"],
                    bt_all["hx"],
                    obs_mask=bt_all["obs_mask"],
                )
                o_all = torch.cat([bt_all["z_vis"], bt_all["intero"]], dim=-1)
                rep = bpc_layer.nap_update(o_all, b_all, steps=max(8, int(steps)))  # type: ignore[attr-defined]
            if not rep.rolled_back:
                self.nap_count += 1
                self.local_nap_count += 1
            return dict(
                base,
                steps=float(max(8, int(steps))),
                loss_before=float(rep.loss_before),
                loss_after=float(rep.loss_after),
                min_std_b=float(rep.std_x1),
                n_eff=float(rep.n_eff),
                guard="rolled_back" if rep.rolled_back else "none",
                bpc_holdout_before=float(rep.holdout_before),
                bpc_holdout_after=float(rep.holdout_after),
                bpc_max_abs_dw=float(rep.max_abs_dw),
            )

        items = list(self.ring_buffer)
        weights = [max(0.1, float(it.get("salience", 1.0))) for it in items]
        eval_idx = list(range(max(0, n_buf - min(n_buf, batch_size)), n_buf))
        loss_before, std_before = self.evaluate_buffer_loss(eval_idx)
        f = div["factor"]
        steps_eff = max(2, int(round(steps * (0.25 + 0.75 * f))))
        lr_scale = 0.25 + 0.75 * f
        sigreg_scale = 1.0 + 2.0 * (1.0 - f)
        snap = self._snapshot_params() if mode == "adamw" else None

        chunk_starts, eff_chunk_len = (
            self._find_contiguous_chunk_starts(items, req_chunk_len)
            if mode == "adamw" and req_chunk_len >= 2
            else ([], 1)
        )
        use_chunks = mode == "adamw" and eff_chunk_len >= 2 and len(chunk_starts) >= 1
        chunk_weights = (
            [
                max(0.1, float(sum(float(items[s + t].get("salience", 1.0)) for t in range(eff_chunk_len)) / eff_chunk_len))
                for s in chunk_starts
            ]
            if use_chunks
            else []
        )
        chunk_bsz = max(2, min(self.nap_chunk_batch, max(4, batch_size // 2), len(chunk_starts))) if use_chunks else 0

        for g in self.nap_opt.param_groups:
            g["lr"] = self.nap_lr * lr_scale * float(g.get("lr_mult", 1.0))
        local_lr0 = self.nap_local_lr
        self.nap_local_lr = local_lr0 * lr_scale
        try:
            for _ in range(steps_eff):
                if mode == "local":
                    chosen = random.choices(items, weights=weights, k=min(batch_size, n_buf))
                    bt = self._batch_from(chosen)
                    self._nap_local_step(bt)
                elif use_chunks:
                    chosen_starts = random.choices(chunk_starts, weights=chunk_weights, k=chunk_bsz)
                    chunk = self._chunk_batch_from(items, chosen_starts, eff_chunk_len)
                    self._nap_adamw_chunk_step(chunk, sigreg_scale=sigreg_scale)
                else:
                    chosen = random.choices(items, weights=weights, k=min(batch_size, n_buf))
                    bt = self._batch_from(chosen)
                    self._nap_adamw_step(bt, sigreg_scale=sigreg_scale)
            loss_after, eval_std = self.evaluate_buffer_loss(eval_idx)
            guard = "scaled" if f < 1.0 else "none"
            if mode == "adamw" and eval_std < self.nap_std_floor:
                bt_eval = self._batch_from([items[i] for i in eval_idx])
                for _ in range(self.nap_repair_steps):
                    self._nap_adamw_step(bt_eval, pred_weight=0.2, sigreg_scale=4.0)
                    loss_r, eval_std = self.evaluate_buffer_loss(eval_idx)
                    if eval_std >= self.nap_std_floor:
                        break
                loss_r, eval_std = self.evaluate_buffer_loss(eval_idx)
                if eval_std >= self.nap_std_floor and loss_r <= max(loss_after * 1.15, loss_before):
                    loss_after, guard = loss_r, "repaired"
                elif snap is not None:
                    self._restore_params(snap)
                    loss_after, eval_std = self.evaluate_buffer_loss(eval_idx)
                    guard = "rolled_back"
        finally:
            for g in self.nap_opt.param_groups:
                g["lr"] = self.nap_lr * float(g.get("lr_mult", 1.0))
            self.nap_local_lr = local_lr0

        self.last_min_std_b = eval_std
        if guard != "rolled_back":
            self.nap_count += 1
            if mode == "local":
                self.local_nap_count += 1
        return dict(
            base,
            steps=float(steps_eff),
            loss_before=loss_before,
            loss_after=loss_after,
            min_std_b=eval_std,
            std_before=std_before,
            guard=guard,
            lr_scale=lr_scale,
            chunk_len=float(eff_chunk_len if use_chunks else 1),
            cfc_grad_norm=float(self.last_cfc_grad_norm),
        )

    # ------------------------------------------------------------------ Phase 3: Existential homeostasis & self-repair
    def set_viability_noise(self, std: float) -> None:
        """Set thermal noise std injected into L1 epistemic variance when viability < 0.35."""
        self._viability_noise_std = max(0.0, float(std))

    @torch.no_grad()
    def inject_synapse_lesion(self, frac: float = 0.30, seed: int = 42) -> dict[str, float]:
        """Randomly zero `frac` of trainable weights in ensemble predictor heads (existential self-repair test)."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        total_w = 0
        zeroed_w = 0
        self._pre_lesion_row_norms: dict[str, torch.Tensor] = {}
        for idx, head in enumerate(self.ensemble_heads):
            for name, param in head.named_parameters():
                if param.ndim == 2 and param.requires_grad:
                    key = f"h{idx}.{name}"
                    self._pre_lesion_row_norms[key] = param.detach().norm(dim=1, keepdim=True).clone()
                    mask = (torch.rand(param.shape, generator=gen, dtype=torch.float32) >= frac).to(param.device)
                    param.data.mul_(mask.to(torch.float32))
                    total_w += int(param.numel())
                    zeroed_w += int((~mask).sum().item())
        return {
            "lesion_frac": float(zeroed_w / max(1, total_w)),
            "total_weights": float(total_w),
            "zeroed_weights": float(zeroed_w),
        }

    def homeostatic_synaptic_repair(
        self,
        steps: int = 16,
        batch_size: int = 32,
        bpc_layer: object | None = None,
    ) -> dict[str, float | str]:
        """Homeostatic synaptic scaling (row-norm restoration) + SIGReg/nap rewiring after damage."""
        with torch.no_grad():
            ref_norms = getattr(self, "_pre_lesion_row_norms", None) or {}
            for idx, head in enumerate(self.ensemble_heads):
                for name, param in head.named_parameters():
                    if param.ndim == 2 and param.requires_grad:
                        key = f"h{idx}.{name}"
                        target = ref_norms.get(key)
                        cur = param.detach().norm(dim=1, keepdim=True).clamp_min(1e-6)
                        if target is not None and target.shape == cur.shape:
                            scale = torch.clamp(target.to(param.device) / cur, 0.8, 1.45)
                            param.data.mul_(scale)
        rep = self.consolidate_nap(steps=steps, batch_size=batch_size, mode="adamw")
        if bpc_layer is not None and len(self.ring_buffer) >= 8:
            items = list(self.ring_buffer)
            bt = self._batch_from(items[-min(len(items), 64):])
            with torch.no_grad():
                b_all, _ = self._encode_step(
                    bt["z_vis"], bt["z_txt"], bt["intero"], bt["action"], bt["dt_in"], bt["hx"], obs_mask=bt["obs_mask"]
                )
                o_all = torch.cat([bt["z_vis"], bt["intero"]], dim=-1)
                bpc_layer.homeostatic_repair(o_all, b_all, steps=10)  # type: ignore[attr-defined]
        return rep

    # ------------------------------------------------------------------ persistence
    def export_state(self) -> dict[str, object]:
        return {
            "schema_version": WORLD_MODEL_SCHEMA_VERSION,
            "obs_mask_aware": True,
            "model_state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "hx": self.hx.detach().cpu() if self.hx is not None else None,
            "last_belief": self.last_belief.detach().cpu(),
            "member_logw": self.member_logw.detach().cpu(),
            "vfe_ema_mean": self.vfe_ema_mean,
            "vfe_ema_var": self.vfe_ema_var,
            "step_count": self.step_count,
            "nap_count": self.nap_count,
            "local_nap_count": self.local_nap_count,
            "last_min_std_b": self.last_min_std_b,
            "episode_seq_id": self.episode_seq_id,
            "last_cfc_grad_norm": self.last_cfc_grad_norm,
            "max_dt": self.max_dt,
            "nap_chunk_len": self.nap_chunk_len,
            "vis_dim": self.vis_dim,
            "text_dim": self.text_dim,
            "belief_dim": self.belief_dim,
            "cfc_units": self.cfc_units,
        }

    def import_state(self, state: dict[str, object]) -> bool:
        if (
            int(state.get("schema_version", 0)) != WORLD_MODEL_SCHEMA_VERSION
            or not bool(state.get("obs_mask_aware", False))
            or int(state.get("vis_dim", -1)) != self.vis_dim
            or int(state.get("text_dim", -1)) != self.text_dim
            or int(state.get("belief_dim", -1)) != self.belief_dim
            or int(state.get("cfc_units", -1)) != self.cfc_units
        ):
            return False
        ms = state.get("model_state")
        if not isinstance(ms, dict):
            return False
        self.load_state_dict(ms, strict=True)
        hx = state.get("hx")
        if isinstance(hx, torch.Tensor) and hx.shape == (1, self.cfc_units):
            self.hx = hx.to(device=self.device_obj, dtype=torch.float32)
        lb = state.get("last_belief")
        if isinstance(lb, torch.Tensor) and lb.shape == (self.belief_dim,):
            self.last_belief = lb.to(device=self.device_obj, dtype=torch.float32)
        mlw = state.get("member_logw")
        if isinstance(mlw, torch.Tensor) and mlw.shape == self.member_logw.shape:
            self.member_logw = mlw.to(device=self.device_obj, dtype=torch.float32)
        self.vfe_ema_mean = float(state.get("vfe_ema_mean", self.vfe_ema_mean))
        self.vfe_ema_var = float(state.get("vfe_ema_var", self.vfe_ema_var))
        self.step_count = int(state.get("step_count", self.step_count))
        self.nap_count = int(state.get("nap_count", self.nap_count))
        self.local_nap_count = int(state.get("local_nap_count", self.local_nap_count))
        self.last_min_std_b = float(state.get("last_min_std_b", self.last_min_std_b))
        self.episode_seq_id = int(state.get("episode_seq_id", self.episode_seq_id))
        self.last_cfc_grad_norm = float(state.get("last_cfc_grad_norm", self.last_cfc_grad_norm))
        return True
