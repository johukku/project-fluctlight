"""Bidirectional Predictive Coding (bPC) layer — strict IEEE FP32, zero-autograd inference & local nap.

Single energy function bridging sensory integration o_t = [z_vis, intero] (772-D) and latent belief b_t (64-D)
via a hidden cortical layer x1 (256-D):

    E_bPC(o, x1, b) = 0.5 * pi_o * ||o - (W_td phi(x1) + b_td)||_2^2
                    + 0.5 * pi_b * ||b - (W_bu phi(x1) + b_bu)||_2^2
                    + 0.5 * lambda_lat * ||Cov(x1) - I||_F^2

Three integrated roles (all inside @torch.no_grad(), zero backpropagation):
  1. OOD detection: clamp (o_t, b_t), relax x1 for T steps, return residual energy E_bPC*.
  2. Missing-frame top-down sensory imputation: clamp b_t only, relax x1, output o_hat = W_td phi(x1*) + b_td.
  3. BP-free local nap consolidation: local error-driven weight updates with horizontal decorrelation,
     homeostatic row-norm scaling, and automatic rollback if holdout MSE worsens.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass
class BPCNapReport:
    loss_before: float
    loss_after: float
    holdout_before: float
    holdout_after: float
    n_eff: float
    std_x1: float
    max_abs_dw: float
    rolled_back: bool
    no_grads: bool = True


def _effective_rank(x: torch.Tensor) -> float:
    """Participation ratio (effective rank) of batch activations x: (N, D)."""
    if x.ndim != 2 or x.shape[0] < 3:
        return float(x.shape[-1]) if x.ndim == 2 else 1.0
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    s1 = float(eigvals.sum().item())
    s2 = float((eigvals * eigvals).sum().item())
    if s1 <= 1e-12 or s2 <= 1e-24:
        return 1.0
    return (s1 * s1) / s2


class BidirectionalPCLayer:
    """Strict IEEE FP32 Bidirectional Predictive Coding layer (no autograd, pure local inference & learning)."""

    def __init__(
        self,
        obs_dim: int = 772,
        belief_dim: int = 64,
        hidden_dim: int = 256,
        relax_steps: int = 24,
        relax_lr: float = 0.14,
        weight_lr: float = 0.035,
        pi_obs: float = 1.0,
        pi_belief: float = 1.5,
        lambda_lat: float = 0.08,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.belief_dim = int(belief_dim)
        self.hidden_dim = int(hidden_dim)
        self.relax_steps = int(relax_steps)
        self.relax_lr = float(relax_lr)
        self.weight_lr = float(weight_lr)
        self.pi_obs = float(pi_obs)
        self.pi_belief = float(pi_belief)
        self.lambda_lat = float(lambda_lat)
        self.device = torch.device(device)

        gen = torch.Generator(device="cpu").manual_seed(seed + 701)
        scale_td = 1.0 / math.sqrt(self.hidden_dim)
        scale_bu = 1.0 / math.sqrt(self.hidden_dim)
        self.W_td = (torch.randn((self.obs_dim, self.hidden_dim), generator=gen, dtype=torch.float32) * scale_td).to(self.device)
        self.b_td = torch.zeros(self.obs_dim, dtype=torch.float32, device=self.device)
        self.W_bu = (torch.randn((self.belief_dim, self.hidden_dim), generator=gen, dtype=torch.float32) * scale_bu).to(self.device)
        self.b_bu = torch.zeros(self.belief_dim, dtype=torch.float32, device=self.device)

        # Target row norms for homeostatic synaptic scaling (Phase 3 self-repair)
        self.target_norm_td = float(self.W_td.norm(dim=1).mean().item())
        self.target_norm_bu = float(self.W_bu.norm(dim=1).mean().item())
        self.nap_count: int = 0
        self.rollback_count: int = 0
        self.last_ood_energy: float = 0.0
        self.energy_ema: float = 0.5
        self.energy_var: float = 0.1

    @torch.no_grad()
    def _init_x1(self, o: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor:
        """Warm-start hidden state x1 from clamped endpoints."""
        parts = []
        if o is not None:
            parts.append((o - self.b_td) @ self.W_td * (self.pi_obs / max(1.0, float(self.obs_dim) * 0.08)))
        if b is not None:
            parts.append((b - self.b_bu) @ self.W_bu * (self.pi_belief / max(1.0, float(self.belief_dim) * 0.08)))
        if not parts:
            return torch.zeros((1, self.hidden_dim), dtype=torch.float32, device=self.device)
        x0 = sum(parts)
        return torch.clamp(torch.tanh(x0), -2.5, 2.5)

    @torch.no_grad()
    def relax(
        self,
        o: torch.Tensor,
        b: torch.Tensor,
        steps: int | None = None,
        use_lateral: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        """Clamp both (o, b) and relax x1 via analytic energy descent (strictly no_grad)."""
        o_f = o.detach().to(device=self.device, dtype=torch.float32)
        b_f = b.detach().to(device=self.device, dtype=torch.float32)
        single = o_f.ndim == 1
        if single:
            o_f = o_f.unsqueeze(0)
            b_f = b_f.unsqueeze(0)

        x1 = self._init_x1(o_f, b_f)
        n_steps = int(steps if steps is not None else self.relax_steps)
        n_batch = x1.shape[0]
        # Normalise observation/belief gradient scales so neither dominates due to dim ratio (772 vs 64)
        w_o = self.pi_obs / float(self.obs_dim)
        w_b = self.pi_belief / float(self.belief_dim)

        for _ in range(n_steps):
            phi = torch.tanh(x1)
            dphi = 1.0 - phi * phi
            o_hat = phi @ self.W_td.T + self.b_td
            b_hat = phi @ self.W_bu.T + self.b_bu
            e_o = o_f - o_hat
            e_b = b_f - b_hat

            grad_phi = -(w_o * (e_o @ self.W_td) + w_b * (e_b @ self.W_bu))
            grad_x = grad_phi * dphi + 0.005 * x1

            if use_lateral and self.lambda_lat > 0.0 and n_batch >= 4:
                xc = x1 - x1.mean(dim=0, keepdim=True)
                cov = (xc.T @ xc) / float(n_batch)
                eye = torch.eye(self.hidden_dim, dtype=torch.float32, device=self.device)
                # Push covariance toward isotropic I_D (decorrelation + variance floor)
                g_lat = (xc @ (cov - 0.35 * eye)) / float(self.hidden_dim)
                grad_x = grad_x + self.lambda_lat * g_lat

            x1 = torch.clamp(x1 - self.relax_lr * grad_x, -4.0, 4.0)

        phi = torch.tanh(x1)
        e_o = o_f - (phi @ self.W_td.T + self.b_td)
        e_b = b_f - (phi @ self.W_bu.T + self.b_bu)
        mse_o_per = torch.mean(e_o * e_o, dim=-1)
        mse_b_per = torch.mean(e_b * e_b, dim=-1)
        energy_per = 0.5 * self.pi_obs * mse_o_per + 0.5 * self.pi_belief * mse_b_per
        if single:
            return x1.squeeze(0), energy_per.squeeze(0), float(mse_o_per.mean().item()), float(mse_b_per.mean().item())
        return x1, energy_per, float(mse_o_per.mean().item()), float(mse_b_per.mean().item())

    @torch.no_grad()
    def score_ood(self, o: torch.Tensor, b: torch.Tensor, steps: int | None = None) -> tuple[float, torch.Tensor]:
        """Compute residual bPC energy E_bPC* as an OOD score (higher = more out-of-distribution)."""
        x1, energy, _, _ = self.relax(o, b, steps=steps, use_lateral=False)
        e_val = float(energy.mean().item())
        self.last_ood_energy = e_val
        diff = e_val - self.energy_ema
        self.energy_ema += 0.05 * diff
        self.energy_var = max(1e-6, 0.95 * self.energy_var + 0.05 * diff * diff)
        return e_val, x1

    @torch.no_grad()
    def impute_sensory(self, b: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """Top-down sensory imputation when capture_ok=False: clamp b_t only, relax x1, reconstruct o_hat."""
        b_f = b.detach().to(device=self.device, dtype=torch.float32)
        single = b_f.ndim == 1
        if single:
            b_f = b_f.unsqueeze(0)
        x1 = self._init_x1(None, b_f)
        n_steps = int(steps if steps is not None else self.relax_steps)
        w_b = self.pi_belief / float(self.belief_dim)
        lr = self.relax_lr * 1.5
        for _ in range(n_steps):
            phi = torch.tanh(x1)
            dphi = 1.0 - phi * phi
            b_hat = phi @ self.W_bu.T + self.b_bu
            e_b = b_f - b_hat
            grad_x = -(w_b * (e_b @ self.W_bu)) * dphi + 0.004 * x1
            x1 = torch.clamp(x1 - lr * grad_x, -4.0, 4.0)
        o_hat = torch.tanh(x1) @ self.W_td.T + self.b_td
        return o_hat.squeeze(0) if single else o_hat

    @torch.no_grad()
    def _eval_holdout(self, o_ho: torch.Tensor, b_ho: torch.Tensor) -> float:
        _, energy, _, _ = self.relax(o_ho, b_ho, steps=max(8, self.relax_steps // 2), use_lateral=False)
        return float(energy.mean().item())

    @torch.no_grad()
    def nap_update(
        self,
        o_train: torch.Tensor,
        b_train: torch.Tensor,
        holdout_o: torch.Tensor | None = None,
        holdout_b: torch.Tensor | None = None,
        steps: int = 20,
        allow_rollback: bool = True,
    ) -> BPCNapReport:
        """BP-free local predictive coding consolidation with holdout MSE rollback guard."""
        o_t = o_train.detach().to(device=self.device, dtype=torch.float32)
        b_t = b_train.detach().to(device=self.device, dtype=torch.float32)
        n_total = o_t.shape[0]
        if n_total < 4:
            return BPCNapReport(0.0, 0.0, 0.0, 0.0, float(self.hidden_dim), 0.1, 0.0, False, True)

        if holdout_o is None or holdout_b is None:
            ho_n = min(64, max(4, n_total // 4))
            if n_total > ho_n + 4:
                o_ho, b_ho = o_t[-ho_n:], b_t[-ho_n:]
                o_tr, b_tr = o_t[:-ho_n], b_t[:-ho_n]
            else:
                o_ho, b_ho = o_t, b_t
                o_tr, b_tr = o_t, b_t
        else:
            o_ho = holdout_o.detach().to(device=self.device, dtype=torch.float32)
            b_ho = holdout_b.detach().to(device=self.device, dtype=torch.float32)
            o_tr, b_tr = o_t, b_t

        snap = (
            self.W_td.clone(),
            self.b_td.clone(),
            self.W_bu.clone(),
            self.b_bu.clone(),
        )

        _, e0, _, _ = self.relax(o_tr, b_tr, steps=self.relax_steps, use_lateral=True)
        loss_before = float(e0.mean().item())
        ho_before = self._eval_holdout(o_ho, b_ho)

        n_tr = o_tr.shape[0]
        max_dw = 0.0
        last_x1 = None
        for _ in range(int(steps)):
            x1, _, _, _ = self.relax(o_tr, b_tr, steps=max(10, self.relax_steps // 2), use_lateral=True)
            last_x1 = x1
            phi = torch.tanh(x1)
            e_o = o_tr - (phi @ self.W_td.T + self.b_td)
            e_b = b_tr - (phi @ self.W_bu.T + self.b_bu)

            # Pure local predictive coding Hebbian-error rule (zero autograd)
            dw_td = self.weight_lr * ((e_o.T @ phi) / float(n_tr) - 1e-4 * self.W_td)
            db_td = self.weight_lr * e_o.mean(dim=0)
            dw_bu = self.weight_lr * ((e_b.T @ phi) / float(n_tr) - 1e-4 * self.W_bu)
            db_bu = self.weight_lr * e_b.mean(dim=0)

            self.W_td.add_(dw_td)
            self.b_td.add_(db_td)
            self.W_bu.add_(dw_bu)
            self.b_bu.add_(db_bu)

            # Mild row-norm homeostasis cap to prevent runaway weights
            td_norms = self.W_td.norm(dim=1, keepdim=True).clamp_min(1e-6)
            bu_norms = self.W_bu.norm(dim=1, keepdim=True).clamp_min(1e-6)
            max_td = max(2.5, self.target_norm_td * 3.5)
            max_bu = max(2.5, self.target_norm_bu * 3.5)
            self.W_td.mul_(torch.clamp(max_td / td_norms, max=1.0))
            self.W_bu.mul_(torch.clamp(max_bu / bu_norms, max=1.0))

            step_max = max(
                float(dw_td.abs().max().item()),
                float(dw_bu.abs().max().item()),
            )
            if step_max > max_dw:
                max_dw = step_max

        x1_after, e1, _, _ = self.relax(o_tr, b_tr, steps=self.relax_steps, use_lateral=True)
        loss_after = float(e1.mean().item())
        ho_after = self._eval_holdout(o_ho, b_ho)

        n_eff = _effective_rank(x1_after)
        std_x1 = float(x1_after.std(dim=0, unbiased=False).mean().item())
        rolled_back = False

        # Automatic rollback if holdout MSE degrades or representation collapses
        if allow_rollback and (
            not math.isfinite(ho_after)
            or ho_after > ho_before * 1.02 + 1e-6
            or n_eff < 3.0
            or std_x1 < 0.05
        ):
            self.W_td.copy_(snap[0])
            self.b_td.copy_(snap[1])
            self.W_bu.copy_(snap[2])
            self.b_bu.copy_(snap[3])
            self.rollback_count += 1
            rolled_back = True
            loss_after = loss_before
            ho_after = ho_before
            x1_rb, _, _, _ = self.relax(o_tr, b_tr, steps=self.relax_steps, use_lateral=True)
            n_eff = _effective_rank(x1_rb)
            std_x1 = float(x1_rb.std(dim=0, unbiased=False).mean().item())
        else:
            self.nap_count += 1

        return BPCNapReport(
            loss_before=loss_before,
            loss_after=loss_after,
            holdout_before=ho_before,
            holdout_after=ho_after,
            n_eff=n_eff,
            std_x1=std_x1,
            max_abs_dw=max_dw,
            rolled_back=rolled_back,
            no_grads=True,
        )

    @torch.no_grad()
    def inject_synapse_lesion(self, frac: float = 0.30, seed: int = 42) -> dict[str, float]:
        """Zero a random `frac` of synapses in W_td and W_bu (Phase 3 existential self-repair test)."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        m_td = (torch.rand(self.W_td.shape, generator=gen, dtype=torch.float32) >= frac).to(self.device)
        m_bu = (torch.rand(self.W_bu.shape, generator=gen, dtype=torch.float32) >= frac).to(self.device)
        self.W_td.mul_(m_td.to(torch.float32))
        self.W_bu.mul_(m_bu.to(torch.float32))
        return {
            "td_zero_frac": float((~m_td).float().mean().item()),
            "bu_zero_frac": float((~m_bu).float().mean().item()),
        }

    @torch.no_grad()
    def homeostatic_repair(
        self,
        o_batch: torch.Tensor,
        b_batch: torch.Tensor,
        steps: int = 18,
    ) -> BPCNapReport:
        """Homeostatic synaptic scaling (row-norm restoration) + BP-free local bPC rewiring."""
        # 1. Homeostatic synaptic scaling toward stored target row norms
        td_norms = self.W_td.norm(dim=1, keepdim=True).clamp_min(1e-6)
        bu_norms = self.W_bu.norm(dim=1, keepdim=True).clamp_min(1e-6)
        self.W_td.mul_(torch.clamp(self.target_norm_td / td_norms, 0.7, 1.5))
        self.W_bu.mul_(torch.clamp(self.target_norm_bu / bu_norms, 0.7, 1.5))
        # 2. Local bPC rewiring
        return self.nap_update(o_batch, b_batch, steps=steps, allow_rollback=True)

    def state_dict(self) -> dict[str, object]:
        return {
            "obs_dim": self.obs_dim,
            "belief_dim": self.belief_dim,
            "hidden_dim": self.hidden_dim,
            "W_td": self.W_td.detach().cpu(),
            "b_td": self.b_td.detach().cpu(),
            "W_bu": self.W_bu.detach().cpu(),
            "b_bu": self.b_bu.detach().cpu(),
            "target_norm_td": self.target_norm_td,
            "target_norm_bu": self.target_norm_bu,
            "nap_count": self.nap_count,
            "rollback_count": self.rollback_count,
            "energy_ema": self.energy_ema,
            "energy_var": self.energy_var,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not state:
            return
        if (
            int(state.get("obs_dim", self.obs_dim)) != self.obs_dim
            or int(state.get("belief_dim", self.belief_dim)) != self.belief_dim
            or int(state.get("hidden_dim", self.hidden_dim)) != self.hidden_dim
        ):
            return
        self.W_td.copy_(state["W_td"].to(device=self.device, dtype=torch.float32))
        self.b_td.copy_(state["b_td"].to(device=self.device, dtype=torch.float32))
        self.W_bu.copy_(state["W_bu"].to(device=self.device, dtype=torch.float32))
        self.b_bu.copy_(state["b_bu"].to(device=self.device, dtype=torch.float32))
        self.target_norm_td = float(state.get("target_norm_td", self.target_norm_td))
        self.target_norm_bu = float(state.get("target_norm_bu", self.target_norm_bu))
        self.nap_count = int(state.get("nap_count", 0))
        self.rollback_count = int(state.get("rollback_count", 0))
        self.energy_ema = float(state.get("energy_ema", self.energy_ema))
        self.energy_var = float(state.get("energy_var", self.energy_var))
