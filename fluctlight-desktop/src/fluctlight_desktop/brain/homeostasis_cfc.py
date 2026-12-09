"""Predictive interoception (v2.2): felt state = precision-weighted mix of L1 forecast and error evidence.

v2.0 moved each channel toward a hand-written target (0.28 + ..., 0.42 + ..., ...).  v2.2 replaces those
targets with interoceptive inference:

    evidence e_t   : bottom-up sensations computed only from prediction-error signals
                     (exteroceptive surprise, interoceptive surprise, available epistemic value,
                      metabolic load of prediction errors and actions)
    prior    m_t   : the L1 world model's own forecast of interoception for this tick (ensemble mean)
    weight   w_t   : pi_prior / (pi_prior + pi_sense), pi_prior = 1 / (ensemble variance + s0)  (capped)
    target         : w_t * m_t + (1 - w_t) * e_t
    state          : continuous-time relaxation x <- x + (1 - exp(-dt / tau)) * (target - x)

Valence follows Joffily & Coricelli's proposal that valence tracks the negative rate of change of free
energy: free energy falling faster than its slow average -> positive valence.  Social dopamine (DA) is
added as a second, smaller term.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


CHANNELS = ("arousal", "curiosity", "fatigue", "stability")


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass
class HomeostasisState:
    arousal: float
    curiosity: float
    fatigue: float
    stability: float
    valence: float
    mood_label: str
    dt: float
    prior_weight: float
    evidence: dict[str, float]
    viability: float = 1.0
    gwt_threshold_penalty: float = 0.0
    l1_thermal_noise_std: float = 0.0


class InteroceptiveState:
    """Interoceptive channels inferred from L1 prediction errors and the L1 interoceptive forecast."""

    def __init__(
        self,
        tau_arousal: float = 45.0,
        tau_curiosity: float = 180.0,
        tau_fatigue: float = 300.0,
        tau_stability: float = 90.0,
        sleep_fatigue_tau: float = 3600.0,
        sleep_arousal_tau: float = 1800.0,
        max_sleep_hours: float = 24.0,
        tau_valence: float = 60.0,
        max_prior_weight: float = 0.6,
        setpoints: tuple[float, float, float, float] = (0.40, 0.50, 0.10, 0.80),
    ) -> None:
        self.tau = {
            "arousal": tau_arousal,
            "curiosity": tau_curiosity,
            "fatigue": 15.0,  # fatigue evidence is already an integrator (tau_fatigue below)
            "stability": tau_stability,
        }
        self.tau_fatigue = tau_fatigue
        self.sleep_fatigue_tau = sleep_fatigue_tau
        self.sleep_arousal_tau = sleep_arousal_tau
        self.max_sleep_hours = max_sleep_hours
        self.tau_valence = tau_valence
        self.max_prior_weight = max_prior_weight
        self.setpoints = torch.tensor(setpoints, dtype=torch.float32)

        self.arousal: float = 0.32
        self.curiosity: float = 0.42
        self.fatigue: float = 0.08
        self.stability: float = 0.78
        self.valence: float = 0.0

        # Running statistics used to turn raw error signals into evidence
        self.load: float = 0.08          # metabolic load integrator (fatigue evidence = 1 - exp(-load))
        self.ep_ema: float = 1e-3        # epistemic value baseline
        self.ep_var: float = 1e-6
        self.surprise_ema: float = 0.0   # tau_stability EMA of exteroceptive z-score
        self.err_ref: float = 0.3        # slow reference of exteroceptive error (load normaliser)
        self.fe_fast: float = 0.3        # free-energy proxy EMAs for valence
        self.fe_slow: float = 0.3
        self.da_ema: float = 0.0
        self.last_prior_weight: float = 0.0
        self.last_evidence: dict[str, float] = {k: 0.0 for k in CHANNELS}

    # ------------------------------------------------------------------ views
    def mood_label(self) -> str:
        if self.fatigue > 0.68:
            return "Tired"
        if self.arousal > 0.70 and self.stability < 0.45:
            return "Surprised"
        if self.valence < -0.35:
            return "Uneasy"
        if self.curiosity > 0.62:
            return "Curious"
        if self.valence > 0.35:
            return "Happy"
        if self.stability > 0.72 and self.fatigue < 0.45:
            return "Focused"
        return "Calm"

    def as_tensor(self) -> torch.Tensor:
        return torch.tensor([self.arousal, self.curiosity, self.fatigue, self.stability], dtype=torch.float32)

    def viability(self) -> float:
        """Existential viability V_t = stability * (1 - 0.6 * fatigue) in [0, 1]."""
        return max(0.0, min(1.0, float(self.stability) * (1.0 - 0.6 * float(self.fatigue))))

    def gwt_threshold_penalty(self) -> float:
        """GWT ignition threshold elevation when viability drops below 0.35."""
        v = self.viability()
        if v < 0.35:
            return 0.10 * (0.35 - v) / 0.35
        return 0.0

    def l1_thermal_noise_std(self) -> float:
        """Thermal noise std injected into L1 prediction variance when viability < 0.35."""
        v = self.viability()
        if v < 0.35:
            return 0.06 * (0.35 - v) / 0.35
        return 0.0

    def homeostatic_value(self, intero: torch.Tensor) -> torch.Tensor:
        """Pragmatic value of (U, 4) predicted interoception: -squared distance to the set-points C_intero."""
        sp = self.setpoints.to(device=intero.device, dtype=torch.float32).view(1, -1)
        return -torch.sum((intero - sp) ** 2, dim=-1)

    # ------------------------------------------------------------------ dynamics
    def step(
        self,
        vfe_z: float,
        extero_err: float,
        intero_pred_err: float,
        epistemic_avail: float,
        novelty: float,
        idle_sec: float,
        saccaded: bool,
        spoke: bool,
        rested: bool,
        user_engaged: bool,
        dt: float,
        prior_mean: torch.Tensor | None = None,
        prior_var: torch.Tensor | None = None,
        da: float = 0.0,
    ) -> HomeostasisState:
        eff_dt = max(0.05, min(10.0, float(dt)))

        # 1. Bottom-up interoceptive evidence (from prediction-error signals only)
        arousal_e = _sigmoid(0.9 * vfe_z + 8.0 * intero_pred_err + (1.0 if user_engaged else 0.0) - 0.7)

        a_ep = 1.0 - math.exp(-eff_dt / 120.0)
        diff_ep = epistemic_avail - self.ep_ema
        self.ep_ema += a_ep * diff_ep
        self.ep_var = max(1e-10, (1.0 - a_ep) * self.ep_var + a_ep * diff_ep * diff_ep)
        ep_z = max(-4.0, min(4.0, diff_ep / math.sqrt(self.ep_var)))
        curiosity_e = _sigmoid(ep_z + 2.0 * (novelty - 0.4))

        a_ref = 1.0 - math.exp(-eff_dt / 600.0)
        self.err_ref += a_ref * (extero_err - self.err_ref)
        action_cost = (0.6 if spoke else 0.0) + (0.15 if saccaded else 0.0)
        load_in = extero_err / max(1e-3, self.err_ref) * 0.5 + action_cost / eff_dt
        recovery = (0.8 if idle_sec > 10.0 else 0.0) + (12.0 / eff_dt if rested else 0.0)
        self.load = max(0.0, self.load + eff_dt * (load_in - 0.4 - recovery) / self.tau_fatigue)
        fatigue_e = 1.0 - math.exp(-self.load)

        a_s = 1.0 - math.exp(-eff_dt / max(1.0, self.tau["stability"]))
        self.surprise_ema += a_s * (vfe_z - self.surprise_ema)
        stability_e = _sigmoid(1.4 - 2.0 * max(0.0, self.surprise_ema) - 6.0 * intero_pred_err)

        evidence = torch.tensor([arousal_e, curiosity_e, fatigue_e, stability_e], dtype=torch.float32)

        # 2. Precision-weighted fusion with the L1 interoceptive forecast (top-down prior)
        weight = 0.0
        target = evidence
        if prior_mean is not None and prior_var is not None:
            pm = prior_mean.detach().cpu().to(torch.float32).view(4)
            pv = prior_var.detach().cpu().to(torch.float32).view(4)
            pi_prior = 1.0 / (pv + 0.01)
            pi_sense = 1.0 / 0.02
            w = torch.clamp(pi_prior / (pi_prior + pi_sense), 0.0, self.max_prior_weight)
            target = w * pm + (1.0 - w) * evidence
            weight = float(torch.mean(w).item())

        # 3. Continuous-time relaxation toward the inferred state
        for i, ch in enumerate(CHANNELS):
            alpha = 1.0 - math.exp(-eff_dt / max(1.0, self.tau[ch]))
            cur = getattr(self, ch)
            setattr(self, ch, self._clamp01(cur + alpha * (float(target[i].item()) - cur)))

        # 4. Valence = -dF/dt (fast vs slow free-energy EMA) + social DA
        fe = extero_err + 0.5 * intero_pred_err
        self.fe_fast += (1.0 - math.exp(-eff_dt / 10.0)) * (fe - self.fe_fast)
        self.fe_slow += (1.0 - math.exp(-eff_dt / max(1.0, self.tau_valence))) * (fe - self.fe_slow)
        self.da_ema += (1.0 - math.exp(-eff_dt / 90.0)) * (float(da) - self.da_ema)
        if abs(da) > 1e-6:
            self.da_ema = 0.5 * self.da_ema + 0.5 * float(da)
        fe_term = (self.fe_slow - self.fe_fast) / max(1e-3, self.fe_slow)
        v_target = math.tanh(2.5 * fe_term + 1.2 * self.da_ema)
        a_v = 1.0 - math.exp(-eff_dt / 20.0)
        self.valence = max(-1.0, min(1.0, self.valence + a_v * (v_target - self.valence)))

        self.last_prior_weight = weight
        self.last_evidence = {ch: float(evidence[i].item()) for i, ch in enumerate(CHANNELS)}
        return HomeostasisState(
            arousal=self.arousal,
            curiosity=self.curiosity,
            fatigue=self.fatigue,
            stability=self.stability,
            valence=self.valence,
            mood_label=self.mood_label(),
            dt=eff_dt,
            prior_weight=weight,
            evidence=dict(self.last_evidence),
            viability=self.viability(),
            gwt_threshold_penalty=self.gwt_threshold_penalty(),
            l1_thermal_noise_std=self.l1_thermal_noise_std(),
        )

    def apply_sleep_dt(self, dt_sleep_sec: float) -> dict[str, float]:
        """Offline sleep: the metabolic load integrator and arousal relax over the elapsed time."""
        capped_sec = max(0.0, min(float(dt_sleep_sec), self.max_sleep_hours * 3600.0))
        sleep_hours = capped_sec / 3600.0
        fatigue_before = self.fatigue
        if capped_sec > 1.0:
            f_alpha = math.exp(-capped_sec / max(1.0, self.sleep_fatigue_tau))
            a_alpha = math.exp(-capped_sec / max(1.0, self.sleep_arousal_tau))
            self.load *= f_alpha
            self.fatigue = self._clamp01(1.0 - math.exp(-self.load))
            self.arousal = self._clamp01(self.arousal * a_alpha + 0.30 * (1.0 - a_alpha))
            self.stability = self._clamp01(self.stability * a_alpha + 0.78 * (1.0 - a_alpha))
            self.curiosity = self._clamp01(self.curiosity * f_alpha + 0.56 * (1.0 - f_alpha))
            self.valence *= a_alpha
        return {
            "sleep_hours": sleep_hours,
            "fatigue_before": fatigue_before,
            "fatigue_after": self.fatigue,
            "arousal_after": self.arousal,
            "curiosity_after": self.curiosity,
            "stability_after": self.stability,
        }

    def _clamp01(self, x: float) -> float:
        return max(0.0, min(1.0, float(x)))

    def state_dict(self) -> dict[str, float]:
        return {
            "arousal": self.arousal,
            "curiosity": self.curiosity,
            "fatigue": self.fatigue,
            "stability": self.stability,
            "valence": self.valence,
            "load": self.load,
            "ep_ema": self.ep_ema,
            "ep_var": self.ep_var,
            "surprise_ema": self.surprise_ema,
            "err_ref": self.err_ref,
            "fe_fast": self.fe_fast,
            "fe_slow": self.fe_slow,
            "da_ema": self.da_ema,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        for ch in CHANNELS:
            setattr(self, ch, self._clamp01(float(state.get(ch, getattr(self, ch)))))
        self.valence = max(-1.0, min(1.0, float(state.get("valence", self.valence))))
        for key in ("ep_ema", "ep_var", "surprise_ema", "err_ref", "fe_fast", "fe_slow", "da_ema"):
            setattr(self, key, float(state.get(key, getattr(self, key))))
        # v2.0 checkpoints carry no load integrator: rebuild it from the stored fatigue
        default_load = -math.log(max(1e-4, 1.0 - min(0.999, self.fatigue)))
        self.load = float(state.get("load", default_load))
