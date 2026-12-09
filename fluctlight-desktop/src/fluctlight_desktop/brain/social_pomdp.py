"""L2 Discrete Social POMDP (v3.0) + Attention Schema (AST).

EFE of each communicative act u (no per-action hand bonuses):

    G(u) = -[ w_e * ( IG_social(u) + lambda_e * latent(u) + lambda_o * outcome_ep(u) + [u=ASK] * concept_ep )
            + w_p * ( E_q(o|u)[C] + lambda_i * homeo(u) + lambda_v * outcome_value(u) ) ]  - ln E(u)

    IG_social(u)     exact expected state information gain of the discrete model
    latent(u)        L1 dream (horizon H): ensemble disagreement after u, as a *relative difference* to QUIET,
                     gated by how much experience the world model has (an untrained L1 cannot steer)
    homeo(u)         L1 dream: predicted homeostatic value relative to QUIET, normalised by its running scale
    outcome_value(u) L1.5 mid-term outcome model: confidence-gated utility of what followed u in the past
                     (user engaged / dismissed weighted by the learned preferences C, valence, fatigue, info gain)
    outcome_ep(u)    relative disagreement of the outcome ensemble (what would happen is still unknown)
    concept_ep       ASK only: how much an unexplained, uncertain screen could be resolved by asking the user
    ln E(u)          habit prior: hard cooldowns + *learned* speech cost and interruption cost

A (Dirichlet pA), B (Dirichlet pB), C and the two habit costs all learn online from feedback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable
import torch


SOCIAL_STATES = ["FOCUSED", "STUCK", "RELAXED", "AWAY"]
SOCIAL_OBS = [
    "STEADY_WORK",
    "HIGH_SURPRISE_STUCK",
    "USER_ENGAGED",
    "USER_DISMISSED",
    "LONG_IDLE",
]
SOCIAL_ACTIONS = [
    "STAY_QUIET",
    "SACCADE_ZOOM",
    "ASK_QUESTION",
    "OFFER_INSIGHT",
    "EMPATHIZE_REST",
]
SPEECH_ACTS = ("ASK_QUESTION", "OFFER_INSIGHT", "EMPATHIZE_REST")

C_INIT = [0.35, -0.25, 1.15, -1.35, -0.10]


@dataclass
class POMDPDecision:
    action: str
    target_patch: int
    obs_label: str
    qs: dict[str, float]
    vfe: float
    q_pi: dict[str, float]
    efe: dict[str, float]
    epistemic_map: dict[str, float]
    pragmatic_map: dict[str, float]
    reason: str
    latent_epistemic: dict[str, float] = field(default_factory=dict)
    homeo_value: dict[str, float] = field(default_factory=dict)
    habit_prior: dict[str, float] = field(default_factory=dict)
    user_busy: bool = False
    outcome_value: dict[str, float] = field(default_factory=dict)
    think_depth: int = 1
    think_trace: list[tuple[int, str, float]] = field(default_factory=list)
    effective_interrupt_cost: float = 0.0
    rho_sync: float = 0.0
    halted_by_sync: bool = False


class AttentionSchema:
    """AST: grounds self-reports in actually observed attention data (no free-form claims)."""

    def __init__(self) -> None:
        self.last_patch: int = 0
        self.last_gwt_winner: str = "PERIPHERAL_VISION"
        self.last_surprise_reason: str = "startup"
        self.last_fovea_used: bool = False
        self.last_app: str = "desktop"
        self.last_window_title: str = ""
        self.known_concept: str = ""
        self.screen_uncertainty: float = 0.0

    def update(
        self,
        patch_idx: int,
        gwt_winner: str,
        surprise_reason: str,
        fovea_used: bool,
        app_name: str,
        window_title: str = "",
        known_concept: str = "",
        screen_uncertainty: float = 0.0,
    ) -> None:
        self.known_concept = str(known_concept)
        self.screen_uncertainty = float(screen_uncertainty)
        self.last_patch = int(patch_idx)
        self.last_gwt_winner = str(gwt_winner)
        self.last_surprise_reason = str(surprise_reason)
        self.last_fovea_used = bool(fovea_used)
        self.last_app = str(app_name)
        self.last_window_title = str(window_title)

    def self_report(self) -> dict[str, object]:
        return {
            "attended_patch": self.last_patch,
            "gwt_winner": self.last_gwt_winner,
            "fovea_zoomed": self.last_fovea_used,
            "app_name": self.last_app,
            "window_title": self.last_window_title[:60],
            "focus_reason": self.last_surprise_reason,
            "known_concept": self.known_concept,
            "screen_uncertainty": round(self.screen_uncertainty, 3),
        }


class SocialPOMDP:
    """Exact discrete active inference over user state x communicative acts, in strict FP32."""

    def __init__(
        self,
        num_patches: int = 12,
        gamma: float = 4.5,
        epistemic_weight: float = 1.2,
        pragmatic_weight: float = 1.0,
        speak_cooldown_sec: float = 75.0,
        saccade_cooldown_sec: float = 6.0,
        idle_busy_threshold_sec: float = 3.0,
        pa_lr: float = 0.35,
        c_lr: float = 0.08,
        latent_epistemic_weight: float = 0.6,
        intero_pragmatic_weight: float = 2.0,
        interrupt_cost_init: float = 0.75,
        interrupt_cost_lr: float = 0.15,
        pb_lr: float = 0.05,
        latent_gain: float = 10.0,
        outcome_value_weight: float = 1.0,
        outcome_epistemic_weight: float = 0.3,
        concept_ask_weight: float = 1.6,
        look_before_speak_enabled: bool = True,
        look_before_speak_min_unknown: float = 0.45,
        look_before_speak_bonus: float = 1.60,
        look_before_speak_speech_penalty: float = 0.80,
        interrupt_flow_gain: float = 1.6,
        interrupt_struggle_relief: float = 0.85,
        interrupt_flow_bias: float = 1.8,
        flow_protect_threshold: float = 0.55,
        struggle_assist_threshold: float = 0.60,
        interrupt_cost_min: float = 0.05,
        interrupt_cost_max: float = 5.0,
        device: str = "cuda",
    ) -> None:
        self.latent_gain = latent_gain
        self.outcome_value_weight = outcome_value_weight
        self.outcome_epistemic_weight = outcome_epistemic_weight
        self.concept_ask_weight = concept_ask_weight
        self.look_before_speak_enabled = bool(look_before_speak_enabled)
        self.look_before_speak_min_unknown = float(look_before_speak_min_unknown)
        self.look_before_speak_bonus = float(look_before_speak_bonus)
        self.look_before_speak_speech_penalty = float(look_before_speak_speech_penalty)
        self.interrupt_flow_gain = float(interrupt_flow_gain)
        self.interrupt_struggle_relief = float(interrupt_struggle_relief)
        self.interrupt_flow_bias = float(interrupt_flow_bias)
        self.flow_protect_threshold = float(flow_protect_threshold)
        self.struggle_assist_threshold = float(struggle_assist_threshold)
        self.interrupt_cost_min = float(interrupt_cost_min)
        self.interrupt_cost_max = float(interrupt_cost_max)
        self.homeo_scale: float = 1e-3  # running mean |homeo(u) - homeo(QUIET)| (normaliser)
        self.num_patches = num_patches
        self.gamma = gamma
        self.epistemic_weight = epistemic_weight
        self.pragmatic_weight = pragmatic_weight
        self.speak_cooldown_sec = speak_cooldown_sec
        self.saccade_cooldown_sec = saccade_cooldown_sec
        self.idle_busy_threshold_sec = idle_busy_threshold_sec
        self.pa_lr = pa_lr
        self.c_lr = c_lr
        self.latent_epistemic_weight = latent_epistemic_weight
        self.intero_pragmatic_weight = intero_pragmatic_weight
        self.interrupt_cost_lr = interrupt_cost_lr
        self.pb_lr = pb_lr
        self.device = torch.device(device)
        self.eps = 1e-16

        # Dirichlet pA: (O=5, S=4)
        self.pA = torch.tensor(
            [
                [8.0, 2.0, 3.0, 0.5],  # STEADY_WORK
                [1.5, 7.5, 1.0, 0.5],  # HIGH_SURPRISE_STUCK
                [2.0, 2.5, 5.5, 0.5],  # USER_ENGAGED
                [3.5, 1.5, 0.5, 0.5],  # USER_DISMISSED
                [0.5, 1.0, 2.5, 9.0],  # LONG_IDLE
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.pA_init = self.pA.clone()
        # Dirichlet pB: (S'=4, S=4, U=5), initialised from the v2.0 hand-set B with concentration 20
        self.pB = (self._build_B() * 20.0).to(self.device)

        self.C = torch.tensor(C_INIT, dtype=torch.float32, device=self.device)
        self.C_init = self.C.clone()
        self.qs = torch.tensor([0.50, 0.15, 0.25, 0.10], dtype=torch.float32, device=self.device)
        self._qs_prev = self.qs.clone()
        self._last_action_idx = 0

        # Learned habit priors (ln E): cost of speaking at all / extra cost of interrupting a busy user
        self.speech_cost: float = 0.35
        self.interrupt_cost: float = float(interrupt_cost_init)
        self.ep_ref: float = 1e-3  # EMA of the QUIET dream epistemic (normaliser)

        self.last_speak_time: float = 0.0
        self.last_saccade_time: float = 0.0
        self.feedback_counts = {"accepted": 0, "ignored": 0, "dismissed": 0}

    def _build_B(self) -> torch.Tensor:
        B = torch.zeros((4, 4, 5), dtype=torch.float32)
        stay = torch.tensor(
            [[0.82, 0.12, 0.15, 0.08], [0.10, 0.78, 0.08, 0.05], [0.06, 0.07, 0.70, 0.12], [0.02, 0.03, 0.07, 0.75]],
            dtype=torch.float32,
        )
        B[:, :, 0] = stay
        # SACCADE_ZOOM (u=1): asymmetric epistemic transition distinct from STAY_QUIET
        B[:, :, 1] = torch.tensor(
            [[0.74, 0.16, 0.14, 0.06], [0.16, 0.72, 0.10, 0.04], [0.07, 0.08, 0.68, 0.12], [0.03, 0.04, 0.08, 0.78]],
            dtype=torch.float32,
        )
        B[:, :, 2] = torch.tensor(
            [[0.72, 0.32, 0.20, 0.10], [0.18, 0.45, 0.10, 0.05], [0.08, 0.20, 0.65, 0.15], [0.02, 0.03, 0.05, 0.70]],
            dtype=torch.float32,
        )
        B[:, :, 3] = torch.tensor(
            [[0.74, 0.42, 0.22, 0.10], [0.16, 0.36, 0.08, 0.05], [0.08, 0.19, 0.65, 0.15], [0.02, 0.03, 0.05, 0.70]],
            dtype=torch.float32,
        )
        B[:, :, 4] = torch.tensor(
            [[0.68, 0.20, 0.18, 0.08], [0.10, 0.38, 0.07, 0.04], [0.20, 0.39, 0.70, 0.18], [0.02, 0.03, 0.05, 0.70]],
            dtype=torch.float32,
        )
        return B

    @property
    def B(self) -> torch.Tensor:
        return (self.pB + self.eps) / torch.sum(self.pB + self.eps, dim=0, keepdim=True)

    def get_A(self) -> torch.Tensor:
        return (self.pA + self.eps) / torch.sum(self.pA + self.eps, dim=0, keepdim=True)

    def classify_observation(
        self,
        vfe_z: float,
        idle_seconds: float,
        user_engaged: bool = False,
        user_dismissed: bool = False,
    ) -> int:
        if user_dismissed:
            return 3
        if user_engaged:
            return 2
        if idle_seconds >= 60.0:
            return 4
        if vfe_z >= 1.4:
            return 1
        return 0

    def compute_effective_interrupt_cost(
        self,
        flow_score: float = 0.0,
        struggle_score: float = 0.0,
    ) -> float:
        """Dynamic interruption cost C_int_eff(t) driven by Slow-layer Flow / Struggle state."""
        flow = max(0.0, min(1.0, float(flow_score)))
        struggle = max(0.0, min(1.0, float(struggle_score)))
        c_eff = (
            self.interrupt_cost
            * (1.0 + self.interrupt_flow_gain * flow - self.interrupt_struggle_relief * struggle)
            + self.interrupt_flow_bias * max(0.0, flow - self.flow_protect_threshold)
        )
        return float(max(self.interrupt_cost_min, min(self.interrupt_cost_max, c_eff)))

    @torch.no_grad()
    def step(
        self,
        obs_idx: int,
        patch_epistemic: torch.Tensor,
        patch_errors: torch.Tensor,
        vfe_z: float,
        idle_seconds: float,
        now_ts: float | None = None,
        plasticity_gain: float = 1.0,
        learn: bool = True,
        deterministic: bool = True,
        dream_epistemic: dict[str, float] | None = None,
        dream_homeo: dict[str, float] | None = None,
        wm_confidence: float = 1.0,
        outcome_value: dict[str, float] | None = None,
        outcome_epistemic: dict[str, float] | None = None,
        concept_epistemic: float = 0.0,
        deliberate: Callable[[int], tuple[dict[str, float], dict[str, float]]] | None = None,
        max_depth: int = 1,
        halt_margin: float = 0.1,
        salience_map: torch.Tensor | None = None,
        ior_map: torch.Tensor | None = None,
        fovea_verified: bool = True,
        screen_uncertainty: float = 0.0,
        flow_score: float = 0.0,
        struggle_score: float = 0.0,
        ctm_sync_fn: Callable[[int], float] | None = None,
        rho_halt: float = 0.82,
    ) -> POMDPDecision:
        """One decision. With `deliberate` and max_depth > 1 (a surprising moment), the policy is re-evaluated
        with deeper imagined futures (deliberate(d) -> dream tables at depth d) until the chosen act is the same
        at two consecutive depths and leads the runner-up by >= halt_margin in q(pi), or max_depth is reached
        (adaptive halting)."""
        now = time.time() if now_ts is None else now_ts
        A = self.get_A()
        B = self.B

        # 1. Exact Bayesian state inference with the prior propagated through B under the last action
        prior = B[:, :, self._last_action_idx] @ self.qs + self.eps
        prior = prior / torch.sum(prior)
        lik = A[obs_idx] + self.eps
        post = lik * prior
        qs_new = post / torch.sum(post)
        kl_div = torch.sum(qs_new * (torch.log(qs_new + self.eps) - torch.log(prior + self.eps)))
        accuracy = torch.sum(qs_new * torch.log(lik))
        vfe = float((kl_div - accuracy).item())

        # 2. Dirichlet learning of A and B (learn_A / learn_B)
        if learn:
            self.pA[obs_idx] += (self.pa_lr * plasticity_gain) * qs_new
            self.pA = torch.clamp(self.pA, min=0.1, max=80.0)
            self.pB[:, :, self._last_action_idx] += (self.pb_lr * plasticity_gain) * torch.outer(qs_new, self.qs)
            self.pB = torch.clamp(self.pB, min=0.05, max=200.0)
        self._qs_prev = self.qs
        self.qs = qs_new

        # 3. Saccade target: where the forecast was most uncertain x where prediction failed (+ semantic salience & IOR)
        target_patch = self.select_target_patch(
            patch_epistemic,
            patch_errors,
            salience_map=salience_map,
            ior_map=ior_map,
        )

        speak_ready = (now - self.last_speak_time) >= self.speak_cooldown_sec
        saccade_ready = (now - self.last_saccade_time) >= self.saccade_cooldown_sec
        user_busy = idle_seconds < self.idle_busy_threshold_sec
        flow_val = max(0.0, min(1.0, float(flow_score)))
        struggle_val = max(0.0, min(1.0, float(struggle_score)))
        c_eff = self.compute_effective_interrupt_cost(flow_val, struggle_val)
        struggle_assist = struggle_val >= self.struggle_assist_threshold
        flow_protect = flow_val >= self.flow_protect_threshold

        dream_epistemic = dream_epistemic or {}
        dream_homeo = dream_homeo or {}
        if "STAY_QUIET" in dream_epistemic:
            self.ep_ref = 0.95 * self.ep_ref + 0.05 * max(1e-9, float(dream_epistemic["STAY_QUIET"]))
        homeo_quiet = float(dream_homeo.get("STAY_QUIET", 0.0))
        ep_quiet = max(1e-12, float(dream_epistemic.get("STAY_QUIET", 0.0)))
        if dream_homeo:
            diffs = [abs(float(v) - homeo_quiet) for k, v in dream_homeo.items() if k != "STAY_QUIET"]
            if diffs:
                self.homeo_scale = 0.95 * self.homeo_scale + 0.05 * max(1e-6, sum(diffs) / len(diffs))
        wm_conf = max(0.0, min(1.0, float(wm_confidence)))
        outcome_value = outcome_value or {}
        outcome_epistemic = outcome_epistemic or {}

        def _evaluate(dream_epistemic: dict[str, float], dream_homeo: dict[str, float]):
            homeo_quiet = float(dream_homeo.get("STAY_QUIET", 0.0))
            ep_quiet = max(1e-12, float(dream_epistemic.get("STAY_QUIET", 0.0)))
            outcome_map: dict[str, float] = {}
            epistemic_map: dict[str, float] = {}
            pragmatic_map: dict[str, float] = {}
            latent_map: dict[str, float] = {}
            homeo_map: dict[str, float] = {}
            habit_map: dict[str, float] = {}
            efe_map: dict[str, float] = {}
            efe_vals: list[float] = []

            for u_idx, u_name in enumerate(SOCIAL_ACTIONS):
                qs_next = B[:, :, u_idx] @ self.qs + self.eps
                qs_next = qs_next / torch.sum(qs_next)
                qo_next = A @ qs_next + self.eps
                qo_next = qo_next / torch.sum(qo_next)

                info_gain = 0.0
                for o_idx in range(len(SOCIAL_OBS)):
                    post_o = A[o_idx] * qs_next + self.eps
                    post_o = post_o / torch.sum(post_o)
                    kl_o = torch.sum(post_o * (torch.log(post_o + self.eps) - torch.log(qs_next + self.eps)))
                    info_gain += float((qo_next[o_idx] * kl_o).item())

                latent_ep = 0.0
                if u_name in dream_epistemic:
                    rel = (float(dream_epistemic[u_name]) - ep_quiet) / ep_quiet
                    latent_ep = wm_conf * max(-1.0, min(2.0, self.latent_gain * rel))
                homeo_raw = float(dream_homeo.get(u_name, homeo_quiet)) - homeo_quiet
                homeo = wm_conf * 0.5 * max(-2.0, min(2.0, homeo_raw / max(1e-6, self.homeo_scale)))
                o_val = float(outcome_value.get(u_name, 0.0))
                o_ep = float(outcome_epistemic.get(u_name, 0.0))
                c_ep = float(concept_epistemic) if u_name == "ASK_QUESTION" else 0.0

                social_prag = float(torch.sum(qo_next * self.C).item())

                ln_e = 0.0
                if u_name == "SACCADE_ZOOM" and not saccade_ready:
                    ln_e -= 3.0
                if u_name in SPEECH_ACTS:
                    ln_e -= self.speech_cost
                    if not speak_ready:
                        ln_e -= 4.0
                    # v4.0 Phase 2: Slow-layer Flow protection & Struggle assistance
                    if struggle_assist:
                        # User appears stuck/struggling: allow supportive speech with reduced cost
                        ln_e -= 0.25 * c_eff
                    elif (user_busy or flow_protect) and vfe_z < 2.2:
                        ln_e -= c_eff

                # v4.0 Phase 1: Look-Before-Speak EFE gate (epistemic zoom before speaking on unverified screen)
                lbs_ep = 0.0
                needs_look = (
                    self.look_before_speak_enabled
                    and (not fovea_verified)
                    and (float(screen_uncertainty) >= self.look_before_speak_min_unknown or float(vfe_z) >= 1.4)
                )
                if needs_look:
                    drive = max(float(screen_uncertainty), min(1.0, max(0.0, float(vfe_z) / 2.5)))
                    if u_name == "SACCADE_ZOOM" and saccade_ready:
                        lbs_ep = self.look_before_speak_bonus * drive
                    elif u_name in ("ASK_QUESTION", "OFFER_INSIGHT"):
                        ln_e -= self.look_before_speak_speech_penalty

                ep_total = (info_gain + self.latent_epistemic_weight * latent_ep
                            + self.outcome_epistemic_weight * o_ep + self.concept_ask_weight * c_ep + lbs_ep)
                prag_total = social_prag + self.intero_pragmatic_weight * homeo + self.outcome_value_weight * o_val
                outcome_map[u_name] = o_val
                g = -(self.epistemic_weight * ep_total + self.pragmatic_weight * prag_total) - ln_e

                epistemic_map[u_name] = float(ep_total)
                pragmatic_map[u_name] = float(prag_total)
                latent_map[u_name] = float(latent_ep)
                homeo_map[u_name] = float(homeo)
                habit_map[u_name] = float(ln_e)
                efe_map[u_name] = float(g)
                efe_vals.append(g)

            g_t = torch.tensor(efe_vals, dtype=torch.float32, device=self.device)
            logits = -self.gamma * g_t
            logits = logits - torch.max(logits)
            probs = torch.softmax(logits, dim=0)
            probs = (probs + self.eps) / torch.sum(probs + self.eps)
            return epistemic_map, pragmatic_map, latent_map, homeo_map, habit_map, efe_map, outcome_map, probs

        def _top(probs: torch.Tensor) -> tuple[str, float, float]:
            top2 = torch.topk(probs, 2)
            return (SOCIAL_ACTIONS[int(top2.indices[0].item())], float(top2.values[0].item()),
                    float((top2.values[0] - top2.values[1]).item()))

        maps = _evaluate(dream_epistemic, dream_homeo)
        a0, q0, m0 = _top(maps[-1])
        trace = [(1, a0, round(q0, 4))]
        depth, prev_act = 1, a0
        rho_sync = float(ctm_sync_fn(1)) if ctm_sync_fn is not None else 0.0
        halted_by_sync = False
        if deliberate is not None and max_depth > 1:
            for d in range(2, int(max_depth) + 1):
                de, dh = deliberate(d)
                maps = _evaluate(de, dh)
                a_d, q_d, m_d = _top(maps[-1])
                trace.append((d, a_d, round(q_d, 4)))
                depth = d
                if ctm_sync_fn is not None:
                    rho_sync = float(ctm_sync_fn(d))
                if rho_sync >= float(rho_halt):
                    halted_by_sync = True
                    break
                if a_d == prev_act and m_d >= halt_margin:
                    break
                prev_act = a_d
        epistemic_map, pragmatic_map, latent_map, homeo_map, habit_map, efe_map, outcome_map, probs = maps
        q_pi = {u_name: float(probs[i].item()) for i, u_name in enumerate(SOCIAL_ACTIONS)}
        chosen_idx = int(torch.argmax(probs).item()) if deterministic else int(torch.multinomial(probs, 1).item())
        chosen = SOCIAL_ACTIONS[chosen_idx]
        if chosen in SPEECH_ACTS and not speak_ready:
            chosen = "SACCADE_ZOOM" if saccade_ready else "STAY_QUIET"
        if chosen == "SACCADE_ZOOM" and not saccade_ready:
            chosen = "STAY_QUIET"

        belief_name = SOCIAL_STATES[int(torch.argmax(self.qs).item())]
        if chosen == "SACCADE_ZOOM":
            self.last_saccade_time = now
            reason = f"Epistemic zoom on patch #{target_patch} (latent_ep={latent_map[chosen]:.2f})"
        elif chosen in SPEECH_ACTS:
            self.last_speak_time = now
            self.last_saccade_time = now
            reason = f"Social POMDP act={chosen} (belief={belief_name}, G={efe_map[chosen]:+.2f})"
        else:
            reason = f"Quiet observation (belief={belief_name})"
        self._last_action_idx = SOCIAL_ACTIONS.index(chosen)

        return POMDPDecision(
            action=chosen,
            target_patch=target_patch,
            obs_label=SOCIAL_OBS[obs_idx],
            qs={name: float(self.qs[i].item()) for i, name in enumerate(SOCIAL_STATES)},
            vfe=vfe,
            q_pi=q_pi,
            efe=efe_map,
            epistemic_map=epistemic_map,
            pragmatic_map=pragmatic_map,
            reason=reason,
            latent_epistemic=latent_map,
            homeo_value=homeo_map,
            habit_prior=habit_map,
            user_busy=user_busy,
            outcome_value=outcome_map,
            think_depth=depth,
            think_trace=trace,
            effective_interrupt_cost=c_eff,
            rho_sync=rho_sync,
            halted_by_sync=halted_by_sync,
        )

    @torch.no_grad()
    def select_target_patch(
        self,
        patch_epistemic: torch.Tensor,
        patch_errors: torch.Tensor,
        salience_map: torch.Tensor | None = None,
        ior_map: torch.Tensor | None = None,
    ) -> int:
        pe = patch_epistemic.detach().to(device=self.device, dtype=torch.float32).view(self.num_patches)
        perr = patch_errors.detach().to(device=self.device, dtype=torch.float32).view(self.num_patches)
        base = (pe / torch.max(pe).clamp(min=1e-9)) * 0.65 + (perr / torch.max(perr).clamp(min=1e-9)) * 0.35
        if salience_map is not None:
            # salience_map already incorporates SpatialSalienceMap's single-responsibility IOR suppression
            sal = salience_map.detach().to(device=self.device, dtype=torch.float32).view(self.num_patches)
            sal_n = sal / torch.max(sal).clamp(min=1e-9)
            score = 0.45 * base + 0.55 * sal_n
        else:
            score = base
            if ior_map is not None:
                ior = ior_map.detach().to(device=self.device, dtype=torch.float32).view(self.num_patches).clamp(0.0, 1.0)
                score = score * (1.0 - 0.65 * ior)
        return int(torch.argmax(score).item())

    def override_action(self, action: str) -> None:
        """Keep B learning consistent when the UI forces an action."""
        if action in SOCIAL_ACTIONS:
            self._last_action_idx = SOCIAL_ACTIONS.index(action)

    @torch.no_grad()
    def update_preference_from_feedback(self, obs_idx: int, da_signal: float) -> None:
        """Evolve preference C from social feedback (DA): values grow from interaction."""
        self.C[obs_idx] = torch.clamp(self.C[obs_idx] + self.c_lr * da_signal, -3.0, 3.0)

    def update_habits(self, outcome: str, was_busy: bool) -> None:
        """Learn the speech habit priors from how the user responded to an autonomous utterance."""
        lr = self.interrupt_cost_lr
        if outcome == "accepted":
            self.speech_cost = max(0.0, self.speech_cost - 0.5 * lr)
            if was_busy:
                self.interrupt_cost = max(0.0, self.interrupt_cost - lr)
        elif outcome == "ignored":
            self.speech_cost = min(3.0, self.speech_cost + 0.25 * lr)
            if was_busy:
                self.interrupt_cost = min(4.0, self.interrupt_cost + 0.5 * lr)
        elif outcome == "dismissed":
            self.speech_cost = min(3.0, self.speech_cost + lr)
            if was_busy:
                self.interrupt_cost = min(4.0, self.interrupt_cost + 2.0 * lr)
        if outcome in self.feedback_counts:
            self.feedback_counts[outcome] += 1

    def values_snapshot(self) -> dict[str, object]:
        return {
            "A": self.get_A().detach().cpu().tolist(),
            "A_init": ((self.pA_init + self.eps) / torch.sum(self.pA_init + self.eps, dim=0, keepdim=True)).cpu().tolist(),
            "C": self.C.detach().cpu().tolist(),
            "C_init": self.C_init.detach().cpu().tolist(),
            "speech_cost": self.speech_cost,
            "interrupt_cost": self.interrupt_cost,
            "feedback_counts": dict(self.feedback_counts),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "pA": self.pA.detach().cpu(),
            "pB": self.pB.detach().cpu(),
            "C": self.C.detach().cpu(),
            "qs": self.qs.detach().cpu(),
            "last_action_idx": self._last_action_idx,
            "speech_cost": self.speech_cost,
            "interrupt_cost": self.interrupt_cost,
            "ep_ref": self.ep_ref,
            "homeo_scale": self.homeo_scale,
            "feedback_counts": dict(self.feedback_counts),
            "last_speak_time": self.last_speak_time,
            "last_saccade_time": self.last_saccade_time,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        for attr in ("pA", "pB", "C", "qs"):
            val = state.get(attr)
            if isinstance(val, torch.Tensor) and val.shape == getattr(self, attr).shape:
                setattr(self, attr, val.to(device=self.device, dtype=torch.float32))
        self._last_action_idx = int(state.get("last_action_idx", self._last_action_idx))
        self.speech_cost = float(state.get("speech_cost", self.speech_cost))
        self.interrupt_cost = float(state.get("interrupt_cost", self.interrupt_cost))
        self.ep_ref = float(state.get("ep_ref", self.ep_ref))
        self.homeo_scale = float(state.get("homeo_scale", self.homeo_scale))
        fc = state.get("feedback_counts")
        if isinstance(fc, dict):
            self.feedback_counts.update({k: int(v) for k, v in fc.items() if k in self.feedback_counts})
        self.last_speak_time = float(state.get("last_speak_time", self.last_speak_time))
        self.last_saccade_time = float(state.get("last_saccade_time", self.last_saccade_time))
