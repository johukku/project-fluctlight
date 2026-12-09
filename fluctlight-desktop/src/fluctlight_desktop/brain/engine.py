"""Mini-Fluctlight v3.0 Brain Engine.

Tick (causal order, one forecast per executed action):
    L0 SigLIP2/ruri ->  taught-concept learning / matching  ->  L1 perceive (score o_t vs forecast)
    ->  HDC recall  ->  neuromodulation  ->  predictive interoception  ->  L1 learn_transition (online)
    ->  L1.5 outcome model: close records whose mid-term outcome is now known, learn
    ->  L1 dream: horizon-H rollouts for all 5 acts  ->  screen uncertainty (ensemble x novelty x concepts)
    ->  L2 Social POMDP EFE (+normalised dream, +outcome value/epistemic, +ASK concept value)
    ->  L1 commit(a_t)  ->  open outcome record for a_t  ->  GWT  ->  AST  ->  memory write  ->  idle nap

The language cortex never decides: it receives the SpeechIntent built here (act + grounded facts).
"""

from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import time
from typing import Any
from PIL import Image
import torch

import math

from fluctlight_desktop.brain.bpc_layer import BidirectionalPCLayer
from fluctlight_desktop.brain.causal_self_graph import CausalSelfGraph
from fluctlight_desktop.brain.concept_memory import ConceptMemory
from fluctlight_desktop.brain.counterfactual_nap import CounterfactualNapDistiller
from fluctlight_desktop.brain.eligibility import ContinuousEligibilityTrace
from fluctlight_desktop.brain.gwt import GlobalWorkspace
from fluctlight_desktop.brain.hierarchical_cfc import HierarchicalFastSlowCfC
from fluctlight_desktop.brain.homeostasis_cfc import InteroceptiveState
from fluctlight_desktop.brain.memory_hdc import HyperdimensionalMemory, SchemaMismatchError
from fluctlight_desktop.brain.metrics import GrowthMetrics
from fluctlight_desktop.brain.neuromod import NeuromodulatorGate
from fluctlight_desktop.brain.outcome_model import ActionOutcomeModel, utility
from fluctlight_desktop.brain.precision import get_vram_stats_mb
from fluctlight_desktop.brain.semantic_atlas import SemanticAtlas
from fluctlight_desktop.brain.social_pomdp import (
    AttentionSchema,
    SOCIAL_ACTIONS,
    SPEECH_ACTS,
    SocialPOMDP,
)
from fluctlight_desktop.brain.spatial_salience import SpatialSalienceMap
from fluctlight_desktop.brain.world_model import JEPACfCWorldModel
from fluctlight_desktop.config import FluctlightConfig
from fluctlight_desktop.sensors.context import DesktopContext, WindowsContextSensor
from fluctlight_desktop.sensors.retina import FrozenRetina, FrozenTextEncoder
from fluctlight_desktop.sensors.screen import PatchBox, PeripheralFrame, ScreenSensor
from fluctlight_desktop.voice.speech_act_planner import SpeechActPlanner
from fluctlight_desktop.voice.understanding import UserIntent, UserIntentParser


MOOD_JA = {
    "Tired": "眠い", "Surprised": "びっくり", "Uneasy": "そわそわ", "Curious": "わくわく",
    "Happy": "うれしい", "Focused": "集中", "Calm": "おだやか",
}
BELIEF_JA = {"FOCUSED": "集中して作業中", "STUCK": "詰まっていそう", "RELAXED": "くつろぎ中", "AWAY": "離席中"}
REPLY_ACT_BY_INTENT = {
    "REQUEST_QUIET": "ACK_QUIET",
    "SLEEP": "SUGGEST_REST",
    "ASK_STATE": "REPORT_STATE",
    "ASK_SCREEN": "REPORT_ATTENTION",
    "REQUEST_HELP": "OFFER_HELP",
    "PRAISE": "THANK",
    "COMPLAINT": "EMPATHIZE",
    "GREETING": "GREET",
    "SMALLTALK": "SMALLTALK",
    "ASK_MEMORY": "REPORT_MEMORY",
    "REQUEST_ACTION": "DECLINE_ACTION",
    "ASK_WORLD": "DECLINE_UNKNOWN",
    "ASK_IDENTITY": "INTRODUCE_SELF",
}
# What the brain decided and why, given to the language cortex as a fact: the act itself is grounded content
# (v3.0 rejected every rest suggestion because "let's take a break" matched none of the observed facts)
DECISION_FACTS = {
    "EMPATHIZE_REST": "脳の判断: 作業が続いて疲れが見えるので、休憩をすすめたい",
    "SUGGEST_REST": "脳の判断: そろそろ休むことをすすめたい",
    "ASK_QUESTION": "脳の判断: 予想外の変化について、ユーザーに短く尋ねたい",
    "OFFER_INSIGHT": "脳の判断: 気づいた画面の変化を短く伝えたい",
    "OFFER_HELP": "脳の判断: 一緒に考えて手伝いたい（実際の操作はできない）",
    "EMPATHIZE": "脳の判断: ユーザーのつらさに寄り添いたい",
    "THANK": "脳の判断: ほめられてうれしいので、お礼を言いたい",
    "GREET": "脳の判断: 挨拶を返したい",
    "ACK_QUIET": "脳の判断: しばらく静かに見守る",
}
CAPABILITY_FACT = ("自分にできること: 画面を見ること、話すこと、教わった画面を覚えること。"
                   "ファイル・メール・予定・検索・アプリの操作や、外部への送信はできない")
WORLD_FACT = "画面の外の情報（ネット・ニュース・天気・相場など）は見られない。分かるのは画面と会話と自分の記憶だけ"
SELF_FACT = ("自分: Fluctlight。画面を見て、気分と記憶を持つ小さな脳。"
             "何を言うかは脳が決め、言葉は手元の小さな言語モデルが清書している")
FOVEA_ACTS = ("SACCADE_ZOOM",) + SPEECH_ACTS
# A user message right after a concept question counts as an explanation unless it is clearly something else
NOT_AN_EXPLANATION = ("REQUEST_QUIET", "SLEEP", "GREETING", "COMPLAINT", "ASK_STATE", "ASK_MEMORY",
                      "REQUEST_ACTION", "ASK_WORLD", "ASK_IDENTITY")


@dataclass
class StepTelemetry:
    timestamp: float
    dt: float
    app_name: str
    window_title: str
    idle_seconds: float
    app_switched: bool
    vis_pred_err: float
    intero_pred_err: float
    total_pred_err: float
    vfe_zscore: float
    epistemic_global: float
    dream_epistemic: float
    online_loss: float
    min_std_b: float
    ring_buffer_size: int
    nap_count: int
    patch_errors: list[float]
    patch_epistemic: list[float]
    grid_cols: int
    grid_rows: int
    patch_boxes: list[PatchBox]
    arousal: float
    curiosity: float
    fatigue: float
    stability: float
    mood_label: str
    cfc_hidden_norm: float
    ne: float
    ach: float
    da: float
    plasticity_gain: float
    gwt_winner: str
    gwt_ignited: bool
    gwt_tags: list[str]
    pomdp_belief: dict[str, float]
    pomdp_obs: str
    pomdp_vfe: float
    action: str
    target_patch: int
    q_pi: dict[str, float]
    efe: dict[str, float]
    epistemic_map: dict[str, float]
    pragmatic_map: dict[str, float]
    reason: str
    ast_report: dict[str, object]
    novelty: float
    top_similarity: float
    recall_summary: str | None
    memory_count: int
    memory_written: bool
    latency_ms: float
    vram_alloc_mb: float
    vram_peak_mb: float
    fovea_image: Image.Image | None
    peripheral_image: Image.Image | None
    shapes: dict[str, tuple[int, ...]]
    capture_ok: bool = True
    fovea_used: bool = False
    # v2.2
    extero_err: float = 0.0
    valence: float = 0.0
    prior_weight: float = 0.0
    intero_evidence: dict[str, float] = field(default_factory=dict)
    dream_horizon: int = 0
    dream_table: dict[str, dict[str, float]] = field(default_factory=dict)
    latent_epistemic: dict[str, float] = field(default_factory=dict)
    homeo_value: dict[str, float] = field(default_factory=dict)
    habit_prior: dict[str, float] = field(default_factory=dict)
    user_busy: bool = False
    speech_cost: float = 0.0
    interrupt_cost: float = 0.0
    napped: bool = False
    nap_stats: dict[str, Any] | None = None
    user_intent: dict[str, Any] | None = None
    speech_feedback: str | None = None
    forced: str | None = None
    # v3.0
    uncertainty_raw: float = 0.0
    unknown_score: float = 0.0
    concept_label: str = ""
    concept_desc: str = ""
    concept_sim: float = 0.0
    concept_conf: float = 0.0
    ask_concept: bool = False
    concept_learned: str = ""
    outcome_value: dict[str, float] = field(default_factory=dict)
    outcome_conf: dict[str, float] = field(default_factory=dict)
    wm_confidence: float = 0.0
    # v3.5
    concept_readiness: float = 0.0
    concept_threshold: float = 0.0
    surprise: float = 0.0
    think_depth: int = 1
    think_trace: list[tuple[int, str, float]] = field(default_factory=list)
    think_ms: float = 0.0
    # v4.0 Phase 1
    salience_map: list[float] = field(default_factory=list)
    ior_map: list[float] = field(default_factory=list)
    gaze_target_label: str = ""
    fovea_kl_gain: float = 0.0
    fovea_verified: bool = False
    atlas_active: bool = False
    # v4.0 Phase 2
    g_event: float = 0.0
    rho_sync: float = 0.0
    halted_by_sync: bool = False
    flow_score: float = 0.0
    struggle_score: float = 0.0
    effective_interrupt_cost: float = 0.0
    slow_min_std: float = 0.0
    slow_eff_rank: float = 0.0
    slow_rollback_count: int = 0
    long_pred_mse: float = 0.0
    long_pred_gain: float = 0.0
    cfc_grad_norm: float = 0.0
    # v4.0 Phase 3
    bpc_ood_energy: float = 0.0
    bpc_imputed: bool = False
    viability: float = 1.0
    gwt_phi_proxy: float = 0.0
    elig_dw_max: float = 0.0
    causal_edge_count: int = 0
    self_competence: float = 0.5


class MiniFluctlightEngine:
    """Closed-loop v4.0 non-LLM brain coordinating L0/L1/L2, Fast-Slow H-JEPA, GWT, AST, neuromodulation and HDC."""

    SCHEMA_VERSION = 6
    # v4.0 Phase 2 adds obs_mask-aware CfC chunk BPTT + Fast-Slow H-JEPA: older checkpoints (including v5)
    # are strictly quarantined into state/quarantine/ and never overwritten or truncated
    MIGRATABLE_VERSIONS: tuple[int, ...] = ()

    def __init__(
        self,
        cfg: FluctlightConfig,
        device: str = "cuda",
        retina: FrozenRetina | None = None,
        text_encoder: FrozenTextEncoder | None = None,
        metrics_enabled: bool = True,
        allow_atlas_write: bool = True,
        semantic_atlas: SemanticAtlas | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = device

        self.screen = ScreenSensor(
            grid_cols=cfg.sensors.grid_cols,
            grid_rows=cfg.sensors.grid_rows,
            peripheral_size=cfg.sensors.peripheral_size,
            fovea_size=cfg.sensors.fovea_size,
            monitor_index=cfg.sensors.monitor_index,
        )
        self.context_sensor = WindowsContextSensor()

        self.retina = retina or FrozenRetina(
            model_name=cfg.sensors.vision_model,
            device=device,
            use_fp16=cfg.sensors.use_fp16_encoders,
            input_size=cfg.sensors.peripheral_size,
        )
        self.text_encoder = text_encoder or FrozenTextEncoder(
            model_name=cfg.sensors.text_model,
            device=device,
            use_fp16=cfg.sensors.use_fp16_encoders,
        )

        wm = cfg.world_model
        self.world_model = JEPACfCWorldModel(
            vis_dim=wm.vis_dim,
            text_dim=wm.text_dim,
            intero_dim=wm.intero_dim,
            action_dim=wm.action_dim,
            num_patches=cfg.sensors.num_patches,
            patch_proj_dim=wm.patch_proj_dim,
            cfc_input_dim=wm.cfc_input_dim,
            cfc_units=wm.cfc_units,
            belief_dim=wm.belief_dim,
            ensemble_size=wm.ensemble_size,
            online_lr=wm.online_lr,
            nap_lr=wm.nap_lr,
            nap_weight_decay=wm.nap_weight_decay,
            sigreg_weight=wm.sigreg_weight,
            ring_buffer_size=wm.ring_buffer_size,
            nap_local_lr=wm.nap_local_lr,
            nap_local_infer_steps=wm.nap_local_infer_steps,
            nap_local_eta_x=wm.nap_local_eta_x,
            nominal_dt=cfg.runtime.tick_interval_sec,
            nap_neff_target=wm.nap_neff_target,
            nap_dist_target=wm.nap_dist_target,
            nap_std_floor=wm.nap_std_floor,
            nap_repair_steps=wm.nap_repair_steps,
            cfc_online_lr_scale=wm.cfc_online_lr_scale,
            cfc_grad_clip=wm.cfc_grad_clip,
            min_dt=wm.min_dt,
            max_dt=wm.max_dt,
            nap_chunk_len=wm.nap_chunk_len,
            nap_chunk_batch=wm.nap_chunk_batch,
            device=device,
            seed=cfg.runtime.seed,
        )
        hcfg = cfg.hierarchical_cfc
        self.hierarchical_cfc = HierarchicalFastSlowCfC(
            fast_dim=wm.belief_dim,
            slow_units=hcfg.slow_units,
            slow_dim=hcfg.slow_dim,
            tau_slow=hcfg.tau_slow,
            alpha_event=hcfg.alpha_event,
            alpha_max=hcfg.alpha_max,
            event_w_app=hcfg.event_w_app,
            event_w_vfe=hcfg.event_w_vfe,
            event_w_delta=hcfg.event_w_delta,
            event_theta=hcfg.event_theta,
            event_beta=hcfg.event_beta,
            long_horizon_ticks=hcfg.long_horizon_ticks,
            long_head_lr=hcfg.long_head_lr,
            sigreg_weight=hcfg.sigreg_weight,
            ctm_sync_decay=hcfg.ctm_sync_decay,
            ctm_align_weight=hcfg.ctm_align_weight,
            rho_halt=hcfg.rho_halt,
            flow_struggle_window=hcfg.flow_struggle_window,
            flow_struggle_ema=hcfg.flow_struggle_ema,
            slow_std_floor=hcfg.slow_std_floor,
            slow_eff_rank_floor=hcfg.slow_eff_rank_floor,
            collapse_history_len=hcfg.collapse_history_len,
            snapshot_interval_ticks=hcfg.snapshot_interval_ticks,
            device=device,
            seed=cfg.runtime.seed,
        )
        hc = cfg.homeostasis
        self.homeostasis = InteroceptiveState(
            tau_arousal=hc.tau_arousal,
            tau_curiosity=hc.tau_curiosity,
            tau_fatigue=hc.tau_fatigue,
            tau_stability=hc.tau_stability,
            sleep_fatigue_tau=hc.sleep_fatigue_tau,
            sleep_arousal_tau=hc.sleep_arousal_tau,
            max_sleep_hours=hc.max_sleep_hours,
            tau_valence=hc.tau_valence,
            max_prior_weight=hc.max_prior_weight,
            setpoints=(hc.setpoint_arousal, hc.setpoint_curiosity, hc.setpoint_fatigue, hc.setpoint_stability),
        )
        self.neuromod = NeuromodulatorGate()
        self.gwt = GlobalWorkspace(ignition_threshold=cfg.gwt.ignition_threshold, top_k=cfg.gwt.top_k)
        sp = cfg.social_pomdp
        self.pomdp = SocialPOMDP(
            num_patches=cfg.sensors.num_patches,
            gamma=sp.gamma,
            epistemic_weight=sp.epistemic_weight,
            pragmatic_weight=sp.pragmatic_weight,
            speak_cooldown_sec=sp.speak_cooldown_sec,
            saccade_cooldown_sec=sp.saccade_cooldown_sec,
            idle_busy_threshold_sec=sp.idle_busy_threshold_sec,
            pa_lr=sp.pa_lr,
            c_lr=sp.c_lr,
            latent_epistemic_weight=sp.latent_epistemic_weight,
            intero_pragmatic_weight=sp.intero_pragmatic_weight,
            interrupt_cost_init=sp.interrupt_cost_init,
            interrupt_cost_lr=sp.interrupt_cost_lr,
            latent_gain=sp.latent_gain,
            outcome_value_weight=sp.outcome_value_weight,
            outcome_epistemic_weight=sp.outcome_epistemic_weight,
            concept_ask_weight=sp.concept_ask_weight,
            look_before_speak_enabled=sp.look_before_speak_enabled,
            look_before_speak_min_unknown=sp.look_before_speak_min_unknown,
            look_before_speak_bonus=sp.look_before_speak_bonus,
            look_before_speak_speech_penalty=sp.look_before_speak_speech_penalty,
            interrupt_flow_gain=sp.interrupt_flow_gain,
            interrupt_struggle_relief=sp.interrupt_struggle_relief,
            interrupt_flow_bias=sp.interrupt_flow_bias,
            flow_protect_threshold=sp.flow_protect_threshold,
            struggle_assist_threshold=sp.struggle_assist_threshold,
            interrupt_cost_min=sp.interrupt_cost_min,
            interrupt_cost_max=sp.interrupt_cost_max,
            device=device,
        )
        self.outcome = ActionOutcomeModel(
            belief_dim=wm.belief_dim,
            n_actions=len(SOCIAL_ACTIONS),
            lr=wm.outcome_lr,
            horizon_ticks=wm.outcome_horizon_ticks,
            conf_n0=wm.outcome_conf_n0,
            speech_actions=tuple(SOCIAL_ACTIONS.index(a) for a in SPEECH_ACTS),
            device=device,
            seed=cfg.runtime.seed,
        )
        self.ast = AttentionSchema()
        mc = cfg.memory
        self.memory = HyperdimensionalMemory(
            vis_dim=wm.vis_dim,
            text_dim=wm.text_dim,
            hdc_dim=mc.hdc_dim,
            max_episodes=mc.max_episodes,
            write_novelty_threshold=mc.write_novelty_threshold,
            write_vfe_z_threshold=mc.write_vfe_z_threshold,
            consolidation_merge_sim=mc.consolidation_merge_sim,
            sequence_chain_weight=mc.sequence_chain_weight,
            vision_model=cfg.sensors.vision_model,
            text_model=cfg.sensors.text_model,
            device=device,
            seed=cfg.runtime.seed,
        )
        self.concepts = ConceptMemory(
            num_patches=cfg.sensors.num_patches,
            vis_dim=wm.vis_dim,
            text_dim=wm.text_dim,
            max_concepts=mc.max_concepts,
            prior_same=tuple(mc.concept_prior_same),
            prior_diff=tuple(mc.concept_prior_diff),
            answer_window_sec=mc.concept_answer_window_sec,
            warmup_ticks=mc.concept_warmup_ticks,
            dwell_scale_ticks=mc.concept_dwell_scale_ticks,
            reask_after_sec=mc.concept_reask_after_sec,
        )
        # v4.0 Phase 3: bPC, continuous-time eligibility trace, counterfactual nap, shared-projection HDC causal graph
        bc = cfg.bpc
        self.bpc = BidirectionalPCLayer(
            obs_dim=wm.vis_dim + wm.intero_dim,
            belief_dim=wm.belief_dim,
            hidden_dim=bc.hidden_dim,
            relax_steps=bc.relax_steps,
            relax_lr=bc.relax_lr,
            weight_lr=bc.weight_lr,
            pi_obs=bc.pi_obs,
            pi_belief=bc.pi_belief,
            lambda_lat=bc.lambda_lat,
            device=device,
            seed=cfg.runtime.seed,
        )
        ec = cfg.eligibility
        self.eligibility = ContinuousEligibilityTrace(
            tau_sec=ec.tau_sec,
            eta_3f=ec.eta_3f,
            mod_threshold=ec.mod_threshold,
            trace_clip=ec.trace_clip,
            device=device,
        )
        cfc_cfg = cfg.counterfactual
        self.counterfactual = CounterfactualNapDistiller(
            num_actions=len(SOCIAL_ACTIONS),
            slow_dim=cfg.hierarchical_cfc.slow_dim,
            batch_size=cfc_cfg.batch_size,
            horizon=cfc_cfg.horizon,
            min_samples=cfc_cfg.min_samples,
            min_confidence=cfc_cfg.min_confidence,
            lcb_z=cfc_cfg.lcb_z,
            habit_lr=cfc_cfg.habit_lr,
            device=device,
        )
        cg = cfg.causal_graph
        self.causal_graph = CausalSelfGraph(
            memory_hdc=self.memory,
            max_edges=cg.max_edges,
            max_competence_clusters=cg.max_competence_clusters,
            ema_alpha=cg.ema_alpha,
            seed=cfg.runtime.seed,
        )
        self._prev_cause_hv: torch.Tensor | None = None
        self._prev_action_idx: int = 0
        self.metrics = GrowthMetrics(
            path=cfg.resolve_metrics_path(),
            window_ticks=cfg.runtime.metrics_window_ticks,
            flush_rows=cfg.runtime.metrics_flush_rows,
            flush_interval_sec=cfg.runtime.metrics_flush_interval_sec,
            enabled=metrics_enabled,
        )
        self._intent_parser: UserIntentParser | None = None
        self._speech_planner: SpeechActPlanner | None = None

        # v4.0 Phase 1: Offline Semantic Atlas (CPU-only FP32, 0 MB VRAM) & Spatial Salience Map
        if semantic_atlas is not None:
            self.semantic_atlas: SemanticAtlas | None = semantic_atlas
        elif cfg.sensors.atlas_enabled:
            self.semantic_atlas = SemanticAtlas.load_or_build(
                cache_path=cfg.resolve_atlas_path(),
                text_encoder=self.text_encoder,
                vision_model_name=cfg.sensors.vision_model,
                rank=64,
                ridge_lambda=cfg.sensors.atlas_ridge_lambda,
                allow_disk_write=allow_atlas_write,
                device="cpu",
            )
        else:
            self.semantic_atlas = None

        self.spatial_salience = SpatialSalienceMap(
            num_patches=cfg.sensors.num_patches,
            tau=cfg.sensors.atlas_temperature,
            ior_decay=cfg.sensors.salience_ior_decay,
            ior_beta=cfg.sensors.salience_ior_beta,
            w_pe=cfg.sensors.salience_alpha_pred_err,
            w_sem=cfg.sensors.salience_alpha_goal,
            w_ent=cfg.sensors.salience_alpha_entropy,
            verify_window_ticks=sp.fovea_verify_window_ticks,
        )

        n_p = cfg.sensors.num_patches
        self._last_tick_ts: float | None = None
        self._last_target_patch: int = 0
        self._pending_fovea_patch: int | None = None
        self._last_action_saccaded = False
        self._last_action_spoke = False
        self._last_action_rested = False
        self._last_nap_ts: float = 0.0
        self._last_intero_err: float = 0.01
        self._last_epistemic_global: float = 0.0
        self._last_patch_epistemic = torch.full((n_p,), 1e-4, dtype=torch.float32, device=device)
        self._last_vis_vec = torch.zeros(wm.vis_dim, dtype=torch.float32, device=device)
        self._last_txt_vec = torch.zeros(wm.text_dim, dtype=torch.float32, device=device)
        self._pending_speech: dict[str, Any] | None = None
        self.last_load_info: dict[str, Any] = {}
        self._ep_log_mean: float | None = None  # running stats of log ensemble disagreement (screen uncertainty)
        self._ep_log_var: float = 1.0
        # v4.1 Track 2-1: in-memory short-term dialogue history (max 8 turns = 4 exchanges; never persisted in Schema v6)
        self.recent_dialogue: deque[dict[str, str]] = deque(maxlen=8)

    # ------------------------------------------------------------------ helpers
    def record_dialogue_turn(self, role: str, text: str, act: str = "") -> None:
        """Append a short-term dialogue turn to the in-memory ring buffer (never enters memory_ledger)."""
        clean = (text or "").strip()
        if role not in ("user", "assistant") or not clean:
            return
        self.recent_dialogue.append({"role": role, "text": clean[:280], "act": str(act or "")})
    @property
    def intent_parser(self) -> UserIntentParser:
        if self._intent_parser is None:
            self._intent_parser = UserIntentParser(self.text_encoder.encode)
        return self._intent_parser

    @property
    def speech_planner(self) -> SpeechActPlanner:
        if self._speech_planner is None:
            self._speech_planner = SpeechActPlanner(
                self.text_encoder.encode,
                recall_answer_min_sim=self.cfg.memory.recall_answer_min_sim,
                premise_grounding_threshold=self.cfg.voice.guard_premise_min_sim,
            )
        return self._speech_planner

    def _encode_action_vec(self, action: str, target_patch: int) -> torch.Tensor:
        vec = torch.zeros(self.cfg.world_model.action_dim, dtype=torch.float32, device=self.device)
        vec[SOCIAL_ACTIONS.index(action)] = 1.0
        cols = max(1, self.cfg.sensors.grid_cols)
        rows = max(1, self.cfg.sensors.grid_rows)
        vec[5] = ((target_patch % cols) + 0.5) / cols
        vec[6] = ((target_patch // cols) + 0.5) / rows
        vec[7] = 1.0 if action in FOVEA_ACTS else 0.0  # schedules a foveal zoom
        return vec

    def parse_user_intent(self, text: str, vlm_json: dict[str, Any] | None = None) -> UserIntent:
        return self.intent_parser.parse(text, vlm_json)

    # ------------------------------------------------------------------ language-cortex interface
    def recall_for_question(self, user_message: str) -> tuple[str | None, float]:
        """ASK_MEMORY: HDC text probe proposes candidate episodes, the L0 text encoder re-ranks them against the
        question. Returns (summary, cosine) of the best candidate, or (None, best) when nothing is close enough."""
        q = self.text_encoder.encode(user_message, is_query=True)
        best, best_sim = None, -1.0
        own = (user_message or "").strip()[:60]
        for meta, _hdc in self.memory.search_by_text(q, top_k=20):
            summ = str(meta.get("summary") or "")
            if not summ:
                continue
            # the question itself is written to episodic memory in the same tick, and an earlier "覚えてる？" is a
            # question, not a memory of content: neither may be offered as the answer
            if summ.startswith("[Chat:ASK_MEMORY]") or (own and summ.endswith(own)):
                continue
            sim = float(torch.dot(q, self.text_encoder.encode(summ, is_query=False)).item())
            if sim > best_sim:
                best, best_sim = summ, sim
        if best is None or best_sim < self.cfg.memory.recall_answer_min_sim:
            return None, best_sim
        return best, best_sim

    def grounding_facts(self, t: StepTelemetry, user_message: str | None = None,
                        user_intent: UserIntent | None = None, act: str | None = None,
                        memory_answer: str | None = None) -> list[str]:
        ast = t.ast_report or {}
        belief = max(t.pomdp_belief.items(), key=lambda kv: kv[1])[0] if t.pomdp_belief else "FOCUSED"
        verified = bool(t.fovea_verified or ast.get("fovea_zoomed"))
        facts = [
            f"見ているアプリ: {t.app_name}",
            f"ウィンドウ: {str(t.window_title)[:60]}",
            f"注目している画面の区画: #{t.target_patch}" + ("（拡大確認済み）" if verified else ""),
            f"自分の気分: {MOOD_JA.get(t.mood_label, t.mood_label)}（疲労 {t.fatigue:.0%}、好奇心 {t.curiosity:.0%}）",
            f"ユーザーの様子の推定: {BELIEF_JA.get(belief, belief)}",
            f"予測とのずれ: z={t.vfe_zscore:+.1f}",
        ]
        # v4.1 Track 2-2: rich Japanese grounding facts from v4.0 telemetry (strictly factual)
        if t.gaze_target_label:
            facts.append(
                f"視線の先: 区画#{t.target_patch}（{t.gaze_target_label}）"
                + ("・拡大確認済み" if verified else "")
            )
        if t.flow_score >= 0.55:
            facts.append("作業の空気: 集中没頭(Flow)")
        if t.struggle_score >= 0.55:
            facts.append("作業の空気: 行ったり来たりで苦戦気配(Struggle)")
        if t.viability < 0.45:
            facts.append("自分の体調: 少し疲れがたまっている")
        if t.curiosity >= 0.65:
            facts.append("気持ち: 新しいものに強く興味がわいている")
        if t.bpc_ood_energy >= 0.65:
            facts.append("感覚: いつもと違う珍しい画面パターンを観測中")
        if t.recall_summary and t.top_similarity >= 0.25:
            facts.append(f"似た記憶: {t.recall_summary[:60]}")
        if t.concept_label:
            desc_tail = f"（ユーザーの説明: {t.concept_desc[:50]}）" if t.concept_desc else ""
            facts.append(f"以前教わった画面: 『{t.concept_label}』{desc_tail}")
        elif t.ask_concept or t.unknown_score >= self.cfg.social_pomdp.ask_concept_min_unknown:
            facts.append("初めて見る画面で、まだ何の画面か分からない（予測の不確実性が高い）")
        if t.concept_learned:
            facts.append(f"いま教わった画面の概念: 『{t.concept_learned}』")
        act = act or t.action
        if act in DECISION_FACTS:
            facts.append(DECISION_FACTS[act])
        if act == "REPORT_MEMORY":
            facts.append(f"質問に関係する記憶: {memory_answer[:60]}" if memory_answer
                         else "質問に関係する記憶: 見つからない（覚えていない）")
        elif act == "DECLINE_ACTION" or act == "OFFER_HELP":
            facts.append(CAPABILITY_FACT)
        elif act == "DECLINE_UNKNOWN":
            facts.append(WORLD_FACT)
        elif act == "INTRODUCE_SELF":
            facts.append(SELF_FACT)
        if user_message:
            facts.append(f"ユーザーの発話: {user_message[:80]}")
        if user_intent is not None and user_intent.topic:
            facts.append(f"話題: {user_intent.topic}")
        return facts

    def choose_reply_act(self, user_intent: UserIntent, t: StepTelemetry) -> str:
        if t.concept_learned:
            return "LEARNED_CONCEPT"
        if user_intent.intent == "ASK_SCREEN" or (user_intent.mentions_screen and user_intent.is_question
                                                 and user_intent.intent == "SMALLTALK"):
            return "REPORT_ATTENTION"
        if user_intent.intent == "SMALLTALK" and t.fatigue > 0.72:
            return "SUGGEST_REST"
        return REPLY_ACT_BY_INTENT.get(user_intent.intent, "SMALLTALK")

    def build_speech_intent(
        self,
        t: StepTelemetry,
        user_message: str | None = None,
        user_intent: UserIntent | None = None,
    ) -> dict[str, Any]:
        dominant_belief = max(t.pomdp_belief.items(), key=lambda kv: kv[1])[0] if t.pomdp_belief else "FOCUSED"
        act = t.action
        memory_answer: str | None = None
        recall_summary = t.recall_summary if t.top_similarity >= 0.25 else None
        recall_similarity = t.top_similarity
        is_dialogue = bool(user_message)
        if user_message:
            ui = user_intent or self.parse_user_intent(user_message)
            user_intent = ui
            act = self.choose_reply_act(ui, t)
            if act == "REPORT_MEMORY":
                memory_answer, recall_similarity = self.recall_for_question(user_message)
                recall_summary = memory_answer  # only a memory that matches the question may be claimed

        vc = self.cfg.voice
        if act == "ACK_QUIET":
            max_chars = 60
            max_tokens = 120
        else:
            if vc.max_chars is not None:
                max_chars = int(vc.max_chars)
            else:
                max_chars = int(vc.dialogue_max_chars if is_dialogue else vc.spontaneous_max_chars)
            if vc.max_tokens is not None:
                max_tokens = int(vc.max_tokens)
            else:
                max_tokens = int(vc.dialogue_max_tokens if is_dialogue else vc.spontaneous_max_tokens)

        if act in ("REPORT_MEMORY", "DECLINE_ACTION", "DECLINE_UNKNOWN", "INTRODUCE_SELF", "ACK_QUIET"):
            temperature = float(vc.temp_strict)
        elif act in (
            "SMALLTALK", "EMPATHIZE", "OFFER_INSIGHT", "OFFER_HELP",
            "REPORT_STATE", "REPORT_ATTENTION", "GREET", "THANK",
        ):
            temperature = float(vc.temp_conversational)
        else:
            temperature = 0.45

        intent_dict: dict[str, Any] = {
            "act": act,
            "brain_action": t.action,
            "gwt_winner": t.gwt_winner,
            "gwt_ignited": t.gwt_ignited,
            "pomdp_belief": dominant_belief,
            "ast_self_report": t.ast_report,
            "mood_label": t.mood_label,
            "arousal": t.arousal,
            "curiosity": t.curiosity,
            "fatigue": t.fatigue,
            "stability": t.stability,
            "valence": t.valence,
            "vfe_zscore": t.vfe_zscore,
            "epistemic_val": t.epistemic_map.get(t.action, 0.0),
            "latent_epistemic": t.latent_epistemic.get(t.action, 0.0),
            "recall_summary": recall_summary,
            "recall_similarity": recall_similarity,
            "user_message": user_message,
            "user_intent": user_intent.as_dict() if user_intent is not None else None,
            "app_name": t.app_name,
            "window_title": t.window_title,
            "target_patch": t.target_patch,
            "gaze_target_label": t.gaze_target_label,
            "reason": t.reason,
            "facts": self.grounding_facts(t, user_message, user_intent, act=act, memory_answer=memory_answer),
            "ask_concept": bool(t.ask_concept) and act == "ASK_QUESTION",
            "concept_label": t.concept_label,
            "concept_learned": t.concept_learned,
            "is_dialogue": is_dialogue,
            "max_chars": max_chars,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "recent_dialogue": [dict(turn) for turn in self.recent_dialogue],
        }
        if self.cfg.voice.speech_planner_enabled:
            intent_dict["speech_act_plan"] = self.speech_planner.plan(intent_dict).as_dict()
        return intent_dict

    # ------------------------------------------------------------------ main loop
    def tick(
        self,
        synthetic_image: Image.Image | None = None,
        synthetic_text: str | None = None,
        user_message: str | None = None,
        user_engaged: bool = False,
        user_dismissed: bool = False,
        preference_pe: float = 0.0,
        force_saccade: bool = False,
        force_speak: bool = False,
        user_intent: UserIntent | None = None,
        synthetic_context: DesktopContext | None = None,
        now_ts: float | None = None,
        allow_nap: bool = True,
        force_action: str | None = None,
    ) -> StepTelemetry:
        t0 = time.perf_counter()
        now = time.time() if now_ts is None else float(now_ts)
        dt = self.cfg.runtime.tick_interval_sec if self._last_tick_ts is None else max(0.05, now - self._last_tick_ts)
        self._last_tick_ts = now
        wmc = self.cfg.world_model

        # 1. L0 sensory capture
        if synthetic_image is None:
            periph: PeripheralFrame = self.screen.capture_peripheral()
            periph_img = periph.peripheral_image
            patch_boxes = periph.patch_boxes
            capture_ok = periph.capture_ok
            ctx: DesktopContext = synthetic_context or self.context_sensor.read()
        else:
            periph_img = synthetic_image.resize(
                (self.cfg.sensors.peripheral_size, self.cfg.sensors.peripheral_size),
                Image.Resampling.BILINEAR,
            )
            patch_boxes = []
            capture_ok = True
            ctx = synthetic_context or DesktopContext(
                app_name="SyntheticTest.exe",
                window_title="Synthetic Probe",
                idle_seconds=5.0,
                hour_of_day=12,
                app_switched=False,
            )

        ret_out = self.retina.encode_peripheral(
            periph_img, grid_rows=self.cfg.sensors.grid_rows, grid_cols=self.cfg.sensors.grid_cols
        )
        fovea_img: Image.Image | None = None
        z_fovea: torch.Tensor | None = None
        fovea_patch = self._pending_fovea_patch
        if fovea_patch is not None:
            if synthetic_image is not None:
                fovea_img = periph_img
            elif patch_boxes and 0 <= fovea_patch < len(patch_boxes):
                fovea_img = self.screen.capture_fovea(patch_boxes[fovea_patch])
            if fovea_img is not None:
                z_fovea = self.retina.encode_fovea(fovea_img)
        fovea_used = z_fovea is not None

        ctx_text = user_message or synthetic_text or f"{ctx.app_name} | {ctx.window_title}"
        z_txt = self.text_encoder.encode(ctx_text, is_query=bool(user_message))

        # Taught concepts: an explanation right after a concept question is bound to that screen
        concept_learned = ""
        if user_message and self.concepts.answer_pending(now):
            ui_c = user_intent or self.parse_user_intent(user_message)
            if ui_c.intent not in NOT_AN_EXPLANATION and not (ui_c.is_question and ui_c.intent.startswith("ASK")):
                learned = self.concepts.learn(
                    self.text_encoder.encode(user_message, is_query=False), user_message,
                    label=user_message, now=now,
                )
                concept_learned = str(learned["label"]) if learned else ""
            else:
                self.concepts.cancel_question()  # the user declined or talked about something else
        elif user_message:
            self.concepts.cancel_question()
        self.concepts.observe_pair(ret_out.z_patches, ctx.app_name, ctx.window_title)
        visits = self.concepts.visit(ret_out.z_patches, now)
        readiness = self.concepts.readiness(visits, now)
        concept, concept_sim = self.concepts.match(ret_out.z_patches)
        concept_conf = self.concepts.confidence(concept_sim) if concept is not None else 0.0
        if concept is not None:
            self.concepts.mark_seen(concept, now)

        # 2. L1 perceive: score o_t against the forecast committed at t-1
        per = self.world_model.perceive(
            ret_out.z_global, ret_out.z_patches, z_txt, z_fovea=z_fovea,
            target_patch=(fovea_patch if fovea_patch is not None else 0),
        )
        self._last_vis_vec = per.z_vis_fused.detach()
        self._last_txt_vec = z_txt.detach()

        # 2b. Active Semantic Foveation: Fovea KL gain, IOR update, concept confidence update, and 12-patch salience
        fovea_kl_gain = 0.0
        if fovea_used and fovea_patch is not None and z_fovea is not None:
            fovea_kl_gain = self.spatial_salience.compute_fovea_kl(
                ret_out.z_patches[fovea_patch], z_fovea, atlas=self.semantic_atlas
            )
            self.spatial_salience.update_ior(visited_patch=fovea_patch)
            if concept is not None:
                concept_conf = self.concepts.update_confidence_from_fovea(concept, fovea_kl_gain, concept_conf)
        else:
            self.spatial_salience.update_ior(visited_patch=None)
        goal_vec = (
            self.semantic_atlas.project_text(z_txt)
            if (user_message and self.semantic_atlas is not None and self.semantic_atlas.active)
            else None
        )
        sal_res = self.spatial_salience.compute(
            ret_out.z_patches,
            per.patch_pred_errors,
            atlas=self.semantic_atlas,
            goal_vec=goal_vec,
        )
        verify_target = fovea_patch if (fovea_used and fovea_patch is not None) else sal_res.top_patch
        fovea_verified = self.spatial_salience.is_fovea_verified(verify_target)

        # 3. Torchhd episodic recall (drift-free L0 keys)
        mood_before = self.homeostasis.as_tensor()
        recall = self.memory.query(
            z_vis=per.z_vis_fused, z_txt=z_txt, app_name=ctx.app_name, hour=ctx.hour_of_day, mood_vec=mood_before
        )

        # 4. Third-factor neuromodulation
        nm_state = self.neuromod.compute(
            vfe_z=per.vfe_zscore,
            novelty=recall.novelty,
            epistemic_uncertainty=self._last_epistemic_global * (1.0 - 0.6 * concept_conf),
            fovea_used=fovea_used,
            preference_pe=preference_pe,
        )

        # 5. Predictive interoception: L1 forecast (prior) x prediction-error evidence.
        #    The interoceptive error of the previous transition is used (it needs the state it scores).
        h_state = self.homeostasis.step(
            vfe_z=per.vfe_zscore,
            extero_err=per.extero_err,
            intero_pred_err=self._last_intero_err,
            epistemic_avail=self._last_epistemic_global * (1.0 - 0.6 * concept_conf),
            novelty=recall.novelty,
            idle_sec=ctx.idle_seconds,
            saccaded=self._last_action_saccaded,
            spoke=self._last_action_spoke,
            rested=self._last_action_rested,
            user_engaged=user_engaged,
            dt=dt,
            prior_mean=per.intero_prior_mean,
            prior_var=per.intero_prior_var,
            da=nm_state.da,
        )

        # 6. L1 online learning of the transition (o_{t-1}, a_{t-1}) -> o_t
        intero_err, online_loss = self.world_model.learn_transition(
            self.homeostasis.as_tensor(),
            dt,
            plasticity_gain=nm_state.plasticity_gain,
            salience_hint=(2.0 if user_message else 1.0),
            vfe_z=per.vfe_zscore,
            learn=True,
        )
        self._last_intero_err = intero_err

        # 6a. v4.0 Phase 2: Fast-Slow H-JEPA (Slow CfC + event-boundary gate + Flow/Struggle + 30-tick pred)
        h_out = self.hierarchical_cfc.step(
            b_fast=self.world_model.last_belief,
            dt=dt,
            vfe_z=per.vfe_zscore,
            app_switched=ctx.app_switched,
            idle_seconds=ctx.idle_seconds,
            plasticity_gain=nm_state.plasticity_gain,
            learn=True,
        )

        # 6b. L1.5: close outcome records whose mid-term consequence is now observable, and learn from them
        self.outcome.observe(
            now, valence=h_state.valence, fatigue=h_state.fatigue, err=per.extero_err,
            engaged=bool(user_message) and not user_dismissed, dismissed=user_dismissed,
        )

        # 7. L1 dream: horizon-H latent rollouts for every communicative act
        target_patch = self.pomdp.select_target_patch(
            self._last_patch_epistemic,
            per.patch_pred_errors,
            salience_map=sal_res.salience_map,
            ior_map=sal_res.ior_map,
        )
        action_vecs = torch.stack([self._encode_action_vec(a, target_patch) for a in SOCIAL_ACTIONS], dim=0)
        dream = self.world_model.dream(
            action_vecs, horizon=wmc.dream_horizon, policy=wmc.dream_policy, quiet_vec=action_vecs[0]
        )
        homeo_vals = self.homeostasis.homeostatic_value(dream.intero_traj_mean)
        dream_ep = {a: float(dream.epistemic[i].item()) for i, a in enumerate(SOCIAL_ACTIONS)}
        dream_homeo = {a: float(homeo_vals[i].item()) for i, a in enumerate(SOCIAL_ACTIONS)}
        dream_table = {
            a: {
                "epistemic": dream_ep[a],
                "homeo": dream_homeo[a],
                "vis_change": float(dream.vis_change[i].item()),
                "fatigue_pred": float(dream.intero_final[i, 2].item()),
                "arousal_pred": float(dream.intero_final[i, 0].item()),
            }
            for i, a in enumerate(SOCIAL_ACTIONS)
        }

        # 7b. Screen uncertainty: ensemble disagreement (running z of its log) x episodic novelty,
        #     discounted by a matching taught concept
        ep_now = max(1e-12, dream_ep["STAY_QUIET"])
        lg = math.log(ep_now)
        if self._ep_log_mean is None:
            self._ep_log_mean, ep_z = lg, 0.0
        else:
            ep_z = (lg - self._ep_log_mean) / math.sqrt(max(self._ep_log_var, 1e-4))
            d = lg - self._ep_log_mean
            self._ep_log_mean += 0.05 * d
            self._ep_log_var = 0.95 * self._ep_log_var + 0.05 * d * d
        visual_novelty = 1.0 / max(1, visits)
        unc_raw = 0.4 / (1.0 + math.exp(-1.5 * (ep_z - 0.5))) + 0.6 * visual_novelty
        unknown = unc_raw * (1.0 - concept_conf)
        sp = self.cfg.social_pomdp
        ctx_feat = torch.tensor([
            1.0 if ctx.idle_seconds < sp.idle_busy_threshold_sec else 0.0,
            max(-2.0, min(4.0, per.vfe_zscore)) / 4.0,
            float(recall.novelty), float(unknown), float(h_state.fatigue), float(h_state.valence),
            float(h_state.arousal), float(concept_conf),
        ], dtype=torch.float32)
        belief_now = self.world_model.last_belief
        o_pred = self.outcome.predict(belief_now, ctx_feat)
        u_vals = utility(o_pred["mean"], float(self.pomdp.C[2]), float(self.pomdp.C[3]),
                         sp.outcome_w_valence, sp.outcome_w_fatigue, sp.outcome_w_info)
        conf = o_pred["confidence"]
        dis = o_pred["disagreement"]
        dis_rel = torch.clamp(dis / dis.mean().clamp(min=1e-9) - 1.0, -1.0, 1.0)
        outcome_value = {a: float(min(conf[i], conf[0]) * (u_vals[i] - u_vals[0])) for i, a in enumerate(SOCIAL_ACTIONS)}
        outcome_ep = {a: float(dis_rel[i]) for i, a in enumerate(SOCIAL_ACTIONS)}
        outcome_conf = {a: float(conf[i]) for i, a in enumerate(SOCIAL_ACTIONS)}
        wm_conf = self.world_model.step_count / (self.world_model.step_count + self.cfg.world_model.dream_conf_n0)
        # Asking only resolves the screen if the user answers: P(answer) = learned engaged rate for ASK,
        # blended with a prior that a busy user rarely answers while the outcome model is still inexperienced
        ask_i = SOCIAL_ACTIONS.index("ASK_QUESTION")
        p_prior = 0.2 if ctx_feat[0] > 0.5 else 0.8
        p_answer = float(conf[ask_i]) * float(o_pred["mean"][ask_i, 0]) + (1.0 - float(conf[ask_i])) * p_prior
        # v3.5: a question is only worth it for a screen that will be seen again, once the memory has warmed up
        concept_ep = unknown * p_answer * readiness

        # 7c. Adaptive thinking depth: a surprising moment (prediction error or ensemble disagreement far above
        #     their running level) buys deeper deliberation; ordinary ticks stay one-step
        surprise = max(float(per.vfe_zscore), float(ep_z))
        max_depth = 1
        if surprise >= wmc.think_z_on:
            max_depth = min(int(wmc.think_max_depth), 1 + int(math.ceil((surprise - wmc.think_z_on + 1e-9) / wmc.think_z_step)))
        deep_ms = [0.0]
        self.hierarchical_cfc.reset_ctm_sync()
        imagined_beliefs: dict[int, torch.Tensor] = {
            1: (
                dream.final_belief.mean(dim=0)
                if dream.final_belief is not None
                else self.world_model.last_belief
            )
        }

        def _deliberate(d: int) -> tuple[dict[str, float], dict[str, float]]:
            t_d = time.perf_counter()
            dd = self.world_model.dream_deep(action_vecs, horizon=wmc.dream_horizon * d, policy=wmc.dream_policy,
                                             quiet_vec=action_vecs[0])
            if dd.final_belief is not None:
                imagined_beliefs[d] = dd.final_belief.mean(dim=0)
            hv = self.homeostasis.homeostatic_value(dd.intero_traj_mean)
            deep_ms[0] += (time.perf_counter() - t_d) * 1000.0
            return ({a: float(dd.epistemic[i].item()) for i, a in enumerate(SOCIAL_ACTIONS)},
                    {a: float(hv[i].item()) for i, a in enumerate(SOCIAL_ACTIONS)})

        def _ctm_sync_fn(d: int) -> float:
            b_img = imagined_beliefs.get(d, self.world_model.last_belief)
            return self.hierarchical_cfc.step_ctm_sync(d, b_img)

        # 8. L2 Social POMDP: exact EFE + normalised dream + outcome value + concept question value + Flow/Struggle + CTM
        obs_idx = self.pomdp.classify_observation(
            vfe_z=per.vfe_zscore, idle_seconds=ctx.idle_seconds,
            user_engaged=user_engaged, user_dismissed=user_dismissed,
        )
        if preference_pe != 0.0:
            self.pomdp.update_preference_from_feedback(obs_idx, nm_state.da)

        # Feedback on the last autonomous utterance (habit priors learn from it)
        speech_feedback = self._update_speech_feedback(now, user_message, user_dismissed)

        decision = self.pomdp.step(
            obs_idx=obs_idx,
            patch_epistemic=self._last_patch_epistemic,
            patch_errors=per.patch_pred_errors,
            vfe_z=per.vfe_zscore,
            idle_seconds=ctx.idle_seconds,
            now_ts=now,
            plasticity_gain=nm_state.plasticity_gain,
            learn=True,
            dream_epistemic=dream_ep,
            dream_homeo=dream_homeo,
            wm_confidence=wm_conf,
            outcome_value=outcome_value,
            outcome_epistemic=outcome_ep,
            concept_epistemic=concept_ep,
            deliberate=_deliberate if max_depth > 1 else None,
            max_depth=max_depth,
            halt_margin=wmc.think_halt_margin,
            salience_map=sal_res.salience_map,
            ior_map=sal_res.ior_map,
            fovea_verified=fovea_verified,
            screen_uncertainty=unknown,
            flow_score=h_out.flow_score,
            struggle_score=h_out.struggle_score,
            ctm_sync_fn=_ctm_sync_fn,
            rho_halt=self.cfg.hierarchical_cfc.rho_halt,
        )
        forced: str | None = None
        if force_action in SOCIAL_ACTIONS:
            decision.action = str(force_action)
            decision.reason = f"Externally chosen act {force_action}"
            if force_action in SPEECH_ACTS:
                self.pomdp.last_speak_time = now
            if force_action in FOVEA_ACTS:
                self.pomdp.last_saccade_time = now
            forced = "action"
        elif force_speak:
            decision.action = "OFFER_INSIGHT"
            decision.reason = "Manual speech request from user"
            self.pomdp.last_speak_time = now
            self.pomdp.last_saccade_time = now
            forced = "speak"
        elif force_saccade:
            decision.action = "SACCADE_ZOOM"
            decision.reason = f"Manual gaze scan on patch #{decision.target_patch}"
            self.pomdp.last_saccade_time = now
            forced = "saccade"
        if forced:
            self.pomdp.override_action(decision.action)

        if decision.action in SPEECH_ACTS and not user_message and not forced:
            if self._pending_speech is not None:
                speech_feedback = self._resolve_speech("ignored", now) or speech_feedback
            if ctx.idle_seconds < 60.0:  # nobody to react when the user is away
                self._pending_speech = {"ts": now, "act": decision.action, "was_busy": decision.user_busy}

        ask_concept = False
        if (decision.action == "ASK_QUESTION" and not user_message
                and unknown >= sp.ask_concept_min_unknown and concept is None
                and readiness >= sp.ask_concept_min_readiness):
            self.concepts.expect_answer(ret_out.z_patches, ctx.app_name, now)
            self.concepts.mark_asked(now)
            ask_concept = True
        elif decision.action == "ASK_QUESTION" and not user_message:
            self.concepts.cancel_question()
        if not user_message:  # chat ticks are driven by the user, not by the agent's own act
            self.outcome.open(belief_now, ctx_feat, SOCIAL_ACTIONS.index(decision.action), now,
                              valence=h_state.valence, fatigue=h_state.fatigue, err=per.extero_err,
                              window_sec=self.cfg.runtime.speech_feedback_window_sec)

        # 9. L1 commit: advance beliefs with the executed act and forecast o_{t+1}
        com = self.world_model.commit(self._encode_action_vec(decision.action, decision.target_patch))
        self._last_patch_epistemic = com.patch_epistemic.detach()
        self._last_epistemic_global = com.epistemic_global

        if decision.action in FOVEA_ACTS:
            self._pending_fovea_patch = decision.target_patch
            self._last_action_saccaded = True
            if fovea_img is None and patch_boxes and 0 <= decision.target_patch < len(patch_boxes):
                fovea_img = self.screen.capture_fovea(patch_boxes[decision.target_patch])
        else:
            self._pending_fovea_patch = None
            self._last_action_saccaded = False
        self._last_action_spoke = decision.action in SPEECH_ACTS
        self._last_target_patch = decision.target_patch

        # 9b. v4.0 Phase 3: Existential viability coupling, bPC OOD/imputation, 3-factor eligibility, HDC causal graph
        self.world_model.set_viability_noise(h_state.l1_thermal_noise_std)
        bpc_ood_energy = 0.0
        bpc_imputed = False
        elig_dw_max = 0.0
        o_bpc = torch.cat([per.z_vis_fused.detach(), self.homeostasis.as_tensor().to(device=per.z_vis_fused.device)], dim=0)
        if self.cfg.bpc.enabled:
            if not capture_ok:
                _ = self.bpc.impute_sensory(com.belief)
                bpc_imputed = True
            bpc_ood_energy, x1_bpc = self.bpc.score_ood(o_bpc, com.belief)
            if self.cfg.eligibility.enabled:
                self.eligibility.decay(dt)
                self.eligibility.accumulate("bpc.W_bu", torch.tanh(x1_bpc), com.belief)
                mod_m = self.eligibility.compute_modulator(da=nm_state.da, valence=h_state.valence)
                elig_res = self.eligibility.apply_modulator({"bpc.W_bu": self.bpc.W_bu}, mod_m)
                elig_dw_max = elig_res.max_abs_dw

        comp_score = 0.5
        if self.cfg.causal_graph.enabled:
            comp_score = self.causal_graph.competence.update_prediction_error(ctx.app_name, per.vis_pred_err)
            if speech_feedback == "accepted":
                comp_score = self.causal_graph.competence.record_intervention(ctx.app_name, True)
            elif speech_feedback == "dismissed":
                comp_score = self.causal_graph.competence.record_intervention(ctx.app_name, False)
            cur_vis_hv = self.causal_graph.encode_visual(per.z_vis_fused)
            if self._prev_cause_hv is not None:
                self.causal_graph.add_causal_edge(
                    cause_hv=self._prev_cause_hv,
                    action_idx=self._prev_action_idx,
                    effect_hv=cur_vis_hv,
                    strength=max(0.1, 1.0 + max(0.0, per.vfe_zscore) * 0.25),
                    meta={"app": ctx.app_name, "action": SOCIAL_ACTIONS[self._prev_action_idx]},
                )
            self._prev_cause_hv = cur_vis_hv
            self._prev_action_idx = SOCIAL_ACTIONS.index(decision.action)

        if self.cfg.counterfactual.enabled:
            act_idx = SOCIAL_ACTIONS.index(decision.action)
            realized_val = float(h_state.valence) - 0.5 * float(h_state.fatigue) - 0.25 * float(per.extero_err)
            regret_val = max(0.0, float(per.vfe_zscore) * 0.5 - float(h_state.valence))
            self.counterfactual.record_outcome(
                b_slow=h_out.b_slow,
                action_idx=act_idx,
                realized_value=realized_val,
                regret=regret_val,
                surprise=max(0.0, float(surprise)),
            )

        # 10. GWT competition & ignition (viability-coupled + self-competence hint)
        speak_drive = sum(decision.q_pi.get(a, 0.0) for a in SPEECH_ACTS)
        latent_max = max(decision.latent_epistemic.values()) if decision.latent_epistemic else 0.0
        gwt_out = self.gwt.compete(
            vfe_z=per.vfe_zscore,
            fovea_used=fovea_used,
            user_message_active=bool(user_message),
            fatigue=h_state.fatigue,
            intero_err=intero_err,
            recall_sim=recall.top_similarity,
            novelty=recall.novelty,
            app_switched=ctx.app_switched,
            dream_epistemic=0.1 * latent_max,
            speak_drive=speak_drive,
            viability=h_state.viability,
            competence_hint=comp_score,
        )

        # 11. Attention schema
        self.ast.update(
            patch_idx=decision.target_patch,
            gwt_winner=gwt_out.winner,
            surprise_reason=decision.reason,
            fovea_used=fovea_used,
            app_name=ctx.app_name,
            window_title=ctx.window_title,
            known_concept=str(concept["label"]) if concept is not None else "",
            screen_uncertainty=unknown,
        )

        # 12. Episodic memory write (gated by novelty / surprise / neuromodulation)
        mem_summary = None
        if user_message:
            tag = user_intent.intent if user_intent is not None else "CHAT"
            mem_summary = f"[Chat:{tag}] {user_message[:60]}"
        mem_written = self.memory.maybe_remember(
            recall=recall,
            app_name=ctx.app_name,
            window_title=ctx.window_title,
            mood_label=h_state.mood_label,
            vfe_z=per.vfe_zscore,
            app_switched=ctx.app_switched,
            plasticity_gain=nm_state.plasticity_gain,
            spoke=bool(user_message),
            summary=mem_summary,
        )

        # 13. Idle nap consolidation
        napped = False
        nap_stats: dict[str, Any] | None = None
        if (
            allow_nap
            and synthetic_image is None
            and ctx.idle_seconds >= wmc.nap_idle_trigger_sec
            and len(self.world_model.ring_buffer) >= wmc.nap_batch_size
            and (now - self._last_nap_ts) >= 90.0
        ):
            nap_stats = self._run_nap(trigger="idle", now=now)
            napped = True
        self._last_action_rested = napped

        alloc_mb, peak_mb, _ = get_vram_stats_mb(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        recall_summary = str(recall.top_episode["summary"]) if recall.top_episode else None
        shapes = {
            "z_vis": tuple(per.z_vis_fused.shape),
            "z_patches": tuple(per.z_patches_fused.shape),
            "z_txt": tuple(z_txt.shape),
            "belief": tuple(com.belief.shape),
            "cfc_hx": tuple(self.world_model.hx.shape) if self.world_model.hx is not None else (0,),
            "dream_actions": tuple(action_vecs.shape),
            "episodes_hv": tuple(self.memory.episodes_hv.shape),
        }

        tel = StepTelemetry(
            timestamp=now,
            dt=dt,
            app_name=ctx.app_name,
            window_title=ctx.window_title,
            idle_seconds=ctx.idle_seconds,
            app_switched=ctx.app_switched,
            vis_pred_err=per.vis_pred_err,
            intero_pred_err=intero_err,
            total_pred_err=per.extero_err + 0.5 * intero_err,
            vfe_zscore=per.vfe_zscore,
            epistemic_global=com.epistemic_global,
            dream_epistemic=dream_ep[decision.action],
            online_loss=online_loss,
            min_std_b=self.world_model.last_min_std_b,
            ring_buffer_size=len(self.world_model.ring_buffer),
            nap_count=self.world_model.nap_count,
            patch_errors=[float(x) for x in per.patch_pred_errors.detach().cpu().tolist()],
            patch_epistemic=[float(x) for x in com.patch_epistemic.detach().cpu().tolist()],
            grid_cols=self.cfg.sensors.grid_cols,
            grid_rows=self.cfg.sensors.grid_rows,
            patch_boxes=patch_boxes,
            arousal=h_state.arousal,
            curiosity=h_state.curiosity,
            fatigue=h_state.fatigue,
            stability=h_state.stability,
            mood_label=h_state.mood_label,
            cfc_hidden_norm=com.cfc_hidden_norm,
            ne=nm_state.ne,
            ach=nm_state.ach,
            da=nm_state.da,
            plasticity_gain=nm_state.plasticity_gain,
            gwt_winner=gwt_out.winner,
            gwt_ignited=gwt_out.ignited,
            gwt_tags=gwt_out.summary_tags,
            pomdp_belief=decision.qs,
            pomdp_obs=decision.obs_label,
            pomdp_vfe=decision.vfe,
            action=decision.action,
            target_patch=decision.target_patch,
            q_pi=decision.q_pi,
            efe=decision.efe,
            epistemic_map=decision.epistemic_map,
            pragmatic_map=decision.pragmatic_map,
            reason=decision.reason,
            ast_report=self.ast.self_report(),
            novelty=recall.novelty,
            top_similarity=recall.top_similarity,
            recall_summary=recall_summary,
            memory_count=int(self.memory.episodes_hv.shape[0]),
            memory_written=mem_written,
            latency_ms=latency_ms,
            vram_alloc_mb=alloc_mb,
            vram_peak_mb=peak_mb,
            fovea_image=fovea_img,
            peripheral_image=periph_img,
            shapes=shapes,
            capture_ok=capture_ok,
            fovea_used=fovea_used,
            extero_err=per.extero_err,
            valence=h_state.valence,
            prior_weight=h_state.prior_weight,
            intero_evidence=h_state.evidence,
            dream_horizon=dream.horizon,
            dream_table=dream_table,
            latent_epistemic=decision.latent_epistemic,
            homeo_value=decision.homeo_value,
            habit_prior=decision.habit_prior,
            user_busy=decision.user_busy,
            speech_cost=self.pomdp.speech_cost,
            interrupt_cost=self.pomdp.interrupt_cost,
            napped=napped,
            nap_stats=nap_stats,
            user_intent=user_intent.as_dict() if user_intent is not None else None,
            speech_feedback=speech_feedback,
            forced=forced,
            uncertainty_raw=unc_raw,
            unknown_score=unknown,
            concept_label=str(concept["label"]) if concept is not None else "",
            concept_desc=str(concept.get("description", "")) if concept is not None else "",
            concept_sim=concept_sim,
            concept_conf=concept_conf,
            ask_concept=ask_concept,
            concept_learned=concept_learned,
            outcome_value=outcome_value,
            outcome_conf=outcome_conf,
            wm_confidence=wm_conf,
            concept_readiness=readiness,
            concept_threshold=self.concepts.match_threshold,
            surprise=surprise,
            think_depth=decision.think_depth,
            think_trace=decision.think_trace,
            think_ms=deep_ms[0],
            salience_map=[float(x) for x in sal_res.salience_map.detach().cpu().tolist()],
            ior_map=[float(x) for x in sal_res.ior_map.detach().cpu().tolist()],
            gaze_target_label=(
                self.semantic_atlas.patch_label(ret_out.z_patches[decision.target_patch])[0]
                if (self.semantic_atlas is not None and self.semantic_atlas.active)
                else f"区画#{decision.target_patch}"
            ),
            fovea_kl_gain=fovea_kl_gain,
            fovea_verified=fovea_verified,
            atlas_active=bool(self.semantic_atlas is not None and self.semantic_atlas.active),
            g_event=h_out.g_event,
            rho_sync=decision.rho_sync,
            halted_by_sync=decision.halted_by_sync,
            flow_score=h_out.flow_score,
            struggle_score=h_out.struggle_score,
            effective_interrupt_cost=decision.effective_interrupt_cost,
            slow_min_std=h_out.health.slow_min_std,
            slow_eff_rank=h_out.health.slow_eff_rank,
            slow_rollback_count=h_out.health.rollback_count,
            long_pred_mse=h_out.long_horizon.long_mse_slow_cond,
            long_pred_gain=h_out.long_horizon.long_mse_gain_ratio,
            cfc_grad_norm=self.world_model.last_cfc_grad_norm,
            bpc_ood_energy=bpc_ood_energy,
            bpc_imputed=bpc_imputed,
            viability=h_state.viability,
            gwt_phi_proxy=gwt_out.phi_proxy,
            elig_dw_max=elig_dw_max,
            causal_edge_count=self.causal_graph.edge_count,
            self_competence=comp_score,
        )
        self.metrics.observe_tick(tel)
        return tel

    # ------------------------------------------------------------------ social feedback
    def _resolve_speech(self, outcome: str, now: float) -> str | None:
        p = self._pending_speech
        self._pending_speech = None
        if p is None:
            return None
        self.pomdp.update_habits(outcome, bool(p["was_busy"]))
        self.metrics.log_event(
            "speech",
            ts=now,
            act=p["act"],
            outcome=outcome,
            was_busy=bool(p["was_busy"]),
            latency_sec=round(now - float(p["ts"]), 1),
            speech_cost=self.pomdp.speech_cost,
            interrupt_cost=self.pomdp.interrupt_cost,
        )
        return outcome

    def _update_speech_feedback(self, now: float, user_message: str | None, user_dismissed: bool) -> str | None:
        p = self._pending_speech
        if p is None:
            return None
        if user_message:
            return self._resolve_speech("dismissed" if user_dismissed else "accepted", now)
        if now - float(p["ts"]) >= self.cfg.runtime.speech_feedback_window_sec:
            return self._resolve_speech("ignored", now)
        return None

    def process_user_message(
        self,
        user_text: str,
        vlm_intent_json: dict[str, Any] | None = None,
        now_ts: float | None = None,
        synthetic_image: Image.Image | None = None,
        synthetic_context: DesktopContext | None = None,
    ) -> tuple[StepTelemetry, dict[str, Any], UserIntent]:
        """Event-driven tick for a chat message: comprehension -> brain update -> SpeechIntent."""
        clean = (user_text or "").strip()
        ui = self.parse_user_intent(clean, vlm_intent_json)
        dismissed = ui.intent == "REQUEST_QUIET"
        pref_pe = -0.95 if dismissed else max(0.2, min(0.95, 0.6 + 0.35 * ui.valence))
        tel = self.tick(
            synthetic_image=synthetic_image,
            user_message=clean,
            user_engaged=not dismissed,
            user_dismissed=dismissed,
            preference_pe=pref_pe,
            user_intent=ui,
            synthetic_context=synthetic_context,
            now_ts=now_ts,
        )
        intent = self.build_speech_intent(tel, user_message=clean, user_intent=ui)
        self.record_dialogue_turn("user", clean, act=str(intent.get("act", "")))
        return tel, intent, ui

    @torch.no_grad()
    def record_spoken_utterance(self, t: StepTelemetry, utterance: str, act: str | None = None) -> None:
        self.record_dialogue_turn("assistant", utterance, act=act or t.action)
        mood_vec = torch.tensor([t.arousal, t.curiosity, t.fatigue, t.stability], dtype=torch.float32)
        hv = self.memory.encode_episode(
            self._last_vis_vec,
            self.text_encoder.encode(utterance, is_query=False),
            t.app_name,
            time.localtime(t.timestamp).tm_hour,
            mood_vec,
        )
        self.memory.write_episode(
            hv=hv,
            app_name=t.app_name,
            window_title=t.window_title,
            mood_label=t.mood_label,
            vfe_z=t.vfe_zscore,
            summary=f"[Say:{t.action}] {utterance[:60]}",
            salience=2.0,
        )

    # ------------------------------------------------------------------ consolidation / metrics
    def _run_nap(self, trigger: str, now: float | None = None, mode: str | None = None) -> dict[str, Any]:
        wmc = self.cfg.world_model
        stats = self.world_model.consolidate_nap(
            steps=wmc.nap_steps,
            batch_size=wmc.nap_batch_size,
            mode=mode or wmc.nap_mode,
            bpc_layer=self.bpc if self.cfg.bpc.enabled else None,
        )
        stats["outcome_loss"] = self.outcome.replay_consolidate(steps=8)
        if self.cfg.counterfactual.enabled:
            cf_rep = self.counterfactual.consolidate()
            stats["cf_accepted"] = int(cf_rep.accepted)
            stats["cf_masked_out"] = int(cf_rep.masked_out)
            stats["cf_habit_shift"] = float(cf_rep.habit_shift_l1)
        ts = time.time() if now is None else now
        self._last_nap_ts = ts
        if int(stats.get("steps", 0)) > 0:
            self.metrics.log_event(
                "nap",
                ts=ts,
                trigger=trigger,
                mode=str(stats["mode"]),
                loss_before=float(stats["loss_before"]),
                loss_after=float(stats["loss_after"]),
                min_std_b=float(stats["min_std_b"]),
                buffer_size=int(stats["buffer_size"]),
                nap_count=self.world_model.nap_count,
                guard=str(stats.get("guard", "none")),
                diversity=round(float(stats.get("diversity", 0.0)), 3),
            )
        return dict(stats)

    def flush_metrics(self, close_window: bool = False) -> int:
        return self.metrics.flush(close_window=close_window)

    def run_nap_and_memory_consolidation(self, trigger: str = "manual", mode: str | None = None) -> dict[str, Any]:
        nap_stats = self._run_nap(trigger=trigger, mode=mode)
        mem_stats = self.memory.consolidate_sleep()
        return {"nap": nap_stats, "memory": mem_stats}

    # ------------------------------------------------------------------ persistence (schema v6)
    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "saved_at": time.time(),
            "world_model": self.world_model.export_state(),
            "hierarchical": self.hierarchical_cfc.export_state(),
            "homeostasis": self.homeostasis.state_dict(),
            "memory": self.memory.state_dict(),
            "pomdp": self.pomdp.state_dict(),
            "outcome": self.outcome.state_dict(),
            "concepts": self.concepts.state_dict(),
            "bpc": self.bpc.state_dict(),
            "eligibility": self.eligibility.state_dict(),
            "counterfactual": self.counterfactual.state_dict(),
            "causal_graph": self.causal_graph.state_dict(),
            "dims": self._payload_dims(),
            "encoders": self._payload_encoders(),
        }

    def save_checkpoint(self, path: str | Path | None = None, run_sleep_replay: bool = False) -> dict[str, Any]:
        consol_info: dict[str, Any] = {}
        if run_sleep_replay:
            consol_info = self.run_nap_and_memory_consolidation(trigger="sleep")
        self.flush_metrics(close_window=True)

        target = Path(path) if path is not None else self.cfg.resolve_state_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".tmp")
        torch.save(self._payload(), tmp_path)

        # Rotate backup generations by rename (no extra copy written to the SSD)
        n_gen = int(self.cfg.runtime.max_backup_generations)
        if target.exists() and n_gen >= 1:
            for gen_idx in range(n_gen, 1, -1):
                src = target.with_suffix(f".pt.bak{gen_idx - 1}")
                if src.exists():
                    os.replace(src, target.with_suffix(f".pt.bak{gen_idx}"))
            os.replace(target, target.with_suffix(".pt.bak1"))
        os.replace(tmp_path, target)
        return {
            "saved_path": str(target),
            "bytes": target.stat().st_size,
            "memory_count": int(self.memory.episodes_hv.shape[0]),
            "consolidation": consol_info,
        }

    @staticmethod
    def _load_payload(target: Path) -> Any:
        """weights_only load; v2.0 files may contain torchhd MAPTensor, allow-listed explicitly."""
        try:
            from torchhd.tensors.map import MAPTensor

            guard = torch.serialization.safe_globals([MAPTensor])
        except Exception:  # pragma: no cover - torchhd layout changed
            guard = contextlib.nullcontext()
        with guard:
            return torch.load(target, map_location="cpu", weights_only=True)

    def _snapshot(self) -> dict[str, Any]:
        return {
            "world_model": self.world_model.export_state(),
            "hierarchical": self.hierarchical_cfc.export_state(),
            "homeostasis": self.homeostasis.state_dict(),
            "memory": self.memory.state_dict(),
            "pomdp": self.pomdp.state_dict(),
            "outcome": self.outcome.state_dict(),
            "concepts": self.concepts.state_dict(),
            "bpc": self.bpc.state_dict(),
            "eligibility": self.eligibility.state_dict(),
            "counterfactual": self.counterfactual.state_dict(),
            "causal_graph": self.causal_graph.state_dict(),
        }

    def _restore(self, snap: dict[str, Any]) -> None:
        self.world_model.import_state(snap["world_model"])
        self.hierarchical_cfc.import_state(snap["hierarchical"])
        self.homeostasis.load_state_dict(snap["homeostasis"])
        self.memory.load_state_dict(snap["memory"])
        self.pomdp.load_state_dict(snap["pomdp"])
        self.outcome.load_state_dict(snap["outcome"])
        self.concepts.load_state_dict(snap["concepts"])
        self.bpc.load_state_dict(snap.get("bpc", {}))
        self.eligibility.load_state_dict(snap.get("eligibility", {}))
        self.counterfactual.load_state_dict(snap.get("counterfactual", {}))
        self.causal_graph.load_state_dict(snap.get("causal_graph", {}))

    def _reject(
        self,
        target: Path,
        warning: str,
        archive: bool,
        detected_version: int | str = "unknown",
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "loaded": False,
            "sleep_hours": 0.0,
            "archived_legacy": None,
            "quarantined_path": None,
            "warning": warning,
        }
        if archive:
            q_dir = target.parent / "quarantine"
            q_dir.mkdir(parents=True, exist_ok=True)
            ver_tag = str(detected_version) if detected_version not in (None, "") else "unknown"
            ts = int(time.time())
            candidate = q_dir / f"{target.stem}_v{ver_tag}_{ts}.pt"
            suffix_idx = 1
            while candidate.exists():
                candidate = q_dir / f"{target.stem}_v{ver_tag}_{ts}_{suffix_idx}.pt"
                suffix_idx += 1
            shutil.move(str(target), str(candidate))
            info["archived_legacy"] = str(candidate)
            info["quarantined_path"] = str(candidate)
        else:
            info["warning"] = warning + " (read-only: file left untouched)"
        self.last_load_info = info
        return info

    def load_checkpoint(
        self,
        path: str | Path | None = None,
        apply_sleep_dt: bool = True,
        archive_on_mismatch: bool = True,
    ) -> dict[str, Any]:
        target = Path(path) if path is not None else self.cfg.resolve_state_path()
        if not target.exists():
            self.last_load_info = {
                "loaded": False,
                "sleep_hours": 0.0,
                "archived_legacy": None,
                "quarantined_path": None,
            }
            return self.last_load_info
        try:
            payload = self._load_payload(target)
        except Exception as exc:
            return self._reject(
                target,
                f"Unreadable / unsafe checkpoint ({type(exc).__name__}: {str(exc)[:160]})",
                archive_on_mismatch,
                detected_version="corrupt",
            )
        if not isinstance(payload, dict):
            return self._reject(
                target,
                "Checkpoint is not a dict payload",
                archive_on_mismatch,
                detected_version="corrupt",
            )

        version = int(payload.get("schema_version", 0) or 0)
        if version != self.SCHEMA_VERSION and version not in self.MIGRATABLE_VERSIONS:
            return self._reject(
                target,
                f"Checkpoint schema_version={version} is neither {self.SCHEMA_VERSION} nor migratable",
                archive_on_mismatch,
                detected_version=version,
            )
        dims = payload.get("dims")
        expected = self._payload_dims()
        if not isinstance(dims, dict) or any(int(dims.get(k, -1)) != v for k, v in expected.items()):
            return self._reject(
                target,
                f"Dimension mismatch: saved={dims} expected={expected}",
                archive_on_mismatch,
                detected_version=version,
            )
        enc = payload.get("encoders")
        if enc != self._payload_encoders():
            return self._reject(
                target,
                f"L0 encoder mismatch: saved={enc} expected={self._payload_encoders()}",
                archive_on_mismatch,
                detected_version=version,
            )

        snap = self._snapshot()
        try:
            wm_state = payload.get("world_model")
            if not isinstance(wm_state, dict) or not self.world_model.import_state(wm_state):
                raise SchemaMismatchError("World model schema/dimensions mismatch checkpoint")
            h_state = payload.get("hierarchical")
            if not isinstance(h_state, dict) or not self.hierarchical_cfc.import_state(h_state):
                raise SchemaMismatchError("Hierarchical CfC schema/dimensions mismatch checkpoint")
            for key, loader in (("memory", self.memory.load_state_dict),
                                ("homeostasis", self.homeostasis.load_state_dict),
                                ("pomdp", self.pomdp.load_state_dict),
                                ("outcome", self.outcome.load_state_dict),
                                ("concepts", self.concepts.load_state_dict)):
                part = payload.get(key)
                if not isinstance(part, dict):
                    raise SchemaMismatchError(f"Missing '{key}' section")
                loader(part)
            for opt_key, opt_loader in (
                ("bpc", self.bpc.load_state_dict),
                ("eligibility", self.eligibility.load_state_dict),
                ("counterfactual", self.counterfactual.load_state_dict),
                ("causal_graph", self.causal_graph.load_state_dict),
            ):
                part = payload.get(opt_key)
                if isinstance(part, dict):
                    opt_loader(part)
        except (SchemaMismatchError, RuntimeError, KeyError, ValueError, TypeError) as exc:
            self._restore(snap)
            return self._reject(
                target,
                f"{type(exc).__name__}: {str(exc)[:200]}",
                archive_on_mismatch,
                detected_version=version,
            )

        saved_at = float(payload.get("saved_at", time.time()))
        dt_sleep = max(0.0, time.time() - saved_at)
        sleep_summary: dict[str, Any] = {"sleep_hours": dt_sleep / 3600.0}
        if apply_sleep_dt:
            sleep_summary = self.homeostasis.apply_sleep_dt(dt_sleep)
        info = {
            "loaded": True,
            "archived_legacy": None,
            "quarantined_path": None,
            "schema_version": version,
            "migrated_from": version if version != self.SCHEMA_VERSION else None,
            **sleep_summary,
        }
        self.last_load_info = info
        return info

    def _payload_encoders(self) -> dict[str, str]:
        return {"vision": str(self.cfg.sensors.vision_model), "text": str(self.cfg.sensors.text_model)}

    def _payload_dims(self) -> dict[str, int]:
        return {
            "vis_dim": self.cfg.world_model.vis_dim,
            "text_dim": self.cfg.world_model.text_dim,
            "num_patches": self.cfg.sensors.num_patches,
            "action_dim": self.cfg.world_model.action_dim,
            "intero_dim": self.cfg.world_model.intero_dim,
            "belief_dim": self.cfg.world_model.belief_dim,
            "cfc_units": self.cfg.world_model.cfc_units,
            "slow_belief_dim": self.cfg.hierarchical_cfc.slow_dim,
            "slow_cfc_units": self.cfg.hierarchical_cfc.slow_units,
            "chunk_len": self.cfg.world_model.nap_chunk_len,
            "hdc_dim": self.cfg.memory.hdc_dim,
            "outcome_in_dim": self.outcome.in_dim,
        }

    def release_gpu_memory(self) -> None:
        self.flush_metrics(close_window=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
