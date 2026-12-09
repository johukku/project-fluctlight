"""Configuration dataclasses and YAML loader for Mini-Fluctlight Desktop v3.0."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
import yaml


@dataclass
class RuntimeConfig:
    device: str = "cuda"
    seed: int = 42
    tick_interval_sec: float = 1.5
    autosave_interval_sec: float = 2700.0
    state_path: str = "state/fluctlight_state.pt"
    metrics_path: str = "state/metrics.jsonl"
    max_backup_generations: int = 2
    metrics_window_ticks: int = 40
    metrics_flush_rows: int = 15
    metrics_flush_interval_sec: float = 900.0
    speech_feedback_window_sec: float = 120.0


@dataclass
class SensorsConfig:
    grid_cols: int = 4
    grid_rows: int = 3
    peripheral_size: int = 224
    fovea_size: int = 224
    monitor_index: int = 1
    vision_model: str = "google/siglip2-base-patch16-224"
    text_model: str = "cl-nagoya/ruri-v3-130m"
    use_fp16_encoders: bool = True
    # v4.0 Phase 1: Zero-VRAM Semantic Atlas & Spatial Salience
    atlas_path: str = "state/semantic_atlas_v6.pt"
    atlas_enabled: bool = True
    atlas_temperature: float = 0.07
    atlas_ridge_lambda: float = 0.01
    salience_alpha_entropy: float = 0.45
    salience_alpha_pred_err: float = 0.35
    salience_alpha_goal: float = 0.20
    salience_ior_beta: float = 0.65
    salience_ior_decay: float = 0.72

    @property
    def num_patches(self) -> int:
        return self.grid_cols * self.grid_rows


@dataclass
class WorldModelConfig:
    vis_dim: int = 768   # SigLIP 2 base image-embedding width (measured)
    text_dim: int = 512  # ruri-v3-130m hidden size (measured; 384 for ruri-v3-70m)
    intero_dim: int = 4
    action_dim: int = 8
    patch_proj_dim: int = 32
    cfc_input_dim: int = 128
    cfc_units: int = 96
    belief_dim: int = 64
    ensemble_size: int = 5
    online_lr: float = 0.0015
    nap_lr: float = 0.001
    nap_weight_decay: float = 0.0001
    sigreg_weight: float = 0.35
    ring_buffer_size: int = 2048
    nap_idle_trigger_sec: float = 45.0
    nap_batch_size: int = 32
    nap_steps: int = 12
    dream_horizon: int = 3
    dream_policy: str = "act_then_quiet"  # act_then_quiet | repeat
    nap_mode: str = "adamw"  # adamw (BP baseline) | local (predictive-coding local rule, no BP)
    nap_local_lr: float = 0.01
    nap_local_infer_steps: int = 20
    nap_local_eta_x: float = 0.1
    # v3.0 small-data nap guard
    nap_neff_target: float = 3.0
    nap_dist_target: float = 0.03
    nap_std_floor: float = 0.05
    nap_repair_steps: int = 40
    # v3.0 mid-term action-outcome model
    outcome_horizon_ticks: int = 4
    outcome_lr: float = 0.003
    outcome_conf_n0: float = 6.0
    dream_conf_n0: float = 60.0
    # v3.5 adaptive thinking depth
    think_z_on: float = 1.5        # surprise (max of VFE z and ensemble-disagreement z) that starts deliberation
    think_z_step: float = 1.0      # one more depth per this much extra surprise
    think_max_depth: int = 4       # depth d imagines dream_horizon * d steps with per-member trajectories
    think_halt_margin: float = 0.1  # stop when the chosen act repeats at two depths and leads the runner-up by this
    # v4.0 Phase 2: CfC chunk BPTT & irregular dt
    cfc_online_lr_scale: float = 0.25
    cfc_grad_clip: float = 0.5
    min_dt: float = 0.05
    max_dt: float = 30.0
    nap_chunk_len: int = 8
    nap_chunk_batch: int = 16


@dataclass
class HierarchicalCfCConfig:
    enabled: bool = True
    slow_units: int = 64
    slow_dim: int = 32
    tau_slow: float = 24.0
    alpha_event: float = 0.65
    alpha_max: float = 0.80
    event_w_app: float = 2.4
    event_w_vfe: float = 1.1
    event_w_delta: float = 1.0
    event_theta: float = 1.4
    event_beta: float = 1.2
    long_horizon_ticks: int = 30
    long_head_lr: float = 0.001
    sigreg_weight: float = 0.25
    ctm_sync_decay: float = 0.35
    ctm_align_weight: float = 0.55
    rho_halt: float = 0.82
    flow_struggle_window: int = 20
    flow_struggle_ema: float = 0.25
    slow_std_floor: float = 0.04
    slow_eff_rank_floor: float = 4.0
    collapse_history_len: int = 32
    snapshot_interval_ticks: int = 10


@dataclass
class HomeostasisConfig:
    tau_arousal: float = 45.0
    tau_curiosity: float = 180.0
    tau_fatigue: float = 300.0
    tau_stability: float = 90.0
    sleep_fatigue_tau: float = 3600.0
    sleep_arousal_tau: float = 1800.0
    max_sleep_hours: float = 24.0
    tau_valence: float = 60.0
    max_prior_weight: float = 0.6
    setpoint_arousal: float = 0.40
    setpoint_curiosity: float = 0.50
    setpoint_fatigue: float = 0.10
    setpoint_stability: float = 0.80


@dataclass
class MemoryConfig:
    hdc_dim: int = 10000
    max_episodes: int = 2000
    write_novelty_threshold: float = 0.32
    write_vfe_z_threshold: float = 1.4
    consolidation_merge_sim: float = 0.85
    sequence_chain_weight: float = 0.22
    # v3.5 taught concept map: adaptive threshold priors (mean, std) from real-window probes, warm-up
    concept_prior_same: tuple[float, float] = (0.93, 0.035)
    concept_prior_diff: tuple[float, float] = (0.61, 0.07)
    concept_warmup_ticks: int = 200
    concept_dwell_scale_ticks: float = 20.0
    concept_reask_after_sec: float = 1800.0
    recall_answer_min_sim: float = 0.85  # ruri-v3-130m: related min 0.858 / unrelated max 0.838 (11 questions x 8 memories)
    concept_answer_window_sec: float = 180.0
    max_concepts: int = 256


@dataclass
class SocialPOMDPConfig:
    gamma: float = 4.5
    epistemic_weight: float = 1.2
    pragmatic_weight: float = 1.0
    speak_cooldown_sec: float = 75.0
    saccade_cooldown_sec: float = 6.0
    idle_busy_threshold_sec: float = 3.0
    pa_lr: float = 0.35
    c_lr: float = 0.08
    latent_epistemic_weight: float = 0.6
    intero_pragmatic_weight: float = 2.0
    interrupt_cost_init: float = 0.75
    interrupt_cost_lr: float = 0.15
    # v3.0
    latent_gain: float = 10.0
    outcome_value_weight: float = 1.0
    outcome_epistemic_weight: float = 0.3
    concept_ask_weight: float = 1.6
    ask_concept_min_unknown: float = 0.35
    ask_concept_min_readiness: float = 0.5
    outcome_w_valence: float = 1.5
    outcome_w_fatigue: float = -1.0
    outcome_w_info: float = 0.8
    # v4.0 Phase 1: Look-Before-Speak EFE gate
    look_before_speak_enabled: bool = True
    fovea_verify_window_ticks: int = 3
    look_before_speak_min_unknown: float = 0.45
    look_before_speak_bonus: float = 1.60
    look_before_speak_speech_penalty: float = 0.80
    # v4.0 Phase 2: Flow / Struggle dynamic interruption cost
    interrupt_flow_gain: float = 1.6
    interrupt_struggle_relief: float = 0.85
    interrupt_flow_bias: float = 1.8
    flow_protect_threshold: float = 0.55
    struggle_assist_threshold: float = 0.60
    interrupt_cost_min: float = 0.05
    interrupt_cost_max: float = 5.0


@dataclass
class GWTConfig:
    num_slots: int = 8
    ignition_threshold: float = 0.22
    top_k: int = 2


@dataclass
class VoiceConfig:
    enabled: bool = True
    backend: str = "auto"
    ollama_url: str = "http://127.0.0.1:11434"
    openai_url: str = "http://127.0.0.1:8080/v1"
    model: str = "qwen3-vl:8b-instruct"
    timeout_sec: float = 40.0
    persona_name: str = "Fluctlight"
    intent_extraction: str = "auto"  # auto (VLM JSON -> rule+ruri fallback) | rules
    guard_enabled: bool = True
    guard_min_grounding: float = 3.0
    guard_min_act_margin: float = -0.02
    guard_promise_margin: float = 0.06
    guard_memory_claim_margin: float = 0.06
    guard_context_margin: float = 0.0
    # v4.0 Phase 1: Speech-Act Planner & Two-Stage Grounding Firewall
    speech_planner_enabled: bool = True
    guard_trap_margin: float = 0.08
    guard_premise_min_sim: float = 0.85
    guard_parrot_max_score: float = 0.78
    guard_novel_min_norm: float = 0.35
    # v4.1: Spontaneous vs dialogue length/token budgets & temperature split
    spontaneous_max_chars: int = 120
    spontaneous_max_tokens: int = 200
    dialogue_max_chars: int = 220
    dialogue_max_tokens: int = 340
    temp_strict: float = 0.25
    temp_conversational: float = 0.65
    # Backward-compatible optional overrides (if explicitly set in legacy config)
    max_chars: int | None = None
    max_tokens: int | None = None
    num_ctx: int = 2048               # v4.1: 8B 100% GPU常駐の最適化（RTX 3060 Ti 8GBでBrain L0と共存）
    keep_alive: str = "10m"           # Ollama unloads the VLM after this idle time; "おやすみ" unloads at once
    max_runner_ram_mb: float = 6144.0 # unload the VLM when Ollama's llama-server grows past this (8B mmap headroom)


@dataclass
class UIConfig:
    orb_size: int = 92
    show_gaze_reticle: bool = True
    bubble_duration_sec: float = 9.0
    start_hud_open: bool = False


@dataclass
class BPCConfig:
    enabled: bool = True
    hidden_dim: int = 256
    relax_steps: int = 24
    relax_lr: float = 0.14
    weight_lr: float = 0.035
    pi_obs: float = 1.0
    pi_belief: float = 1.5
    lambda_lat: float = 0.08
    holdout_size: int = 64


@dataclass
class EligibilityConfig:
    enabled: bool = True
    tau_sec: float = 12.0
    eta_3f: float = 0.015
    mod_threshold: float = 0.02
    trace_clip: float = 5.0


@dataclass
class CounterfactualConfig:
    enabled: bool = True
    batch_size: int = 16
    horizon: int = 4
    min_samples: int = 5
    min_confidence: float = 0.45
    lcb_z: float = 1.0
    habit_lr: float = 0.25


@dataclass
class CausalGraphConfig:
    enabled: bool = True
    max_edges: int = 512
    max_competence_clusters: int = 64
    ema_alpha: float = 0.15


@dataclass
class FluctlightConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    sensors: SensorsConfig = field(default_factory=SensorsConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    hierarchical_cfc: HierarchicalCfCConfig = field(default_factory=HierarchicalCfCConfig)
    homeostasis: HomeostasisConfig = field(default_factory=HomeostasisConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    social_pomdp: SocialPOMDPConfig = field(default_factory=SocialPOMDPConfig)
    gwt: GWTConfig = field(default_factory=GWTConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    bpc: BPCConfig = field(default_factory=BPCConfig)
    eligibility: EligibilityConfig = field(default_factory=EligibilityConfig)
    counterfactual: CounterfactualConfig = field(default_factory=CounterfactualConfig)
    causal_graph: CausalGraphConfig = field(default_factory=CausalGraphConfig)
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p)

    def resolve_state_path(self) -> Path:
        return self.resolve_path(self.runtime.state_path)

    def resolve_metrics_path(self) -> Path:
        return self.resolve_path(self.runtime.metrics_path)

    def resolve_atlas_path(self) -> Path:
        return self.resolve_path(self.sensors.atlas_path)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in data.items() if k in valid_names}
    return cls(**filtered)


def load_config(path: str | Path | None = None) -> FluctlightConfig:
    """Load YAML configuration into typed dataclasses."""
    project_root = Path(__file__).resolve().parents[2]
    cfg_path = Path(path) if path is not None else (project_root / "config.yaml")
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    return FluctlightConfig(
        runtime=_merge_dataclass(RuntimeConfig, raw.get("runtime")),
        sensors=_merge_dataclass(SensorsConfig, raw.get("sensors")),
        world_model=_merge_dataclass(WorldModelConfig, raw.get("world_model")),
        hierarchical_cfc=_merge_dataclass(HierarchicalCfCConfig, raw.get("hierarchical_cfc")),
        homeostasis=_merge_dataclass(HomeostasisConfig, raw.get("homeostasis")),
        memory=_merge_dataclass(MemoryConfig, raw.get("memory")),
        social_pomdp=_merge_dataclass(SocialPOMDPConfig, raw.get("social_pomdp")),
        gwt=_merge_dataclass(GWTConfig, raw.get("gwt")),
        voice=_merge_dataclass(VoiceConfig, raw.get("voice")),
        ui=_merge_dataclass(UIConfig, raw.get("ui")),
        bpc=_merge_dataclass(BPCConfig, raw.get("bpc")),
        eligibility=_merge_dataclass(EligibilityConfig, raw.get("eligibility")),
        counterfactual=_merge_dataclass(CounterfactualConfig, raw.get("counterfactual")),
        causal_graph=_merge_dataclass(CausalGraphConfig, raw.get("causal_graph")),
        project_root=project_root,
    )
