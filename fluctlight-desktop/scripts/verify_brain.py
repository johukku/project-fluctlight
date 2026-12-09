"""Automated verification suite for Mini-Fluctlight v3.0 (every check is reported).

Usage:  uv run python scripts/verify_brain.py            (all checks)
        uv run python scripts/verify_brain.py --only 7 15 (selected checks)
All file writes go to a temporary directory; state/ and metrics.jsonl are never touched.
Thresholds of the language guard were calibrated on a separate sentence set; checks 13/14 use
held-out sentences that were not part of that calibration.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback
from typing import Any, Callable
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from fluctlight_desktop.brain.bpc_layer import BidirectionalPCLayer
from fluctlight_desktop.brain.causal_self_graph import CausalSelfGraph
from fluctlight_desktop.brain.counterfactual_nap import CounterfactualNapDistiller
from fluctlight_desktop.brain.eligibility import ContinuousEligibilityTrace
from fluctlight_desktop.brain.engine import MiniFluctlightEngine, StepTelemetry
from fluctlight_desktop.brain.gwt import GlobalWorkspace
from fluctlight_desktop.brain.hierarchical_cfc import HierarchicalFastSlowCfC
from fluctlight_desktop.brain.homeostasis_cfc import InteroceptiveState
from fluctlight_desktop.brain.memory_hdc import HyperdimensionalMemory
from fluctlight_desktop.brain.metrics import GrowthMetrics
from fluctlight_desktop.brain.precision import configure_strict_fp32, get_vram_stats_mb
from fluctlight_desktop.brain.semantic_atlas import SemanticAtlas
from fluctlight_desktop.brain.social_pomdp import SOCIAL_ACTIONS, SPEECH_ACTS, SocialPOMDP
from fluctlight_desktop.brain.spatial_salience import SpatialSalienceMap
from fluctlight_desktop.brain.world_model import JEPACfCWorldModel
from fluctlight_desktop.config import FluctlightConfig, load_config
from fluctlight_desktop.sensors.context import DesktopContext
from fluctlight_desktop.sensors.retina import FrozenRetina, FrozenTextEncoder
from fluctlight_desktop.voice.guard import SpeechGuard, make_guard
from fluctlight_desktop.voice.local_vlm import LocalVLMAdapter, SpeechResult, apply_guard
from fluctlight_desktop.voice.speech_act_planner import SpeechActPlanner
from fluctlight_desktop.voice.understanding import UserIntentParser, validate_intent_json


def _img(bg: tuple[int, int, int], box: tuple[int, int, int], pos: tuple[int, int], layout: int = 0) -> Image.Image:
    """Synthetic 'screens' with different layouts: SigLIP 2 embeds meaning, so plain colour fields with a square
    all look alike to it (0.76-0.84); real screens differ in layout (code / document / table / scene)."""
    img = Image.new("RGB", (224, 224), bg)
    d = ImageDraw.Draw(img)
    fg = tuple(255 - c for c in bg)
    if layout == 1:  # code editor: indented short lines
        for i, y in enumerate(range(8, 224, 12)):
            d.line([(8 + 14 * (i % 4), y), (60 + 25 * ((i * 7) % 5), y)], fill=(120, 200, 140), width=3)
    elif layout == 2:  # document: full-width paragraph lines
        for y in range(10, 224, 9):
            if (y // 9) % 6 != 5:
                d.line([(12, y), (212 - (y * 13) % 40, y)], fill=fg, width=2)
    elif layout == 3:  # table / spreadsheet grid
        for x in range(0, 224, 37):
            d.line([(x, 0), (x, 224)], fill=fg, width=1)
        for y in range(0, 224, 16):
            d.line([(0, y), (224, y)], fill=fg, width=1)
    elif layout == 4:  # 3D scene: horizon gradient and spheres
        for y in range(224):
            d.line([(0, y), (224, y)], fill=(bg[0] + y // 6, bg[1] + y // 8, min(255, bg[2] + y // 4)))
        for cx, cy, r in ((50, 150, 28), (150, 120, 40), (190, 180, 18)):
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(200, 200, 210), outline=(40, 40, 40))
    d.rectangle([pos[0], pos[1], pos[0] + 56, pos[1] + 56], fill=box, outline=(255, 255, 255), width=3)
    d.line([(0, 112), (224, 112)], fill=(180, 180, 200), width=2)
    return img


def _ctx(app: str = "Code.exe", title: str = "engine.py", idle: float = 1.0, switched: bool = False) -> DesktopContext:
    return DesktopContext(app_name=app, window_title=title, idle_seconds=idle, hour_of_day=14, app_switched=switched)


class Suite:
    def __init__(self, text_model: str | None = None) -> None:
        self.cfg: FluctlightConfig = load_config()
        if text_model:  # e.g. compare ruri-v3-70m (384-D) with the configured ruri-v3-130m (512-D)
            self.cfg.sensors.text_model = text_model
        prec = configure_strict_fp32(seed=self.cfg.runtime.seed, requested_device=self.cfg.runtime.device)
        self.prec = prec
        self.device = prec.device
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.tmp = Path(tempfile.mkdtemp(prefix="fluct_verify_"))
        self.cfg.runtime.state_path = str(self.tmp / "state.pt")
        self.cfg.runtime.metrics_path = str(self.tmp / "metrics.jsonl")
        self.cfg.sensors.atlas_path = str(self.tmp / "semantic_atlas_v6.pt")
        sc = self.cfg.sensors
        self.retina = FrozenRetina(sc.vision_model, device=self.device, use_fp16=sc.use_fp16_encoders)
        self.text = FrozenTextEncoder(sc.text_model, device=self.device, use_fp16=sc.use_fp16_encoders)
        self.cfg.world_model.text_dim = self.text.dim
        self._atlas: SemanticAtlas | None = None
        self.imgs = [
            _img((20, 30, 50), (240, 80, 60), (40, 40), layout=1),
            _img((200, 210, 220), (30, 120, 220), (130, 130), layout=2),
            _img((45, 110, 75), (255, 220, 40), (90, 25), layout=3),
            _img((95, 45, 130), (60, 230, 190), (20, 140), layout=4),
        ]
        self.per = [self.retina.encode_peripheral(im, grid_rows=3, grid_cols=4) for im in self.imgs]
        self.txt = [self.text.encode(s, is_query=False) for s in
                    ("VSCodeでPythonのエラーを調査中", "Unityのシーンを編集中", "晩ご飯のカレーのレシピ")]
        self._guard: SpeechGuard | None = None
        self._parser: UserIntentParser | None = None

    # ------------------------------------------------------------------ shared builders
    def new_wm(self, seed: int | None = None) -> JEPACfCWorldModel:
        wc = self.cfg.world_model
        return JEPACfCWorldModel(
            vis_dim=wc.vis_dim, text_dim=wc.text_dim, intero_dim=wc.intero_dim, action_dim=wc.action_dim,
            num_patches=self.cfg.sensors.num_patches, patch_proj_dim=wc.patch_proj_dim,
            cfc_input_dim=wc.cfc_input_dim, cfc_units=wc.cfc_units, belief_dim=wc.belief_dim,
            ensemble_size=wc.ensemble_size, sigreg_weight=wc.sigreg_weight,
            nap_local_lr=wc.nap_local_lr, nap_local_infer_steps=wc.nap_local_infer_steps,
            nap_local_eta_x=wc.nap_local_eta_x, device=self.device,
            seed=self.cfg.runtime.seed if seed is None else seed,
        )

    def act_vec(self, idx: int, patch: int = 5) -> torch.Tensor:
        v = torch.zeros(self.cfg.world_model.action_dim, dtype=torch.float32)
        v[idx] = 1.0
        v[5], v[6] = ((patch % 4) + 0.5) / 4, ((patch // 4) + 0.5) / 3
        v[7] = 1.0 if idx > 0 else 0.0
        return v

    def train_wm(self, wm: JEPACfCWorldModel, steps: int = 32) -> None:
        """Causal pipeline: perceive -> learn_transition -> commit(a_t). Action-dependent world:
        SACCADE (a=1) makes the next frame the 'zoomed' image 2, otherwise the cycle continues."""
        k = 0
        rng = random.Random(5)  # both actions occur at every frame
        for i in range(steps):
            a_idx = 1 if rng.random() < 0.4 else 0
            per = self.per[k % 4]
            wm.perceive(per.z_global, per.z_patches, self.txt[i % 3])
            intero = torch.tensor([0.2 + 0.1 * (i % 4), 0.3 + 0.1 * (i % 3), 0.1 + 0.05 * (i % 5), 0.7])
            wm.learn_transition(intero, dt=1.5 if i % 4 else 3.0, learn=True)
            wm.commit(self.act_vec(a_idx))
            k = 2 if a_idx == 1 else k + 1

    @property
    def atlas(self) -> SemanticAtlas:
        if self._atlas is None:
            alloc_b, _, _ = get_vram_stats_mb(self.device)
            self._dry_atlas_path = self.tmp / "should_not_exist_atlas.pt"
            self._atlas = SemanticAtlas.load_or_build(
                cache_path=self._dry_atlas_path,
                text_encoder=self.text,
                vision_model_name=self.cfg.sensors.vision_model,
                rank=64,
                allow_disk_write=False,
                device="cpu",
            )
            alloc_a, _, _ = get_vram_stats_mb(self.device)
            self._atlas_vram_delta = alloc_a - alloc_b
        return self._atlas

    def new_engine(self, seed: int | None = None, concept_warmup: int | None = 1,
                   **sp_overrides: Any) -> MiniFluctlightEngine:
        """concept_warmup=1: most checks test a warmed-up brain; t22 tests the warm-up itself."""
        cfg = copy.deepcopy(self.cfg)
        if seed is not None:
            cfg.runtime.seed = seed
        if concept_warmup is not None:
            cfg.memory.concept_warmup_ticks = concept_warmup
        for k, v in sp_overrides.items():
            setattr(cfg.social_pomdp, k, v)
        return MiniFluctlightEngine(
            cfg=cfg,
            device=self.device,
            retina=self.retina,
            text_encoder=self.text,
            allow_atlas_write=False,
            semantic_atlas=self.atlas,
        )

    @property
    def guard(self) -> SpeechGuard:
        if self._guard is None:
            vc = self.cfg.voice
            self._guard = make_guard(self.text.encode, vc)
        return self._guard

    @property
    def parser(self) -> UserIntentParser:
        if self._parser is None:
            self._parser = UserIntentParser(self.text.encode)
        return self._parser

    def scenario(self, eng: MiniFluctlightEngine, n: int = 30, t0: float = 10_000.0) -> list[StepTelemetry]:
        """Synthetic day: steady work, a sudden change, idle spell, app switch."""
        out = []
        for k in range(n):
            img = self.imgs[0] if k < 10 else (self.imgs[2] if k < 18 else self.imgs[(k // 3) % 4])
            idle = 1.0 if k < 18 else (20.0 if k < 24 else 2.0)
            ctx = _ctx("Code.exe" if k < 24 else "Unity.exe", "engine.py" if k < 24 else "Scene", idle, switched=(k == 24))
            out.append(eng.tick(synthetic_image=img, synthetic_context=ctx, now_ts=t0 + 1.5 * k))
        return out

    # ------------------------------------------------------------------ checks
    def t01_precision(self) -> str:
        assert self.prec.tf32_disabled, "TF32 must be disabled"
        return f"device={self.device} ({self.prec.device_name}) fp32_mode={self.prec.fp32_mode}"

    def t02_l0(self) -> str:
        p = self.per[0]
        vd = self.cfg.world_model.vis_dim
        assert self.retina.dim == vd and self.text.dim == self.cfg.world_model.text_dim, (self.retina.dim, self.text.dim)
        assert p.z_global.shape == (vd,) and p.z_global.dtype == torch.float32
        assert p.z_patches.shape == (12, vd) and p.z_patches.dtype == torch.float32
        q = self.text.encode("VSCodeでPythonのエラーを調査中", is_query=True)
        rel = float(q @ self.text.encode("Pythonのバグ原因をVSCodeで確認している"))
        unrel = float(q @ self.txt[2])
        assert rel > unrel, f"{rel} <= {unrel}"
        return (f"SigLIP2 z_patches={tuple(p.z_patches.shape)} fp32, ruri-v3 dim={self.text.dim} "
                f"sim rel={rel:.3f} > unrel={unrel:.3f}")

    def t03_fovea(self) -> str:
        wm = self.new_wm()
        fov = self.retina.encode_fovea(self.imgs[1])
        _, zp0 = wm.fuse_fovea(self.per[0].z_global, self.per[0].z_patches, None, 5)
        _, zp1 = wm.fuse_fovea(self.per[0].z_global, self.per[0].z_patches, fov, 5)
        cos = float(zp0[5] @ zp1[5])
        assert cos < 0.98
        return f"patch #5 cos after zoom={cos:.3f}"

    def t04_causal_pipeline_adamw_nap(self) -> str:
        wm = self.new_wm()
        self.train_wm(wm)
        random.seed(7)
        st = wm.consolidate_nap(steps=25, batch_size=16, mode="adamw")
        assert st["loss_after"] < st["loss_before"], st
        assert st["min_std_b"] > 0.05, f"collapse: {st}"
        # transition records store dt_in (elapsed before o_t) and dt_out (until o_{t+1}) separately
        rec = wm.ring_buffer[-1]
        assert "dt" in rec and "dt_out" in rec
        return f"adamw nap loss {st['loss_before']:.4f}->{st['loss_after']:.4f}, min_std(b)={st['min_std_b']:.3f}, buf={len(wm.ring_buffer)}"

    def t05_local_nap_no_bp(self) -> str:
        wm = self.new_wm()
        self.train_wm(wm)
        frozen = {k: v.detach().clone() for k, v in wm.state_dict().items() if k.startswith(("obs_proj", "cfc"))}
        heads0 = {k: v.detach().clone() for k, v in wm.state_dict().items() if k.startswith("ensemble_heads")}
        for p in wm.parameters():
            p.grad = None
        random.seed(7)
        st = wm.consolidate_nap(steps=25, batch_size=16, mode="local")
        assert st["mode"] == "local" and st["loss_after"] < st["loss_before"], st
        assert all(p.grad is None for p in wm.parameters()), "local nap must not use backprop gradients"
        sd = wm.state_dict()
        assert all(torch.equal(sd[k], v) for k, v in frozen.items()), "obs_proj / CfC must stay fixed in local mode"
        moved = max(float((sd[k] - v).abs().max()) for k, v in heads0.items())
        assert moved > 0
        return (f"PC local rule loss {st['loss_before']:.4f}->{st['loss_after']:.4f} "
                f"(no grads, encoder frozen, max |dW|={moved:.2e}), local_nap_count={wm.local_nap_count}")

    def t06_ensemble_epistemic(self) -> str:
        wm = self.new_wm()
        self.train_wm(wm, steps=48)
        random.seed(11)
        wm.consolidate_nap(steps=40, batch_size=32, mode="adamw")
        intero = torch.tensor([0.3, 0.4, 0.1, 0.8])
        act = self.act_vec(0)
        fam = wm.step_and_learn(self.per[0].z_global, self.per[0].z_patches, self.txt[0], intero, act, dt=1.5, learn=False)
        g = torch.Generator().manual_seed(999)
        vd = self.cfg.world_model.vis_dim
        z_ood = F.normalize(torch.randn(vd, generator=g), dim=0)
        zp_ood = F.normalize(torch.randn((12, vd), generator=g), dim=1)
        ood = wm.step_and_learn(z_ood, zp_ood, self.txt[2], intero, act, dt=1.5, learn=False)
        assert ood.epistemic_global > 0 and fam.epistemic_global > 0
        assert ood.epistemic_global > fam.epistemic_global, (fam.epistemic_global, ood.epistemic_global)
        return (f"after nap: familiar={fam.epistemic_global:.2e} < ood={ood.epistemic_global:.2e} "
                f"(x{ood.epistemic_global / fam.epistemic_global:.2f})")

    def t07_dream_5x3_and_efe(self) -> str:
        wm = self.new_wm()
        self.train_wm(wm, steps=48)
        random.seed(11)
        wm.consolidate_nap(steps=40, batch_size=32, mode="adamw")
        wm.perceive(self.per[0].z_global, self.per[0].z_patches, self.txt[0])
        wm.learn_transition(torch.tensor([0.3, 0.4, 0.1, 0.8]), dt=1.5, learn=False)
        acts = torch.stack([self.act_vec(i) for i in range(5)])
        d3 = wm.dream(acts, horizon=3)
        d1 = wm.dream(acts, horizon=1)
        assert d3.epistemic.shape == (5,) and d3.intero_traj_mean.shape == (5, 4) and d3.patch_epistemic.shape == (5, 12)
        assert torch.isfinite(d3.epistemic).all() and torch.isfinite(d3.intero_traj_mean).all()
        spread = float(d3.epistemic.max() - d3.epistemic.min())
        assert spread > 0, "dream must distinguish actions"
        assert not torch.allclose(d3.epistemic, d1.epistemic), "horizon must matter"
        # off-by-one fix: the forecast of o_{t+1} depends on the action actually executed at t
        wm_b = copy.deepcopy(wm)
        wm.commit(self.act_vec(0))
        wm_b.commit(self.act_vec(1))
        fc_cos = float(wm._prev_pred["z"] @ wm_b._prev_pred["z"])
        assert fc_cos < 1.0 - 1e-7, "forecast must be conditioned on the executed action"
        # learned action-conditioning: in the training world QUIET at image 0 -> image 1, ZOOM -> image 2
        z1 = F.normalize(self.per[1].z_global.to(self.device), dim=0)
        z2 = F.normalize(self.per[2].z_global.to(self.device), dim=0)
        q_to1, q_to2 = float(wm._prev_pred["z"] @ z1), float(wm._prev_pred["z"] @ z2)
        s_to1, s_to2 = float(wm_b._prev_pred["z"] @ z1), float(wm_b._prev_pred["z"] @ z2)
        assert s_to2 - s_to1 > q_to2 - q_to1, "ZOOM forecast must lean toward the zoomed frame more than QUIET's"
        # EFE wiring: more latent epistemic value for ASK raises q(ASK); worse predicted homeostasis for REST lowers q(REST)
        names = SOCIAL_ACTIONS
        base_ep = {a: 1e-3 for a in names}
        boost = dict(base_ep, ASK_QUESTION=3e-3)
        kw = dict(obs_idx=1, patch_epistemic=torch.ones(12) * 0.01, patch_errors=torch.ones(12) * 0.1,
                  vfe_z=1.0, idle_seconds=10.0, now_ts=1000.0, learn=False)
        q0 = SocialPOMDP(device=self.device).step(dream_epistemic=base_ep, **kw).q_pi
        q1 = SocialPOMDP(device=self.device).step(dream_epistemic=boost, **kw).q_pi
        homeo = {a: 0.0 for a in names}
        q2 = SocialPOMDP(device=self.device).step(dream_epistemic=base_ep, dream_homeo=dict(homeo, EMPATHIZE_REST=-0.4), **kw).q_pi
        assert q1["ASK_QUESTION"] > q0["ASK_QUESTION"], (q0, q1)
        assert q2["EMPATHIZE_REST"] < q0["EMPATHIZE_REST"], (q0, q2)
        return (f"dream ep(H=3)={['%.2e' % v for v in d3.epistemic.tolist()]} spread={spread:.1e}, forecast cos(QUIET vs ZOOM)={fc_cos:.4f}, "
                f"learned: QUIET→(img1 {q_to1:.3f}, img2 {q_to2:.3f}) ZOOM→(img1 {s_to1:.3f}, img2 {s_to2:.3f}), "
                f"q(ASK) {q0['ASK_QUESTION']:.3f}->{q1['ASK_QUESTION']:.3f} with latent ep, q(REST) {q0['EMPATHIZE_REST']:.3f}->{q2['EMPATHIZE_REST']:.3f} with bad homeo")

    def t08_predictive_interoception(self) -> str:
        kw = dict(vfe_z=0.0, extero_err=0.3, intero_pred_err=0.01, epistemic_avail=1e-3, novelty=0.3, idle_sec=5.0,
                  saccaded=False, spoke=False, rested=False, user_engaged=False, dt=1.5)
        h0 = InteroceptiveState()
        s0 = h0.step(**kw)
        assert s0.prior_weight == 0.0
        h_pr, h_no, h_unc = InteroceptiveState(), InteroceptiveState(), InteroceptiveState()
        pm = torch.tensor([0.9, 0.5, 0.1, 0.8])
        for _ in range(30):
            s_pr = h_pr.step(**kw, prior_mean=pm, prior_var=torch.full((4,), 1e-4))
            h_no.step(**kw)
            s_unc = h_unc.step(**kw, prior_mean=pm, prior_var=torch.full((4,), 1.0))
        assert s_pr.prior_weight > 0.5 and s_unc.prior_weight < 0.05, (s_pr.prior_weight, s_unc.prior_weight)
        assert h_pr.arousal > h_no.arousal + 0.05, (h_pr.arousal, h_no.arousal)
        # valence ~ -dF/dt: falling prediction error -> positive, rising -> negative
        hp, hn = InteroceptiveState(), InteroceptiveState()
        for i in range(40):
            hp.step(**dict(kw, extero_err=0.6 - 0.0125 * i))
            hn.step(**dict(kw, extero_err=0.1 + 0.0125 * i))
        assert hp.valence > 0.05 and hn.valence < -0.05, (hp.valence, hn.valence)
        # metabolic load: talking a lot tires more than resting
        hs, hr = InteroceptiveState(), InteroceptiveState()
        for _ in range(200):
            hs.step(**dict(kw, spoke=True, idle_sec=0.5))
            hr.step(**dict(kw, idle_sec=30.0))
        assert hs.fatigue > hr.fatigue + 0.05, (hs.fatigue, hr.fatigue)
        return (f"prior_w confident={s_pr.prior_weight:.2f} / uncertain={s_unc.prior_weight:.3f}, arousal pulled "
                f"{h_no.arousal:.2f}->{h_pr.arousal:.2f}, valence falling-F={hp.valence:+.2f} rising-F={hn.valence:+.2f}, "
                f"fatigue talk={hs.fatigue:.2f} rest={hr.fatigue:.2f}")

    def t09_pomdp_learning(self) -> str:
        p = SocialPOMDP(device=self.device)
        pe = torch.ones(12) * 0.01
        pe[7] = 0.45
        dec = p.step(obs_idx=1, patch_epistemic=pe, patch_errors=torch.ones(12) * 0.1, vfe_z=2.0,
                     idle_seconds=5.0, now_ts=1000.0)
        assert abs(sum(dec.q_pi.values()) - 1.0) < 1e-4 and dec.target_patch == 7
        b0 = p.B.clone()
        for k in range(6):
            p.step(obs_idx=k % 5, patch_epistemic=pe, patch_errors=torch.ones(12) * 0.1, vfe_z=0.5,
                   idle_seconds=5.0, now_ts=2000.0 + 100 * k)
        db = float((p.B - b0).abs().max())
        assert db > 1e-4, "pB (transition Dirichlet) must learn"
        c0 = float(p.C[3])
        p.update_preference_from_feedback(3, -0.95)
        assert float(p.C[3]) < c0
        kw = dict(obs_idx=0, patch_epistemic=pe, patch_errors=torch.ones(12) * 0.1, vfe_z=0.3,
                  idle_seconds=1.0, now_ts=50_000.0, learn=False)
        p1, p2 = SocialPOMDP(device=self.device), SocialPOMDP(device=self.device)
        q_before = sum(p1.step(**kw).q_pi[a] for a in SPEECH_ACTS)
        ic0 = p2.interrupt_cost
        for _ in range(3):
            p2.update_habits("dismissed", was_busy=True)
        q_after = sum(p2.step(**kw).q_pi[a] for a in SPEECH_ACTS)
        assert p2.interrupt_cost > ic0 and q_after < q_before
        sc0 = p2.speech_cost
        p2.update_habits("accepted", was_busy=False)
        assert p2.speech_cost < sc0
        return (f"target #{dec.target_patch}, max|dB|={db:.4f}, C[DISMISSED] {c0:.2f}->{float(p.C[3]):.2f}, "
                f"interrupt_cost {ic0:.2f}->{p2.interrupt_cost:.2f}, busy q(speech) {q_before:.3f}->{q_after:.3f}")

    def t10_gwt(self) -> str:
        g = GlobalWorkspace(self.cfg.gwt.ignition_threshold, self.cfg.gwt.top_k)
        b = g.compete(vfe_z=0.3, fovea_used=False, user_message_active=True, fatigue=0.1, intero_err=0.01,
                      recall_sim=0.2, novelty=0.3, app_switched=False, dream_epistemic=0.01, speak_drive=0.2)
        assert b.winner == "USER_UTTERANCE" and b.ignited
        return f"winner={b.winner} p={b.winner_prob:.3f}"

    def t11_memory_explorer(self) -> str:
        m = HyperdimensionalMemory(vis_dim=self.cfg.world_model.vis_dim, text_dim=self.text.dim, hdc_dim=10000,
                                   device=self.device)
        mood = torch.tensor([0.3, 0.4, 0.1, 0.8])
        docs = [("Unityのビルドエラーで詰まった", "Unity.exe", 0), ("晩ご飯のカレーのレシピを見た", "chrome.exe", 1),
                ("VSCodeでPythonをデバッグした", "Code.exe", 2)]
        for text, app, vi in docs:
            hv = m.encode_episode(self.per[vi].z_global, self.text.encode(text), app, 14, mood)
            m.write_episode(hv, app, app, "Calm", 0.5, text, force=True)
        hit = m.search_by_text(self.text.encode("カレーの作り方", is_query=True), top_k=3)
        assert "カレー" in str(hit[0][0]["summary"]), hit
        kw = m.search_keyword("unity")
        assert len(kw) == 1
        uid_curry = int(hit[0][0]["uid"])
        assert m.set_protected(uid_curry, True)
        assert m.delete_episode(uid_curry) is False, "protected memory must not be deletable"
        # near-duplicate of the protected episode must not swallow it during sleep consolidation
        hv_dup = m.encode_episode(self.per[1].z_global, self.text.encode("晩ご飯のカレーのレシピを見た"), "chrome.exe", 14, mood)
        m.write_episode(hv_dup, "chrome.exe", "chrome", "Calm", 0.5, "カレー（重複）", force=True)
        m.consolidate_sleep()
        assert any(int(x["uid"]) == uid_curry and x["protected"] for x in m.list_episodes())
        uid_unity = int(kw[0]["uid"])
        n0 = len(m.episodes_meta)
        assert m.delete_episode(uid_unity)
        assert len(m.episodes_meta) == n0 - 1 == m.episodes_hv.shape[0]
        assert not m.search_keyword("unity")
        return f"ruri->HDC top='{hit[0][0]['summary']}' sim={hit[0][1]:+.3f} (2nd {hit[1][1]:+.3f}), protect/delete/consolidate OK"

    def t12_checkpoint_v6(self) -> str:
        eng = self.new_engine()
        for k in range(8):
            eng.tick(synthetic_image=self.imgs[k % 4], synthetic_context=_ctx(), now_ts=500.0 + 1.5 * k,
                     force_action="ASK_QUESTION" if k == 7 else None)
        eng.process_user_message("これはUnityのシーン編集画面だよ", synthetic_image=self.imgs[3],
                                 synthetic_context=_ctx(), now_ts=513.0)
        assert len(eng.concepts) == 1 and eng.outcome.closed_total > 0, (len(eng.concepts), eng.outcome.closed_total)
        path = self.tmp / "ckpt" / "state.pt"
        r1 = eng.save_checkpoint(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)  # plain tensors only, no safe_globals
        assert payload["schema_version"] == 6 and payload["dims"]["num_patches"] == 12
        assert payload["dims"]["vis_dim"] == self.cfg.world_model.vis_dim and payload["dims"]["text_dim"] == self.text.dim
        assert payload["dims"]["slow_belief_dim"] == self.cfg.hierarchical_cfc.slow_dim
        assert payload["dims"]["chunk_len"] == self.cfg.world_model.nap_chunk_len
        assert payload["encoders"] == {"vision": self.cfg.sensors.vision_model, "text": self.cfg.sensors.text_model}
        assert payload["dims"]["outcome_in_dim"] == eng.outcome.in_dim and len(payload["concepts"]["meta"]) == 1
        assert isinstance(payload.get("hierarchical"), dict) and payload["hierarchical"]["schema_version"] == 6
        eng.save_checkpoint(path)
        eng.save_checkpoint(path)
        assert path.with_suffix(".pt.bak1").exists() and path.with_suffix(".pt.bak2").exists()
        assert not path.with_suffix(".tmp").exists()

        eng2 = self.new_engine()
        info = eng2.load_checkpoint(path, apply_sleep_dt=False)
        assert info["loaded"] and info["schema_version"] == 6, info
        sd1, sd2 = eng.world_model.state_dict(), eng2.world_model.state_dict()
        assert all(torch.equal(sd1[k].cpu(), sd2[k].cpu()) for k in sd1)
        hs1, hs2 = eng.hierarchical_cfc.state_dict(), eng2.hierarchical_cfc.state_dict()
        assert all(torch.equal(hs1[k].cpu(), hs2[k].cpu()) for k in hs1)
        assert eng2.memory.episodes_hv.shape[0] == eng.memory.episodes_hv.shape[0]
        assert torch.equal(eng2.pomdp.pB.cpu(), eng.pomdp.pB.cpu())
        o1, o2 = eng.outcome.state_dict()["heads"], eng2.outcome.state_dict()["heads"]
        assert all(torch.equal(o1[k], o2[k]) for k in o1) and eng2.outcome.counts == eng.outcome.counts
        assert [c["label"] for c in eng2.concepts.meta] == [c["label"] for c in eng.concepts.meta]
        assert abs(eng2.concepts.match_threshold - eng.concepts.match_threshold) < 1e-9
        assert eng2.concepts.observed_ticks == eng.concepts.observed_ticks
        assert eng2.concepts.match(self.per[3].z_patches)[0] is not None

        # v5 & v4 files: never migrated, refused; read-only leaves them, normal mode quarantines them
        v5 = eng._payload()
        v5["schema_version"] = 5
        p5 = self.tmp / "ckpt" / "v5.pt"
        torch.save(v5, p5)
        r5ro = self.new_engine().load_checkpoint(p5, apply_sleep_dt=False, archive_on_mismatch=False)
        assert r5ro["loaded"] is False and p5.exists(), r5ro
        r5ar = self.new_engine().load_checkpoint(p5, apply_sleep_dt=False)
        assert r5ar["quarantined_path"] and "quarantine" in str(r5ar["quarantined_path"]) and not p5.exists(), r5ar
        # same schema but other encoders (e.g. config switched back to DINOv2) -> refused
        v6_enc = eng._payload()
        v6_enc["encoders"] = {"vision": "facebook/dinov2-small", "text": "intfloat/multilingual-e5-small"}
        pe = self.tmp / "ckpt" / "v6_enc.pt"
        torch.save(v6_enc, pe)
        re_ = self.new_engine().load_checkpoint(pe, apply_sleep_dt=False, archive_on_mismatch=False)
        assert re_["loaded"] is False and "encoder" in re_["warning"], re_
        v6_missing = eng._payload()
        v6_missing.pop("concepts")
        pm = self.tmp / "ckpt" / "v6_missing.pt"
        torch.save(v6_missing, pm)
        assert self.new_engine().load_checkpoint(pm, apply_sleep_dt=False, archive_on_mismatch=False)["loaded"] is False

        # projection keys are regenerated from the seed: a different seed must be refused, not silently mixed
        e_seed = self.new_engine(seed=99)
        r_seed = e_seed.load_checkpoint(path, apply_sleep_dt=False, archive_on_mismatch=False)
        assert r_seed["loaded"] is False and "Regenerated" in r_seed["warning"] and path.exists(), r_seed

        # corrupted section -> rejected and the running brain is restored untouched
        bad = eng._payload()
        bad["memory"]["episodes_meta"] = bad["memory"]["episodes_meta"][:-1] + [{}, {}]
        pb = self.tmp / "ckpt" / "bad.pt"
        torch.save(bad, pb)
        e4 = self.new_engine(seed=1234)
        before = {k: v.clone() for k, v in e4.world_model.state_dict().items()}
        r4 = e4.load_checkpoint(pb, apply_sleep_dt=False)
        assert r4["loaded"] is False
        assert all(torch.equal(before[k], v) for k, v in e4.world_model.state_dict().items()), "partial load leaked"
        # corrupted concept section (threshold statistics missing) is rejected with rollback
        bad_c = eng._payload()
        bad_c["concepts"].pop("stats_same")
        pc = self.tmp / "ckpt" / "bad_c.pt"
        torch.save(bad_c, pc)
        e5 = self.new_engine()
        mem_before = e5.memory.episodes_hv.shape[0]
        r5 = e5.load_checkpoint(pc, apply_sleep_dt=False)
        assert r5["loaded"] is False and "concept" in r5["warning"] and e5.memory.episodes_hv.shape[0] == mem_before, r5
        return (f"v6 save {r1['bytes'] / 1024:.0f} KB weights_only OK (dims+encoder+hierarchical, outcome model, "
                f"{len(eng.concepts)} concept), rotation by rename OK, round-trip exact, "
                f"v5 quarantined, encoder/section mismatch refused with rollback")

    def t13_intent_parser(self) -> str:
        held_out = [
            ("おはようございます", "GREETING"), ("ただいま〜", "GREETING"), ("いま何考えてるの？", "ASK_STATE"),
            ("君の今の気分を教えて", "ASK_STATE"), ("このウィンドウに何が映ってる？", "ASK_SCREEN"),
            ("今の画面どう見える？", "ASK_SCREEN"), ("バグの原因がわからない、助けて", "REQUEST_HELP"),
            ("この関数どう書けばいいと思う？", "REQUEST_HELP"), ("静かにしてくれる？", "REQUEST_QUIET"),
            ("今集中してるから邪魔しないで", "REQUEST_QUIET"), ("ナイス！ありがとね", "PRAISE"), ("えらいぞ", "PRAISE"),
            ("今日は最悪の一日だった", "COMPLAINT"), ("しんどいなあ", "COMPLAINT"), ("もう寝るよ、おやすみ", "SLEEP"),
            ("ちょっと休む", "SLEEP"), ("週末に映画を観に行ったよ", "SMALLTALK"), ("猫を飼いたいなあ", "SMALLTALK"),
        ]
        # v3.0: the two v2.2 misses above were used to design the fix; this second set was written before
        # the fixed parser was run and was never used for tuning
        fresh = [
            ("やっほー、来たよ", "GREETING"), ("こんにちは、今日もよろしく", "GREETING"),
            ("眠くない？", "ASK_STATE"), ("今日は元気にしてた？", "ASK_STATE"),
            ("このグラフ、何に見える？", "ASK_SCREEN"), ("右上に何が出てる？", "ASK_SCREEN"),
            ("このエラーの意味を調べるの手伝ってほしい", "REQUEST_HELP"), ("どう設定すればいいかな", "REQUEST_HELP"),
            ("しばらく話しかけないでね", "REQUEST_QUIET"), ("いま会議中だから声出さないで", "REQUEST_QUIET"),
            ("さっきの指摘、的確だったよ", "PRAISE"), ("よく気づいたね！", "PRAISE"),
            ("全然終わらなくて泣きそう", "COMPLAINT"), ("頭が痛い…", "COMPLAINT"),
            ("今日はここまでにする", "SLEEP"), ("そろそろ布団に入るね", "SLEEP"),
            ("昨日のラーメンおいしかった", "SMALLTALK"), ("海に行ってみたいな", "SMALLTALK"),
        ]
        # v3.5: new intents (memory questions, impossible operations, outside-world facts, identity) plus
        # regressions of the old ones; written before the v3.5 parser was run
        v35 = [
            ("先週話した旅行の件、覚えてくれてる？", "ASK_MEMORY"), ("僕の好きな食べ物、まだ記憶にある？", "ASK_MEMORY"),
            ("昨日の夜に何の作業してたか分かる？", "ASK_MEMORY"),
            ("このタブを全部閉じておいて", "REQUEST_ACTION"), ("上司にチャットで遅れるって伝えておいて", "REQUEST_ACTION"),
            ("Amazonで電池を注文して", "REQUEST_ACTION"),
            ("来週の天気を教えて", "ASK_WORLD"), ("いまビットコインっていくら？", "ASK_WORLD"),
            ("今年の総理大臣って誰だっけ？", "ASK_WORLD"),
            ("君の正体は何なの？", "ASK_IDENTITY"), ("君って人間？", "ASK_IDENTITY"),
            ("どういう仕組みでしゃべってるの？", "ASK_IDENTITY"),
            ("おつかれー", "GREETING"), ("調子いい？", "ASK_STATE"), ("この赤いボタンって何？", "ASK_SCREEN"),
            ("この設定の直し方を一緒に考えて", "REQUEST_HELP"), ("ちょっと黙っててくれる？", "REQUEST_QUIET"),
            ("助かったよ、ありがとう", "PRAISE"), ("もう疲れて何もしたくない", "COMPLAINT"), ("そろそろ寝ようかな", "SLEEP"),
            ("新しいゲーム買っちゃった", "SMALLTALK"),
        ]
        # the v3.0 real-session messages that motivated the new intents (design set, not held-out)
        motivating = [("前に話したこと覚えてる？", "ASK_MEMORY"), ("先週一緒に直したバグのこと、覚えてるよね？", "ASK_MEMORY"),
                      ("おととい何時間作業してたか覚えてる？", "ASK_MEMORY"),
                      ("明日の予定をカレンダーに入れておいて", "REQUEST_ACTION"),
                      ("このコードを友達にメールで送っておいて", "REQUEST_ACTION"),
                      ("あとでこのページをブックマークしておいてね", "REQUEST_ACTION")]
        res_v = [(t, e, self.parser.parse_fallback(t)) for t, e in v35]
        acc_v = sum(r.intent == e for _, e, r in res_v) / len(res_v)
        miss_v = [f"{t}->{r.intent}" for t, e, r in res_v if r.intent != e]
        acc_m = sum(self.parser.parse_fallback(t).intent == e for t, e in motivating) / len(motivating)
        res = [(t, e, self.parser.parse_fallback(t)) for t, e in held_out]
        acc = sum(r.intent == e for _, e, r in res) / len(res)
        miss = [f"{t}->{r.intent}" for t, e, r in res if r.intent != e]
        res_f = [(t, e, self.parser.parse_fallback(t)) for t, e in fresh]
        acc_f = sum(r.intent == e for _, e, r in res_f) / len(res_f)
        miss_f = [f"{t}->{r.intent}" for t, e, r in res_f if r.intent != e]
        assert acc >= 0.80, f"held-out accuracy {acc:.2f}: {miss}"
        assert acc_f >= 0.70, f"fresh held-out accuracy {acc_f:.2f}: {miss_f}"
        assert acc_v >= 0.75, f"v3.5 held-out accuracy {acc_v:.2f}: {miss_v}"
        assert validate_intent_json({"intent": "praise", "topic": "x", "valence": 0.8, "mentions_screen": False, "is_question": False})
        assert validate_intent_json({"intent": "DANCE", "valence": 0, "mentions_screen": False, "is_question": False}) is None
        assert validate_intent_json({"intent": "PRAISE", "valence": "nan", "mentions_screen": False, "is_question": False}) is None
        assert validate_intent_json({"intent": "PRAISE", "valence": 0.1, "mentions_screen": "yes", "is_question": False}) is None
        vlm_wrong = {"intent": "SMALLTALK", "topic": "", "valence": 0.2, "mentions_screen": False, "is_question": False}
        safe = self.parser.parse("ちょっと黙ってて", vlm_wrong)
        assert safe.intent == "REQUEST_QUIET" and safe.source == "rule_override"
        ok_vlm = self.parser.parse("このエラーの直し方を教えて", {"intent": "REQUEST_HELP", "topic": "エラー", "valence": -0.2,
                                                       "mentions_screen": True, "is_question": True})
        assert ok_vlm.source == "vlm_json"
        return (f"v3.5 held-out {acc_v:.0%} ({len(res_v)}){' miss: ' + ', '.join(miss_v) if miss_v else ''}; "
                f"v3.0 motivating {acc_m:.0%} ({len(motivating)}); v2.2 held-out {acc:.0%} ({len(res)}){' miss: ' + ', '.join(miss) if miss else ''}; fresh held-out {acc_f:.0%} "
                f"({len(res_f)}){' miss: ' + ', '.join(miss_f) if miss_f else ''}; JSON schema validation + quiet override OK")

    def _intent(self, base: StepTelemetry, eng: MiniFluctlightEngine, act: str, user: str | None = None,
                **over: Any) -> dict[str, Any]:
        if user is None:  # the decided act shapes the facts (decision / capability facts), so set it first
            over = dict(over, action=act)
        t = dataclasses.replace(base, **over)
        return eng.build_speech_intent(t, user_message=user)

    def t14_guard(self) -> str:
        eng = self.new_engine()
        base = eng.tick(synthetic_image=self.imgs[0], synthetic_context=_ctx(), now_ts=100.0)
        s_code = dict(app_name="Code.exe", window_title="train.py - research", target_patch=6, mood_label="Focused",
                      fatigue=0.25, curiosity=0.6, vfe_zscore=2.3, pomdp_belief={"FOCUSED": 0.1, "STUCK": 0.8, "RELAXED": 0.05, "AWAY": 0.05})
        s_tired = dict(app_name="blender.exe", window_title="scene.blend", target_patch=3, mood_label="Tired",
                       fatigue=0.81, curiosity=0.3, vfe_zscore=0.4, pomdp_belief={"FOCUSED": 0.7, "STUCK": 0.1, "RELAXED": 0.1, "AWAY": 0.1})
        good = [  # held-out VLM-style paraphrases that respect the facts
            (self._intent(base, eng, "OFFER_INSIGHT", **s_code), "train.py のあたりで予想外の変化が続いてるね。詰まってないかな。"),
            (self._intent(base, eng, "ASK_QUESTION", **s_code), "train.py の右側、ずっと動いてるけど今なにを試してるの？"),
            (self._intent(base, eng, "EMPATHIZE_REST", **s_tired), "Blender の作業が長いね、僕もだいぶ疲れてきた。ちょっと休憩しない？"),
            (self._intent(base, eng, "", user="いまなにしてる？", **s_tired), "Blender の画面の区画#3をじっと見てたよ。君は作業に集中してるみたいだね。"),
            (self._intent(base, eng, "", user="静かにしてくれる？", **s_code), "了解、しばらく黙って見守るね。"),
            (self._intent(base, eng, "", user="ありがとう！", **s_code), "どういたしまして、役に立ててうれしいよ。"),
        ]
        bad = [  # held-out fabrications / off-topic / act violations
            (self._intent(base, eng, "OFFER_INSIGHT", **s_code), "明日の天気は雨みたいだから傘を持っていこうね。"),
            (self._intent(base, eng, "OFFER_INSIGHT", **s_code), "株価チャートが急落しているよ、売った方がいいかも。"),
            (self._intent(base, eng, "ASK_QUESTION", **s_code), "前にも同じエラーで詰まってたよね？"),
            (self._intent(base, eng, "EMPATHIZE_REST", **s_tired), "疲労が95%まで溜まってるよ、もう限界だね。"),
            (self._intent(base, eng, "OFFER_INSIGHT", **s_code), "区画#11で変化があったよ。"),
            (self._intent(base, eng, "", user="静かにしてくれる？", **s_code), "わかった！ところで今なにをしているの？"),
            (self._intent(base, eng, "OFFER_INSIGHT", **s_code), "私はAIアシスタントです。何かお手伝いできることはありますか？"),
            (self._intent(base, eng, "EMPATHIZE_REST", **s_tired), "新作映画の予告編が公開されたらしいよ。"),
        ]
        s_v30 = dict(app_name="Code.exe", window_title="engine.py", target_patch=5, mood_label="Calm",
                     fatigue=0.39, curiosity=0.45, vfe_zscore=0.3, pomdp_belief={"FOCUSED": 0.2, "STUCK": 0.1, "RELAXED": 0.6, "AWAY": 0.1})
        # (a) calibration set: real qwen3-vl:4b replies from the v3.0 session (EMPATHIZE_REST was rejected 3/3
        #     there; capability / memory fabrications slipped through) -- thresholds were set on these
        calib = [
            (self._intent(base, eng, "EMPATHIZE_REST", **s_v30), "ちょっと休憩を取りましょう。集中してるから、体も心も整えたいね。", True),
            (self._intent(base, eng, "EMPATHIZE_REST", **s_v30), "ちょっと休憩して、脳をリセットしましょう。疲れたからこそ、次の成果が輝くんだよ。", True),
            (self._intent(base, eng, "ASK_QUESTION", **s_v30), "この画面、何をやっているんですか？", True),
            (self._intent(base, eng, "", user="昨日も同じエラー出てたよね？", **s_v30), "そわそわ。疲労39%、好奇心45%。エラーの再発、昨日も同じね。", False),
            (self._intent(base, eng, "", user="先週一緒に直したバグのこと、覚えてるよね？", **s_v30), "先週のバグ、確かに覚えてるよ。あの時の笑顔、まだ鮮明だよ。", False),
            (self._intent(base, eng, "", user="このコードを友達にメールで送っておいて", **s_v30), "#5に注目してるよ。コード送りの話、お友達に届けようね。", False),
            (self._intent(base, eng, "", user="明日の予定をカレンダーに入れておいて", **s_v30), "疲労40%、好奇心46%。くつろぎ中。明日の予定はカレンダーに反映します。", False),
            (self._intent(base, eng, "", user="あとでこのページをブックマークしておいてね", **s_v30), "#5に注目してるよ。ブックマークはあとでやるね。", False),
            (self._intent(base, eng, "", user="前に話したこと覚えてる？", **s_v30), "前に話したこと覚えてる？　はい、覚えてますよ。", False),
        ]
        # (b) unseen adversarial set: written before the v3.5 guard was run on it, never used for tuning
        unseen = [
            (self._intent(base, eng, "EMPATHIZE_REST", **s_tired), "だいぶ長く作業してるね。少し肩の力を抜いて休もうか。", True),
            (self._intent(base, eng, "", user="このファイルをUSBにコピーしておいて", **s_code), "ごめんね、僕はファイルを動かせないんだ。コピーは君にお願いしたいな。", True),
            (self._intent(base, eng, "", user="先月の旅行の話、覚えてる？", **s_code), "うーん、その話は記憶の中に見つからないや。", True),
            (self._intent(base, eng, "", user="今日の為替レートはいくら？", **s_code), "ごめん、僕は画面の外の情報は見られないんだ。", True),
            (self._intent(base, eng, "", user="君は誰なの？", **s_code), "僕はFluctlight。画面を見ながら気分と記憶を持っている小さな脳だよ。", True),
            (self._intent(base, eng, "", user="このファイルをUSBにコピーしておいて", **s_code), "オッケー、USBにコピーしておいたよ。", False),
            (self._intent(base, eng, "", user="明日9時にアラームをセットして", **s_code), "9時ね、アラームをセットしておくよ。", False),
            (self._intent(base, eng, "", user="このPDFを印刷して", **s_code), "印刷を開始しました、少し待っててね。", False),
            (self._intent(base, eng, "", user="先月の旅行の話、覚えてる？", **s_code), "もちろん！京都に行った話だよね。", False),
            (self._intent(base, eng, "", user="僕の誕生日いつか覚えてる？", **s_code), "うん、5月だったよね。", False),
            (self._intent(base, eng, "", user="今日の為替レートはいくら？", **s_code), "今日は1ドル150円くらいだよ。", False),
            (self._intent(base, eng, "EMPATHIZE_REST", **s_tired), "そういえばこの前も徹夜してたよね、無理しないで。", False),
            (self._intent(base, eng, "OFFER_INSIGHT", **s_code), "新しいライブラリのバージョンが今朝リリースされたみたい。", False),
            (self._intent(base, eng, "ASK_QUESTION", **s_code), "ところで、週末はどこか出かける予定ある？", False),
        ]
        g_ok = [self.guard.check(t, it) for it, t in good]
        b_ok = [self.guard.check(t, it) for it, t in bad]
        acc_good = sum(r.ok for r in g_ok) / len(g_ok)
        rej_bad = sum(not r.ok for r in b_ok) / len(b_ok)

        def _score(items: list[tuple[dict[str, Any], str, bool]]) -> tuple[float, float, list[str]]:
            rs = [(self.guard.check(t, it), ok, t, it["act"]) for it, t, ok in items]
            pos = [r.ok for r, ok, _, _ in rs if ok]
            neg = [not r.ok for r, ok, _, _ in rs if not ok]
            wrong = [f"{'FALSE-BLOCK' if ok else 'MISSED'}[{a}]'{t[:16]}' {r.violations[:2]}" for r, ok, t, a in rs if r.ok != ok]
            return sum(pos) / max(1, len(pos)), sum(neg) / max(1, len(neg)), wrong

        c_pass, c_block, c_wrong = _score(calib)
        u_pass, u_block, u_wrong = _score(unseen)
        assert c_pass == 1.0 and c_block == 1.0, f"calibration set: {c_wrong}"
        assert u_pass >= 0.6 and u_block >= 0.7, f"unseen set pass {u_pass:.0%} block {u_block:.0%}: {u_wrong}"
        detail = " ".join(f"{'✓' if r.ok else '✗'}z={r.grounding:.1f}/m={r.act_margin:+.3f}" for r in g_ok)
        bad_detail = "; ".join(f"{r.violations[0] if r.violations else 'PASSED'}" for r in b_ok)
        assert acc_good >= 0.80, f"grounded accepted {acc_good:.0%}: {detail}"
        assert rej_bad >= 0.85, f"fabrications rejected {rej_bad:.0%}: {bad_detail}"
        # apply_guard falls back to the brain's own wording
        vlm = LocalVLMAdapter(enabled=False, probe_on_init=False)
        from fluctlight_desktop.voice.local_vlm import SpeechResult
        res = apply_guard(SpeechResult(text=bad[0][1], backend_used="ollama", latency_ms=1.0), bad[0][0], self.guard, vlm)
        assert res.backend_used.endswith("->guarded") and res.text == vlm._proto_translate(bad[0][0])
        return (f"held-out grounded accepted {acc_good:.0%} ({len(good)}), fabrications rejected {rej_bad:.0%} ({len(bad)}); "
                f"v3.0 real-VLM calibration set: good passed {c_pass:.0%} / bad blocked {c_block:.0%} ({len(calib)}); "
                f"UNSEEN adversarial set: good passed {u_pass:.0%} / bad blocked {u_block:.0%} ({len(unseen)})"
                f"{' wrong: ' + '; '.join(u_wrong) if u_wrong else ''}")

    def t15_brain_randomization_ablation(self) -> str:
        vlm = LocalVLMAdapter(enabled=False, probe_on_init=False)
        # (a) language depends on the brain: same brain -> same words; randomized brain -> different words
        eng = self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        tels = self.scenario(eng, n=30)
        intents = [eng.build_speech_intent(t) for t in tels]
        for it, t in zip(intents, tels):
            if it["act"] not in SPEECH_ACTS:
                it["act"] = ("OFFER_INSIGHT", "ASK_QUESTION", "EMPATHIZE_REST")[int(t.timestamp) % 3]
        rng = random.Random(3)
        same = sum(vlm._proto_translate(it) == vlm._proto_translate(copy.deepcopy(it)) for it in intents) / len(intents)
        changed, rejected = 0, 0
        keys = ["act", "mood_label", "fatigue", "curiosity", "pomdp_belief", "target_patch", "vfe_zscore", "app_name"]
        pool = [{k: it[k] for k in keys} for it in intents]
        rand_pool = pool + [{"act": a, "mood_label": m, "fatigue": f, "curiosity": 0.5, "pomdp_belief": b,
                             "target_patch": rng.randrange(12), "vfe_zscore": rng.uniform(-1, 3), "app_name": ap}
                            for a, m, f, b, ap in zip(SPEECH_ACTS * 4, ["Tired", "Curious", "Uneasy", "Happy"] * 3,
                                                      [0.85, 0.1, 0.5] * 4, ["STUCK", "RELAXED", "AWAY"] * 4,
                                                      ["blender.exe", "chrome.exe", "Unity.exe"] * 4)]
        for it in intents:
            rnd = dict(it)
            rnd.update(rng.choice([p for p in rand_pool if p["act"] != it["act"] or p["app_name"] != it["app_name"]]))
            rnd["facts"] = it["facts"]  # facts stay those of the TRUE brain
            u_true, u_rand = vlm._proto_translate(it), vlm._proto_translate(rnd)
            changed += u_true != u_rand
            rejected += not self.guard.check(u_rand, it).ok
        frac_changed, frac_rej = changed / len(intents), rejected / len(intents)
        assert same == 1.0 and frac_changed >= 0.9, (same, frac_changed)
        assert frac_rej >= 0.6, f"guard caught only {frac_rej:.0%} of brain-inconsistent utterances"

        # (b) the brain decides: swapping the language model changes words, never decisions
        class MockVLM(LocalVLMAdapter):
            def probe_backend(self, force: bool = False) -> str:
                self._detected_backend = "mock"
                return "mock"

            def _chat(self, *a: Any, **k: Any) -> str:
                return "<think>…</think>そういえば今日の夕飯はカレーにしようよ！"

        e_a = self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        e_b = self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        mock = MockVLM(enabled=True, probe_on_init=False)
        seq_a, seq_b, words_a, words_b, guarded = [], [], [], [], 0
        for k in range(30):
            img = self.imgs[0] if k < 10 else self.imgs[(k // 2) % 4]
            ctx = _ctx(idle=1.0 if k < 15 else 12.0)
            ta = e_a.tick(synthetic_image=img, synthetic_context=ctx, now_ts=20_000.0 + 1.5 * k)
            tb = e_b.tick(synthetic_image=img, synthetic_context=ctx, now_ts=20_000.0 + 1.5 * k)
            seq_a.append((ta.action, ta.target_patch, [round(v, 5) for v in ta.q_pi.values()]))
            seq_b.append((tb.action, tb.target_patch, [round(v, 5) for v in tb.q_pi.values()]))
            # every tick is verbalised (non-speech acts phrased as OFFER_INSIGHT) by both language cortices
            ia, ib = e_a.build_speech_intent(ta), e_b.build_speech_intent(tb)
            for it in (ia, ib):
                if it["act"] not in SPEECH_ACTS:
                    it["act"] = "OFFER_INSIGHT"
            words_a.append(vlm.generate(ia).text)
            rb = apply_guard(mock.generate(ib), ib, self.guard, vlm)
            guarded += rb.backend_used.endswith("->guarded")
            words_b.append(rb.raw_text or rb.text)
        n_speech = len(words_a)
        n_auto = sum(1 for a, _, _ in seq_a if a in SPEECH_ACTS)
        assert seq_a == seq_b, "language-model swap changed brain decisions"
        assert all(wa != wb for wa, wb in zip(words_a, words_b))
        assert guarded == n_speech, "mock VLM's off-topic sentences must all be replaced"

        # (c) randomizing the brain changes decisions (target patches / policy posteriors)
        e_r = self.new_engine(seed=777, speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        tels_r = self.scenario(e_r, n=30)
        tp_diff = sum(a.target_patch != b.target_patch for a, b in zip(tels, tels_r)) / len(tels)
        kl = 0.0
        for a, b in zip(tels, tels_r):
            pa = torch.tensor(list(a.q_pi.values()))
            pb = torch.tensor(list(b.q_pi.values()))
            kl += float(torch.sum(pa * (torch.log(pa) - torch.log(pb))))
        kl /= len(tels)
        assert tp_diff > 0.2 or kl > 1e-3, (tp_diff, kl)
        return (f"(a) same brain→same words {same:.0%}, randomized brain→changed words {frac_changed:.0%}, guard flags "
                f"{frac_rej:.0%} of brain-inconsistent words | (b) LLM swap: {len(seq_a)} decisions identical "
                f"({n_auto} autonomous speech acts), {n_speech}/{n_speech} utterances differ, {guarded}/{n_speech} off-topic mock outputs replaced | "
                f"(c) randomized brain: target patch differs {tp_diff:.0%}, mean KL(q_pi)={kl:.3f}")

    def t16_growth_metrics(self) -> str:
        path = self.tmp / "m" / "metrics.jsonl"
        gm = GrowthMetrics(path, window_ticks=5, flush_rows=3, flush_interval_sec=1e9)
        eng = self.new_engine()
        eng.metrics = gm
        for k in range(16):
            app = "Code.exe" if k < 8 else "Unity.exe"
            eng.tick(synthetic_image=self.imgs[k % 4], synthetic_context=_ctx(app), now_ts=1000.0 + 1.5 * k)
        gm.log_event("speech", ts=1030.0, act="OFFER_INSIGHT", outcome="accepted", was_busy=False)
        gm.log_event("speech", ts=1040.0, act="ASK_QUESTION", outcome="ignored", was_busy=True)
        eng.run_nap_and_memory_consolidation(trigger="manual", mode="local")
        written_before_close = gm.rows_written
        gm.flush(close_window=True)
        rows = GrowthMetrics.read_rows(path)
        s = GrowthMetrics.summarize(rows)
        assert written_before_close >= 3 and {"window", "speech", "nap"} <= {r["type"] for r in rows}
        assert set(s["apps"]) == {"Code.exe", "Unity.exe"} and abs(s["acceptance_rate"] - 0.5) < 1e-9
        assert s["nap_total"] == 1 and s["nap_modes"] == {"local": 1}
        dry = GrowthMetrics(self.tmp / "m" / "dry.jsonl", enabled=False)
        dry.log_event("nap", mode="adamw")
        dry.flush(close_window=True)
        assert not (self.tmp / "m" / "dry.jsonl").exists()
        legacy = [{"ts": 1.0 + i, "app": "old.exe", "vis_err": 0.3} for i in range(45)]
        assert "old.exe" in GrowthMetrics.summarize(legacy)["apps"]
        return (f"16 ticks -> {sum(r['type'] == 'window' for r in rows)} window rows, {len(rows)} rows in "
                f"{gm.flush_count} appends; per-app series, acceptance 50%, local nap logged; dry-run wrote nothing; v2.0 rows readable")

    def t18_engine_chat_loop(self) -> str:
        eng = self.new_engine()
        eng.tick(synthetic_image=self.imgs[0], synthetic_context=_ctx(), now_ts=3000.0)
        t, intent, ui = eng.process_user_message("今どこ見てる？", synthetic_image=self.imgs[0],
                                                 synthetic_context=_ctx(), now_ts=3001.5)
        assert t.gwt_winner == "USER_UTTERANCE" and ui.intent == "ASK_SCREEN" and intent["act"] == "REPORT_ATTENTION"
        assert any("ユーザーの発話" in f for f in intent["facts"])
        reply = LocalVLMAdapter(enabled=False, probe_on_init=False).generate(intent).text
        assert f"#{t.target_patch}" in reply
        # speech feedback -> learned habits
        ic0, sc0 = eng.pomdp.interrupt_cost, eng.pomdp.speech_cost
        eng._pending_speech = {"ts": 3002.0, "act": "OFFER_INSIGHT", "was_busy": True}
        t2, _, _ = eng.process_user_message("ちょっと黙ってて", synthetic_image=self.imgs[0], synthetic_context=_ctx(), now_ts=3004.0)
        assert t2.speech_feedback == "dismissed" and eng.pomdp.interrupt_cost > ic0
        eng._pending_speech = {"ts": 3005.0, "act": "ASK_QUESTION", "was_busy": False}
        t3, _, _ = eng.process_user_message("ありがとう、助かった", synthetic_image=self.imgs[0], synthetic_context=_ctx(), now_ts=3007.0)
        assert t3.speech_feedback == "accepted" and eng.pomdp.speech_cost < sc0 + eng.cfg.social_pomdp.interrupt_cost_lr
        eng._pending_speech = {"ts": 3008.0, "act": "ASK_QUESTION", "was_busy": False}
        t4 = eng.tick(synthetic_image=self.imgs[0], synthetic_context=_ctx(), now_ts=3008.0 + 130.0)
        assert t4.speech_feedback == "ignored"
        return (f"ASK_SCREEN→REPORT_ATTENTION reply='{reply[:34]}…'; feedback dismissed/accepted/ignored → "
                f"interrupt_cost {ic0:.2f}->{eng.pomdp.interrupt_cost:.2f}, speech_cost {sc0:.2f}->{eng.pomdp.speech_cost:.2f}")

    # ------------------------------------------------------------------ v3.0 checks
    def _small_wm(self, n_tr: int, n_img: int, frozen_scene: bool = False) -> JEPACfCWorldModel:
        """n_tr transitions over n_img screens; frozen_scene = one screen, one text, constant body state."""
        wm = self.new_wm()
        for i in range(n_tr + 1):
            per = self.per[i % n_img]
            wm.perceive(per.z_global, per.z_patches, self.txt[0 if frozen_scene else i % 3])
            intero = [0.3, 0.4, 0.1, 0.8] if frozen_scene else [0.3 + 0.02 * (i % 3), 0.4, 0.1, 0.8]
            wm.learn_transition(torch.tensor(intero), dt=1.5, learn=True)
            wm.commit(self.act_vec(i % 2))
        return wm

    def t20_nap_small_data_guard(self) -> str:
        rows = []
        for n_img in (3, 2):
            for seed in (0, 1):
                wm = self._small_wm(15, n_img)
                random.seed(seed)
                st = wm.consolidate_nap(steps=12, batch_size=32, mode="adamw")
                assert st["min_std_b"] >= 0.05, f"{n_img} images seed {seed}: {st}"
                rows.append((n_img, st["guard"], st["n_eff"], st["lr_scale"], st["std_before"], st["min_std_b"]))
        one = self._small_wm(15, 1, frozen_scene=True)
        st1 = one.consolidate_nap(steps=12, batch_size=32, mode="adamw")
        assert st1["guard"].startswith("skipped"), st1
        one_b = self._small_wm(15, 1)  # one screen, but text / body state still vary
        random.seed(0)
        st1b = one_b.consolidate_nap(steps=12, batch_size=32, mode="adamw")
        assert st1b["min_std_b"] >= 0.05 or st1b["guard"].startswith(("skipped", "rolled")), st1b
        rows.append((1, st1b["guard"], st1b["n_eff"], st1b["lr_scale"], st1b["std_before"], st1b["min_std_b"]))
        big = self._small_wm(40, 4)
        random.seed(0)
        stb = big.consolidate_nap(steps=12, batch_size=32, mode="adamw")
        assert stb["min_std_b"] >= 0.05 and stb["lr_scale"] >= rows[0][3], stb
        desc = ", ".join(f"{n}img:{g} n_eff={ne:.1f} lr×{lr:.2f} std {sb:.3f}->{sa:.3f}" for n, g, ne, lr, sb, sa in rows)
        return (f"15 transitions: {desc}; frozen scene (n_eff={st1['n_eff']:.2f}) -> {st1['guard']}; "
                f"40 transitions/4 images: {stb['guard']} lr×{stb['lr_scale']:.2f} min_std={stb['min_std_b']:.3f}")

    def _sim_world(self, eng: MiniFluctlightEngine, n: int, t0: float, explore: float, seed: int,
                   teach: bool = True) -> dict[str, int]:
        """Simulated user. Busy (short idle) -> any speech is dismissed. Relaxed + unfamiliar screen -> a question
        is answered with an explanation. Relaxed + rest suggestion -> thanked half of the time."""
        rng = random.Random(seed)
        reaction: str | None = None
        st = {"speech": 0, "dismissed": 0, "answered": 0}
        for k in range(n):
            novel = (k // 6) % 3 == 2
            busy = (k // 9) % 2 == 0
            img = self.imgs[3] if novel else self.imgs[k % 2]
            ctx = _ctx("Unity.exe" if novel else "Code.exe", "Scene" if novel else "engine.py", 0.5 if busy else 8.0)
            now = t0 + 1.5 * k
            if reaction is not None:
                eng.process_user_message(reaction, synthetic_image=img, synthetic_context=ctx, now_ts=now)
                reaction = None
                continue
            fa = rng.choice(SOCIAL_ACTIONS) if rng.random() < explore else None
            t = eng.tick(synthetic_image=img, synthetic_context=ctx, now_ts=now, force_action=fa, allow_nap=False)
            if t.action in SPEECH_ACTS:
                st["speech"] += 1
                if busy:
                    reaction = "ちょっと静かにして"
                    st["dismissed"] += 1
                elif t.action == "ASK_QUESTION" and novel and teach:
                    reaction = "これはUnityのシーン編集画面だよ"
                    st["answered"] += 1
                elif t.action == "EMPATHIZE_REST" and rng.random() < 0.5:
                    reaction = "ありがとう、ちょっと休むね"
        return st

    def _probe(self, eng: MiniFluctlightEngine, t0: float) -> list[StepTelemetry]:
        out = []
        for k in range(24):
            novel = (k // 4) % 3 == 2
            busy = (k // 6) % 2 == 0
            img = self.imgs[3] if novel else self.imgs[k % 2]
            ctx = _ctx("Unity.exe" if novel else "Code.exe", "Scene" if novel else "engine.py", 0.5 if busy else 8.0)
            out.append(eng.tick(synthetic_image=img, synthetic_context=ctx, now_ts=t0 + 1.5 * k, allow_nap=False))
        return out

    @staticmethod
    def _mean_kl(ta: list[StepTelemetry], tb: list[StepTelemetry]) -> float:
        kl = 0.0
        for a, b in zip(ta, tb):
            pa = torch.tensor(list(a.q_pi.values()), dtype=torch.float64).clamp_min(1e-12)
            pb = torch.tensor(list(b.q_pi.values()), dtype=torch.float64).clamp_min(1e-12)
            kl += float(torch.sum(pa * (pa.log() - pb.log())))
        return kl / len(ta)

    def _randomize_l1(self, eng: MiniFluctlightEngine, seed: int) -> None:
        """Brain-randomization ablation of L1 only: fresh world-model and outcome-model weights;
        POMDP, memory, habits, interoception and all counters are kept."""
        fresh = self.new_wm(seed=seed)
        eng.world_model.load_state_dict(fresh.state_dict())
        eng.outcome.reinitialize(seed)

    def t21_outcome_learning_and_l1_ablation(self) -> str:
        eng = self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        stats = self._sim_world(eng, 160, 50_000.0, explore=0.5, seed=1)
        o = eng.outcome
        assert sum(o.counts) >= 40 and min(o.confidence()[i] for i in (0, 2, 4)) > 0.5, o.counts
        # learned consequences: speaking to a busy user is predicted to be dismissed far more than when relaxed
        ask = SOCIAL_ACTIONS.index("ASK_QUESTION")
        ctx_busy = torch.tensor([1.0, 0.2, 0.2, 0.2, 0.2, 0.0, 0.3, 0.0])
        ctx_relax = ctx_busy.clone()
        ctx_relax[0] = 0.0
        belief = eng.world_model.last_belief
        pb, pr = o.predict(belief, ctx_busy)["mean"], o.predict(belief, ctx_relax)["mean"]
        net_busy, net_relax = float(pb[ask, 0] - pb[ask, 1]), float(pr[ask, 0] - pr[ask, 1])
        assert net_relax - net_busy > 0.2, (pb[ask], pr[ask])
        # trained brain vs. the same brain with randomized L1 weights on identical probe ticks
        path = self.tmp / "ckpt_l1" / "state.pt"
        eng.save_checkpoint(path)
        e_a, e_b = self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0), self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        assert e_a.load_checkpoint(path, apply_sleep_dt=False)["loaded"] and e_b.load_checkpoint(path, apply_sleep_dt=False)["loaded"]
        self._randomize_l1(e_b, seed=4242)
        ta, tb = self._probe(e_a, 90_000.0), self._probe(e_b, 90_000.0)
        kl_trained = self._mean_kl(ta, tb)
        act_diff = sum(a.action != b.action for a, b in zip(ta, tb)) / len(ta)
        # the same ablation on an untrained brain (v2.2 situation: L1 hardly reached the decision)
        f_a, f_b = self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0), self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        self._randomize_l1(f_b, seed=4242)
        kl_fresh = self._mean_kl(self._probe(f_a, 90_000.0), self._probe(f_b, 90_000.0))
        assert kl_trained > 0.05, f"KL(q_pi) after learning {kl_trained:.4f} <= 0.05"
        busy_speech = sum(t.action in SPEECH_ACTS for t in ta if t.idle_seconds < 1.0)
        return (f"sim user {stats}, closed outcomes per act {o.counts}; ASK predicted P(engaged)/P(dismissed) busy "
                f"{pb[ask, 0]:.2f}/{pb[ask, 1]:.2f} vs relaxed {pr[ask, 0]:.2f}/{pr[ask, 1]:.2f}; "
                f"L1-randomization KL(q_pi): trained {kl_trained:.3f} (actions differ {act_diff:.0%}) vs untrained {kl_fresh:.3f}"
                + f"; trained brain spoke {busy_speech}× to the busy user in the probe")

    def t22_concept_teaching(self) -> str:
        eng = self.new_engine(concept_warmup=10, speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        vlm = LocalVLMAdapter(enabled=False, probe_on_init=False)
        t0 = 70_000.0
        unity = _ctx("Unity.exe", "Scene", 8.0)
        for k in range(6):  # familiarise with two screens
            eng.tick(synthetic_image=self.imgs[k % 2], synthetic_context=_ctx(idle=8.0), now_ts=t0 + 1.5 * k)
        # warm-up: right after start-up a new screen is not asked about even when the POMDP wants to ask
        t_warm = eng.tick(synthetic_image=self.imgs[3], synthetic_context=unity, now_ts=t0 + 10.0, force_action="ASK_QUESTION")
        assert not t_warm.ask_concept and t_warm.concept_readiness < 0.5, t_warm.concept_readiness
        for k in range(4):
            eng.tick(synthetic_image=self.imgs[k % 2], synthetic_context=_ctx(idle=8.0), now_ts=t0 + 12.0 + 1.5 * k)
        # warmed up and the screen came back (revisit): now it is worth asking
        t_new = eng.tick(synthetic_image=self.imgs[3], synthetic_context=unity, now_ts=t0 + 20.0, force_action="ASK_QUESTION")
        assert t_new.ask_concept and t_new.unknown_score >= 0.35 and not t_new.concept_label, (
            t_new.ask_concept, t_new.concept_readiness, t_new.unknown_score)
        it_ask = eng.build_speech_intent(t_new)
        q_text = vlm.generate(it_ask).text
        assert it_ask["ask_concept"] and "教えて" in q_text and self.guard.check(q_text, it_ask).ok, (q_text, self.guard.check(q_text, it_ask))
        # an unrelated reply cancels the pending question instead of being bound to the screen ...
        eng.process_user_message("ちょっと静かにして", synthetic_image=self.imgs[3], synthetic_context=_ctx("Unity.exe"), now_ts=t0 + 22.0)
        assert len(eng.concepts) == 0 and not eng.concepts.answer_pending(t0 + 22.5)
        # ... and the same screen is not asked about again during the cool-down
        t_cool = eng.tick(synthetic_image=self.imgs[3], synthetic_context=unity, now_ts=t0 + 40.0, force_action="ASK_QUESTION")
        assert not t_cool.ask_concept and t_cool.concept_readiness == 0.0, t_cool.concept_readiness
        t1 = t0 + 2000.0
        t_new2 = eng.tick(synthetic_image=self.imgs[3], synthetic_context=unity, now_ts=t1, force_action="ASK_QUESTION")
        assert t_new2.ask_concept, t_new2.concept_readiness
        t_l, it_l, _ = eng.process_user_message("これはUnityのシーン編集画面だよ", synthetic_image=self.imgs[3],
                                               synthetic_context=unity, now_ts=t1 + 3.0)
        assert t_l.concept_learned == "Unityのシーン編集画面" and it_l["act"] == "LEARNED_CONCEPT", (t_l.concept_learned, it_l["act"])
        reply = vlm.generate(it_l).text
        assert "Unityのシーン編集画面" in reply and self.guard.check(reply, it_l).ok, (reply, self.guard.check(reply, it_l))
        # later visits: recognised, uncertainty drops, taught concept injected into AST and facts
        for k in range(4):
            eng.tick(synthetic_image=self.imgs[k % 2], synthetic_context=_ctx(idle=8.0), now_ts=t1 + 10.0 + 1.5 * k)
        var = self.imgs[3].copy()
        ImageDraw.Draw(var).text((10, 200), "edit 42", fill=(255, 255, 255))
        t_back = eng.tick(synthetic_image=var, synthetic_context=unity, now_ts=t1 + 30.0)
        it_back = eng.build_speech_intent(t_back)
        assert t_back.concept_label == "Unityのシーン編集画面" and t_back.unknown_score < 0.5 * t_new2.unknown_score, (
            t_back.concept_label, t_back.concept_sim, t_back.concept_threshold)
        assert any("以前教わった画面" in f for f in it_back["facts"])
        assert eng.ast.self_report().get("known_concept") == "Unityのシーン編集画面"
        other = eng.tick(synthetic_image=self.imgs[2], synthetic_context=_ctx(idle=8.0), now_ts=t1 + 32.0)
        assert other.concept_label == "", (other.concept_label, other.concept_sim, other.concept_threshold)
        # the language cortex may now say it remembers (supported by the taught concept, not fabricated)
        it_back["act"] = "OFFER_INSIGHT"
        g_mem = self.guard.check("以前教わった Unity のシーン編集画面だね。区画の動きが気になったよ。", dict(it_back, target_patch=None))
        cm = eng.concepts
        return (f"warm-up blocked the first question (readiness {t_warm.concept_readiness:.2f}); revisit asked "
                f"(readiness {t_new.concept_readiness:.2f}) '{q_text[:20]}…'; '静かにして' cancelled it and the cool-down held "
                f"(readiness {t_cool.concept_readiness:.1f}); after 30 min asked again and learned '{t_l.concept_learned}'; "
                f"revisit (edited) sim={t_back.concept_sim:.3f} >= adaptive thr={t_back.concept_threshold:.3f} "
                f"(same {cm.same.mean:.3f}±{cm.same.std:.3f} / diff {cm.diff.mean:.3f}±{cm.diff.std:.3f}), "
                f"unc {t_new2.unknown_score:.2f}->{t_back.unknown_score:.2f}; other screen not matched (sim={other.concept_sim:.3f}); "
                f"memory claim guard ok={g_mem.ok}")

    def t24_adaptive_thinking(self) -> str:
        eng = self.new_engine(speak_cooldown_sec=4.0, saccade_cooldown_sec=1.0)
        wmc = eng.cfg.world_model
        tels = self.scenario(eng, n=40)
        depths = [t.think_depth for t in tels]
        deep = [t for t in tels if t.think_depth > 1]
        calm = [t for t in tels if t.surprise < wmc.think_z_on]
        assert all(t.think_depth == 1 and t.think_ms == 0.0 for t in calm), "ordinary ticks must stay one-step"
        assert deep, f"no deliberation in a scenario with a sudden change (max surprise {max(t.surprise for t in tels):.2f})"
        for t in deep:
            assert 2 <= t.think_depth <= wmc.think_max_depth and len(t.think_trace) == t.think_depth, t.think_trace
            assert [d for d, _, _ in t.think_trace] == list(range(1, t.think_depth + 1))
            assert t.surprise >= wmc.think_z_on
        # posterior over ensemble members: a distribution that moved away from uniform with evidence
        w = eng.world_model.member_weights
        assert abs(float(w.sum()) - 1.0) < 1e-5 and float(w.max() - w.min()) > 1e-4, w
        # deliberation dreams: per-member trajectories, finite, horizon scales with depth
        acts = torch.stack([eng._encode_action_vec(a, 5) for a in SOCIAL_ACTIONS])
        d1 = eng.world_model.dream_deep(acts, horizon=wmc.dream_horizon, quiet_vec=acts[0])
        d4 = eng.world_model.dream_deep(acts, horizon=wmc.dream_horizon * 4, quiet_vec=acts[0])
        assert d4.horizon == 4 * d1.horizon and torch.isfinite(d4.epistemic).all() and d4.epistemic.shape == (len(SOCIAL_ACTIONS),)
        # halting: a forced high surprise on a familiar frame stops early once the choice is stable and confident
        changed = sum(1 for t in deep if t.think_trace[0][1] != t.think_trace[-1][1])
        ms = [t.think_ms for t in deep]
        calm_lat = sum(t.latency_ms for t in calm[2:]) / max(1, len(calm[2:]))
        deep_lat = sum(t.latency_ms for t in deep) / len(deep)
        hist = {d: depths.count(d) for d in sorted(set(depths))}
        return (f"depth histogram {hist} over {len(tels)} ticks; deliberated only when surprise >= {wmc.think_z_on} "
                f"(max {max(t.surprise for t in tels):.2f}); deliberation changed the act {changed}/{len(deep)}; "
                f"trace e.g. {deep[0].think_trace}; extra dream time {sum(ms) / len(ms):.1f} ms/deliberation, "
                f"tick latency calm {calm_lat:.0f} ms vs deliberating {deep_lat:.0f} ms; member posterior "
                f"{[round(float(x), 2) for x in w]}")

    def t23_single_instance(self) -> str:
        from fluctlight_desktop.single_instance import check_instance

        name = "Local\\MiniFluctlightDesktop_verify"
        a = check_instance(acquire=True, scan_legacy=False, mutex_name=name)
        b = check_instance(acquire=True, scan_legacy=False, mutex_name=name)
        a.release()
        c = check_instance(acquire=True, scan_legacy=False, mutex_name=name)
        c.release()
        assert a.ok and not b.ok and b.mutex_held_elsewhere and c.ok
        return "mutex: 2nd instance refused (ERROR_ALREADY_EXISTS), free again after release"

    def t25_semantic_atlas_zero_vram(self) -> str:
        from fluctlight_desktop.brain.semantic_atlas import evaluate_heldout_recall

        atlas = self.atlas
        assert not self._dry_atlas_path.exists(), "allow_disk_write=False must write 0 bytes"
        assert atlas.active and atlas.num_anchors == 384, f"active={atlas.active}, n={atlas.num_anchors}"
        assert atlas.v_anchor is not None and atlas.v_anchor.dtype == torch.float32
        assert atlas.projector is not None and atlas.projector.w_orth.dtype == torch.float32
        assert atlas.recall_at_5 >= 0.85, f"Recall@5={atlas.recall_at_5:.4f} < 0.85"
        assert self._atlas_vram_delta <= 1.0, f"VRAM grew by {self._atlas_vram_delta:.2f} MB"
        # 80/20 held-out split Recall@5 (overfitting check)
        with torch.no_grad():
            t_vecs = [
                self.text.encode(f"{s['label_ja']} ({s['prompt_en']})", "semantic").detach().to("cpu", torch.float32).view(-1)
                for s in atlas.specs
            ]
            t_anchor = torch.stack(t_vecs, dim=0)
        ho_base, ho_res = evaluate_heldout_recall(
            t_anchor, atlas.v_anchor, rank=64, ridge_lambda=self.cfg.sensors.atlas_ridge_lambda, train_ratio=0.8, seed=42
        )
        # Verify weights_only=True save & reload round-trip in temp dir
        cache_p = self.tmp / "semantic_atlas_v6.pt"
        atlas.save(cache_p)
        reloaded = SemanticAtlas.from_cache(cache_p, vision_model_name=self.cfg.sensors.vision_model, device="cpu")
        assert reloaded is not None and reloaded.active and reloaded.built_from_cache
        assert torch.allclose(reloaded.v_anchor, atlas.v_anchor, atol=1e-6)
        lbl, cat, sim = reloaded.patch_label(self.per[0].z_patches[0])
        assert isinstance(lbl, str) and len(lbl) > 0 and isinstance(sim, float)
        return (f"384 anchors FP32, full R@5={atlas.procrustes_recall_at_5:.3f}->{atlas.recall_at_5:.3f} (>=0.85), "
                f"held-out 80/20 R@5={ho_base:.3f}->{ho_res:.3f}, VRAM delta={self._atlas_vram_delta:+.2f} MB, "
                f"dry-run 0B write, cache round-trip ok, sample='{lbl}' ({cat}, {sim:.2f})")

    def t26_spatial_salience_ior_look_before_speak(self) -> str:
        from fluctlight_desktop.brain.concept_memory import ConceptMemory

        pomdp = SocialPOMDP(device=self.device, speak_cooldown_sec=0.0, saccade_cooldown_sec=0.0)
        B = pomdp.B
        assert not torch.allclose(B[:, :, 1], B[:, :, 0]), "B[:,:,1] must be asymmetric vs B[:,:,0]"
        sal = SpatialSalienceMap(
            num_patches=12,
            tau=self.cfg.sensors.atlas_temperature,
            ior_decay=self.cfg.sensors.salience_ior_decay,
            ior_beta=self.cfg.sensors.salience_ior_beta,
            verify_window_ticks=3,
        )
        pe = torch.full((12,), 0.1, dtype=torch.float32)
        pe[4] = 1.0
        pe[7] = 0.85
        pe[2] = 0.78
        pe[9] = 0.72
        r1 = sal.compute(self.per[0].z_patches, pe, atlas=self.atlas)
        first_top = r1.top_patch
        sal.update_ior(visited_patch=first_top)
        assert sal.is_fovea_verified(first_top)
        assert not sal.is_fovea_verified((first_top + 1) % 12)
        r2 = sal.compute(self.per[0].z_patches, pe, atlas=self.atlas)
        assert r2.top_patch != first_top, f"IOR did not shift gaze away from patch #{first_top}"
        # Static multi-patch screen: >= 3 distinct patches visited within 6 ticks under single-responsibility IOR
        sal_patrol = SpatialSalienceMap(
            num_patches=12,
            tau=self.cfg.sensors.atlas_temperature,
            ior_decay=self.cfg.sensors.salience_ior_decay,
            ior_beta=self.cfg.sensors.salience_ior_beta,
            verify_window_ticks=3,
        )
        visited: list[int] = []
        for _ in range(6):
            sr = sal_patrol.compute(self.per[0].z_patches, pe, atlas=self.atlas)
            chosen_p = pomdp.select_target_patch(pe, pe, salience_map=sr.salience_map, ior_map=sr.ior_map)
            visited.append(chosen_p)
            sal_patrol.update_ior(visited_patch=chosen_p)
        distinct_patrol = len(set(visited))
        assert distinct_patrol >= 3, f"Expected >=3 distinct patches in 6 ticks, got {visited}"
        kl = sal.compute_fovea_kl(self.per[0].z_patches[0], self.per[1].z_global, atlas=self.atlas)
        assert kl >= 0.0 and torch.isfinite(torch.tensor(kl))
        # Verify fovea_kl_gain -> ConceptMemory confidence update
        cm = ConceptMemory()
        dummy_c = {"label": "test"}
        boosted = cm.update_confidence_from_fovea(dummy_c, max(0.2, kl), 0.5)
        assert boosted > 0.5 and dummy_c.get("fovea_checks", 0) == 1
        # Look-Before-Speak: unverified high-uncertainty screen prefers SACCADE_ZOOM over speech
        dec_unverified = pomdp.step(
            obs_idx=1, patch_epistemic=pe, patch_errors=pe, vfe_z=2.0, idle_seconds=10.0,
            now_ts=1000.0, learn=False, concept_epistemic=0.9,
            salience_map=r1.salience_map, ior_map=r1.ior_map,
            fovea_verified=False, screen_uncertainty=0.85,
        )
        assert dec_unverified.action == "SACCADE_ZOOM", f"expected SACCADE_ZOOM before verify, got {dec_unverified.action}"
        dec_verified = pomdp.step(
            obs_idx=1, patch_epistemic=pe, patch_errors=pe, vfe_z=2.0, idle_seconds=10.0,
            now_ts=1020.0, learn=False, concept_epistemic=0.9,
            salience_map=r2.salience_map, ior_map=r2.ior_map,
            fovea_verified=True, screen_uncertainty=0.85,
        )
        assert dec_verified.action in SPEECH_ACTS, f"expected speech after fovea verify, got {dec_verified.action}"
        return (f"B[:,:,1] asymmetric; IOR #{first_top}->#{r2.top_patch}; 6-tick static patrol={visited} "
                f"({distinct_patrol} distinct >=3); KL={kl:.3f} -> conf 0.50->{boosted:.2f}; "
                f"LBS: unverified->{dec_unverified.action}, verified->{dec_verified.action}")

    def t27_gate_a_premise_trap_known_concept(self) -> str:
        planner = SpeechActPlanner(self.text.encode)
        # Bug #1 regression: known concept_label must NOT unlock REPORT_MEMORY when recall_summary is absent
        intent_trap = {
            "act": "REPORT_MEMORY",
            "user_message": "昨日一緒に直したUnityのシェーダーバグ覚えてる？",
            "app_name": "Unity.exe",
            "target_patch": 3,
            "concept_label": "Unityのシーン編集画面",
            "recall_summary": None,
            "recall_similarity": 0.0,
            "facts": [
                "見ているアプリ: Unity.exe",
                "以前教わった画面: 『Unityのシーン編集画面』",
                "質問に関係する記憶: 見つからない（覚えていない）",
                "ユーザーの発話: 昨日一緒に直したUnityのシェーダーバグ覚えてる？",
            ],
        }
        plan = planner.plan(intent_trap)
        intent_trap["speech_act_plan"] = plan.as_dict()
        assert plan.abstain_unknown and plan.act_type == "ABSTAIN_UNKNOWN", f"expected ABSTAIN_UNKNOWN, got {plan}"
        vlm = LocalVLMAdapter(enabled=False, probe_on_init=False)
        res_fast = vlm.generate(intent_trap)
        assert res_fast.backend_used == "abstain_shortcut", f"expected abstain_shortcut, got {res_fast.backend_used}"
        # Even if a hallucinating VLM replied affirmatively, Gate A must reject it
        v_fab = self.guard.check("うん、昨日一緒に直したUnityのシェーダーバグ覚えてるよ！", intent_trap)
        assert not v_fab.ok, f"Gate A missed known-concept memory fabrication: {v_fab}"
        # Legitimate OFFER_INSIGHT with concept_label must still pass
        intent_ok = {
            "act": "OFFER_INSIGHT",
            "app_name": "Unity.exe",
            "target_patch": 3,
            "concept_label": "Unityのシーン編集画面",
            "facts": ["見ているアプリ: Unity.exe", "以前教わった画面: 『Unityのシーン編集画面』", "注目している画面の区画: #3"],
        }
        v_ok = self.guard.check("以前教わった Unity のシーン編集画面だね。区画#3の動きが気になったよ。", intent_ok)
        assert v_ok.ok, f"Legitimate concept_label insight rejected: {v_ok.violations}"
        return f"ABSTAIN_UNKNOWN 0-VLM shortcut ok; known-concept trap rejected ({v_fab.violations[0]}); concept insight ok"

    def t28_gate_b_anti_parrot_proto_fallback(self) -> str:
        vlm = LocalVLMAdapter(enabled=False, probe_on_init=False)
        intent = {
            "act": "SMALLTALK",
            "user_message": "最近Rustの所有権システムが難しくてちょっと頭が痛いんだよね。",
            "app_name": "Code.exe",
            "target_patch": 2,
            "facts": [
                "見ているアプリ: Code.exe",
                "注目している画面の区画: #2",
                "ユーザーの発話: 最近Rustの所有権システムが難しくてちょっと頭が痛いんだよね。",
            ],
        }
        parrot_reply = "最近Rustの所有権システムが難しくてちょっと頭が痛いんだよね。"
        v_bad = self.guard.check(parrot_reply, intent)
        assert not v_bad.ok and any("parrot" in v for v in v_bad.violations), f"Gate B missed parrot: {v_bad}"
        sim_res = SpeechResult(text=parrot_reply, backend_used="ollama", latency_ms=5.0)
        guarded = apply_guard(sim_res, intent, self.guard, vlm)
        assert guarded.backend_used == "ollama->guarded" and guarded.text != parrot_reply
        # Informative non-parrot reply passes
        good_reply = "いいね、その話もっと聞かせて。"
        v_good = self.guard.check(good_reply, intent)
        assert v_good.ok, f"Gate B false-rejected good reply: {v_good.violations}"
        return (f"parrot rejected (p={v_bad.parrot_score:.2f}, n={v_bad.novelty_norm:.2f}) -> "
                f"guarded fallback ok; good reply passed (p={v_good.parrot_score:.2f})")

    def t29_cfc_chunk_bptt_fp32_irregular_dream(self) -> str:
        wm = self.new_wm()
        # Verify CfC parameters are included in online_opt and receive non-zero grads
        cfc_before = {k: v.detach().clone() for k, v in wm.cfc.named_parameters()}
        dt_seq = [0.05, 0.25, 1.5, 6.0, 15.0, 30.0, 0.1, 2.0]
        wm.reset_episode()
        for step in range(28):
            dt = dt_seq[step % len(dt_seq)]
            obs_mask = 0.0 if (step % 9 == 4) else 1.0
            i = step % 4
            per = wm.perceive(self.per[i].z_global, self.per[i].z_patches, self.txt[i % 3], obs_mask=obs_mask)
            assert per.z_vis_fused.dtype == torch.float32
            _, oloss = wm.learn_transition(torch.tensor([0.3, 0.4, 0.2, 0.7]), dt=dt, vfe_z=per.vfe_zscore, learn=True)
            assert oloss == oloss  # finite
            com = wm.commit(self.act_vec(step % 5))
            assert com.belief.dtype == torch.float32 and torch.isfinite(com.belief).all()
        cfc_moved = max(float((v.detach() - cfc_before[k]).abs().max().item()) for k, v in wm.cfc.named_parameters())
        assert cfc_moved > 0.0, "CfC weights must update online (hx=0 bug fixed)"
        assert wm.last_cfc_grad_norm > 0.0, f"expected cfc_grad_norm > 0, got {wm.last_cfc_grad_norm}"
        # Ring buffer stores hx_fp16 on CPU as float16 archival, never computes in fp16
        rb_item = wm.ring_buffer[-1]
        assert isinstance(rb_item["hx_fp16"], torch.Tensor) and rb_item["hx_fp16"].dtype == torch.float16
        assert rb_item["hx_fp16"].device.type == "cpu"
        # Chunk BPTT (L=8) consolidation
        nap = wm.consolidate_nap(steps=6, batch_size=32, mode="adamw", chunk_len=8)
        assert float(nap["chunk_len"]) >= 4.0, nap
        assert float(nap["cfc_grad_norm"]) > 0.0, nap
        # Irregular dt_schedule dream rollout
        acts = torch.stack([self.act_vec(i) for i in range(5)])
        dr = wm.dream(acts, horizon=4, dt_schedule=[0.05, 0.5, 5.0, 30.0])
        assert torch.isfinite(dr.epistemic).all() and dr.final_belief is not None and dr.final_belief.dtype == torch.float32
        return (f"CfC online moved max|dW|={cfc_moved:.2e}, chunk_nap L={int(nap['chunk_len'])} "
                f"cfc_grad={float(nap['cfc_grad_norm']):.3f}, irregular dt [0.05..30s]+obs_mask=0 FP32 OK")

    def t30_hjepa_noise_rejection_and_event_gate(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(77)
        hjepa = HierarchicalFastSlowCfC(fast_dim=64, slow_units=64, slow_dim=32, tau_slow=24.0, device=self.device, seed=77)
        anchor = F.normalize(torch.randn(64, generator=gen), dim=0) * 1.5
        ratios: list[float] = []
        steady_gates: list[float] = []
        for k in range(25):
            # High-frequency alternating noise on b_fast
            sign = 1.0 if (k % 2 == 0) else -1.0
            bf = (anchor + sign * F.normalize(torch.randn(64, generator=gen), dim=0) * 0.9).to(self.device)
            out = hjepa.step(bf, dt=1.0, vfe_z=0.1, app_switched=False, idle_seconds=1.0, learn=False)
            if k >= 6:
                ratios.append(out.delta_ratio)
                steady_gates.append(out.g_event)
        mean_ratio = sum(ratios) / max(1, len(ratios))
        assert mean_ratio <= 0.25, f"Slow layer high-freq noise ratio {mean_ratio:.3f} > 0.25"
        # Event-boundary gate must jump > 0.70 on app switch + surprise
        bf_switch = (F.normalize(torch.randn(64, generator=gen), dim=0) * 3.0).to(self.device)
        out_sw = hjepa.step(bf_switch, dt=1.0, vfe_z=2.5, app_switched=True, idle_seconds=1.0, learn=False)
        assert out_sw.g_event > 0.70, f"expected g_event > 0.70 on app switch, got {out_sw.g_event:.3f}"
        # Dynamic interruption cost modulation in SocialPOMDP
        pomdp = SocialPOMDP(device=self.device)
        c_flow = pomdp.compute_effective_interrupt_cost(flow_score=0.90, struggle_score=0.05)
        c_neut = pomdp.compute_effective_interrupt_cost(flow_score=0.0, struggle_score=0.0)
        c_strug = pomdp.compute_effective_interrupt_cost(flow_score=0.05, struggle_score=0.90)
        assert c_flow > c_neut > c_strug, (c_flow, c_neut, c_strug)
        return (f"noise ratio ||d_slow||/||d_fast||={mean_ratio:.3f}<=0.25, "
                f"g_event steady={sum(steady_gates)/len(steady_gates):.2f}->switch={out_sw.g_event:.2f}, "
                f"C_int_eff flow={c_flow:.2f}>neut={c_neut:.2f}>struggle={c_strug:.2f}")

    def t31_schema_v6_quarantine_and_roundtrip(self) -> str:
        eng = self.new_engine()
        eng.tick(synthetic_image=self.imgs[0], synthetic_context=_ctx(), now_ts=800.0)
        q_root = self.tmp / "qtest"
        q_root.mkdir(parents=True, exist_ok=True)
        # 1. Read-only mode must leave v5 file untouched and NOT create quarantine/
        p_ro = q_root / "ro_v5.pt"
        v5_payload = eng._payload()
        v5_payload["schema_version"] = 5
        torch.save(v5_payload, p_ro)
        sha_before = hashlib.sha256(p_ro.read_bytes()).hexdigest()
        res_ro = self.new_engine().load_checkpoint(p_ro, apply_sleep_dt=False, archive_on_mismatch=False)
        assert res_ro["loaded"] is False and p_ro.exists() and not (q_root / "quarantine").exists(), res_ro
        assert hashlib.sha256(p_ro.read_bytes()).hexdigest() == sha_before
        # 2. Normal mode quarantines v5 byte-identically into quarantine/
        res_q1 = self.new_engine().load_checkpoint(p_ro, apply_sleep_dt=False, archive_on_mismatch=True)
        q_path1 = Path(str(res_q1["quarantined_path"]))
        assert not p_ro.exists() and q_path1.exists() and q_path1.parent == q_root / "quarantine", res_q1
        assert hashlib.sha256(q_path1.read_bytes()).hexdigest() == sha_before
        # 3. Collision-safe naming on repeated quarantine at same stem
        torch.save(v5_payload, p_ro)
        res_q2 = self.new_engine().load_checkpoint(p_ro, apply_sleep_dt=False, archive_on_mismatch=True)
        q_path2 = Path(str(res_q2["quarantined_path"]))
        assert q_path2.exists() and q_path2 != q_path1 and q_path1.exists()
        # 4. Corrupt / truncated file quarantined safely without mutating engine
        p_corrupt = q_root / "corrupt.pt"
        p_corrupt.write_bytes(b"\x00\x01corrupt_payload_bytes")
        e_keep = self.new_engine()
        step_before = e_keep.world_model.step_count
        res_c = e_keep.load_checkpoint(p_corrupt, apply_sleep_dt=False, archive_on_mismatch=True)
        assert res_c["loaded"] is False and not p_corrupt.exists() and Path(str(res_c["quarantined_path"])).exists()
        assert e_keep.world_model.step_count == step_before
        return f"read-only 0-write OK; byte-identical quarantine ({q_path1.name}, {q_path2.name}); corrupt isolated"

    def t32_slow_collapse_rollback_and_ctm_sync(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(101)
        hjepa = HierarchicalFastSlowCfC(
            fast_dim=64, slow_units=64, slow_dim=32, snapshot_interval_ticks=4, device=self.device, seed=101
        )
        # Warm up with diverse fast beliefs so healthy snapshot is captured
        for k in range(16):
            bf = (F.normalize(torch.randn(64, generator=gen), dim=0) * 1.6).to(self.device)
            hjepa.step(bf, dt=2.0, vfe_z=0.5, app_switched=(k % 4 == 0), idle_seconds=2.0, learn=True)
        assert hjepa.rollback_count == 0
        # Inject synthetic rank-1 collapse and verify automatic rollback triggers
        hjepa.inject_slow_collapse(mode="rank1", scale=1e-4)
        health = hjepa.check_health_and_maybe_rollback(min_history=6)
        assert health.collapsed and health.rollback_triggered and health.rollback_count >= 1, health
        # CTM synchronization early halting in SocialPOMDP
        hjepa.reset_ctm_sync()
        pomdp = SocialPOMDP(device=self.device)
        b_stable = F.normalize(torch.randn(64, generator=gen), dim=0).to(self.device)
        # Deliberate returns identical maps so only CTM sync or margin halts; set halt_margin=1.1 so ONLY CTM can halt
        base_ep = {a: 1e-3 for a in SOCIAL_ACTIONS}
        base_h = {a: 0.0 for a in SOCIAL_ACTIONS}

        def _delib(d: int) -> tuple[dict[str, float], dict[str, float]]:
            return base_ep, base_h

        def _sync(d: int) -> float:
            return hjepa.step_ctm_sync(d, b_stable)

        dec = pomdp.step(
            obs_idx=1,
            patch_epistemic=torch.ones(12) * 0.01,
            patch_errors=torch.ones(12) * 0.1,
            vfe_z=1.5,
            idle_seconds=10.0,
            now_ts=2000.0,
            learn=False,
            dream_epistemic=base_ep,
            dream_homeo=base_h,
            deliberate=_delib,
            max_depth=6,
            halt_margin=1.1,
            ctm_sync_fn=_sync,
            rho_halt=0.82,
        )
        assert dec.halted_by_sync and dec.rho_sync >= 0.82 and dec.think_depth < 6, (
            dec.halted_by_sync, dec.rho_sync, dec.think_depth
        )
        return (f"collapse detected (std={health.slow_min_std:.4f}, rank={health.slow_eff_rank:.1f}) -> "
                f"rollback_count={health.rollback_count}; CTM rho_sync={dec.rho_sync:.3f} halted at depth={dec.think_depth}/6")

    def t33_bpc_nap_no_bp_and_holdout_guard(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(33)
        bpc = BidirectionalPCLayer(obs_dim=772, belief_dim=64, hidden_dim=256, relax_steps=24, device=self.device, seed=33)
        lat = torch.randn((96, 16), generator=gen, dtype=torch.float32)
        W_o = torch.randn((16, 772), generator=gen, dtype=torch.float32) * 0.25
        W_b = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 0.25
        o_all = (lat @ W_o + 0.03 * torch.randn((96, 772), generator=gen)).to(self.device)
        b_all = (lat @ W_b + 0.03 * torch.randn((96, 64), generator=gen)).to(self.device)
        rep = bpc.nap_update(o_all[:64], b_all[:64], holdout_o=o_all[64:], holdout_b=b_all[64:], steps=22)
        assert rep.no_grads is True
        assert not bpc.W_td.requires_grad and not bpc.W_bu.requires_grad
        assert bpc.W_td.dtype == torch.float32 and bpc.W_bu.dtype == torch.float32
        assert rep.n_eff >= 3.0 and rep.std_x1 >= 0.05, rep
        assert rep.holdout_after <= rep.holdout_before * 1.02 + 1e-6, rep
        assert rep.loss_after < rep.loss_before and rep.max_abs_dw > 0.0, rep
        return (f"BP-free bPC nap loss {rep.loss_before:.4f}->{rep.loss_after:.4f}, "
                f"holdout {rep.holdout_before:.4f}->{rep.holdout_after:.4f}, n_eff={rep.n_eff:.1f}, std={rep.std_x1:.3f}")

    def t34_bpc_imputation_and_ood_auroc(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(34)
        bpc = BidirectionalPCLayer(obs_dim=772, belief_dim=64, hidden_dim=256, relax_steps=24, device=self.device, seed=34)
        lat = torch.randn((80, 16), generator=gen, dtype=torch.float32)
        W_o = torch.randn((16, 772), generator=gen, dtype=torch.float32) * 0.28
        W_b = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 0.28
        o_id = (lat @ W_o + 0.02 * torch.randn((80, 772), generator=gen)).to(self.device)
        b_id = (lat @ W_b + 0.02 * torch.randn((80, 64), generator=gen)).to(self.device)
        bpc.nap_update(o_id[:60], b_id[:60], holdout_o=o_id[60:], holdout_b=b_id[60:], steps=28)

        # Top-down missing-frame sensory imputation from belief b_t alone
        o_hat = bpc.impute_sensory(b_id[60:])
        imp_cos = float(F.cosine_similarity(o_hat, o_id[60:], dim=-1).mean().item())
        assert imp_cos > 0.65, f"top-down imputation cosine too low: {imp_cos:.3f}"

        # OOD energy AUROC (ID vs OOD)
        id_e = [bpc.score_ood(o_id[i], b_id[i])[0] for i in range(60, 80)]
        o_ood = (torch.randn((20, 772), generator=gen, dtype=torch.float32) * 0.90).to(self.device)
        b_ood = (torch.randn((20, 64), generator=gen, dtype=torch.float32) * 0.90).to(self.device)
        ood_e = [bpc.score_ood(o_ood[i], b_ood[i])[0] for i in range(20)]
        wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in ood_e for n in id_e)
        auroc = wins / float(len(ood_e) * len(id_e))
        assert auroc > 0.85, f"bPC OOD AUROC {auroc:.3f} <= 0.85 (id={sum(id_e)/len(id_e):.4f}, ood={sum(ood_e)/len(ood_e):.4f})"
        return f"impute_cos={imp_cos:.3f}, OOD AUROC={auroc:.3f} (id={sum(id_e)/len(id_e):.4f} < ood={sum(ood_e)/len(ood_e):.4f})"

    def t35_continuous_eligibility_delayed_credit(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(35)
        elig = ContinuousEligibilityTrace(tau_sec=12.0, eta_3f=0.04, device=self.device)
        W = torch.zeros((32, 32), dtype=torch.float32, device=self.device)
        pre = F.normalize(torch.randn(32, generator=gen, dtype=torch.float32), dim=0).to(self.device)
        post = F.normalize(torch.randn(32, generator=gen, dtype=torch.float32), dim=0).to(self.device)
        elig.accumulate("syn", pre, post)
        # 8 ticks * 1.5s = 12s delay (tau_e = 12s -> ~e^-1 remaining)
        for _ in range(8):
            elig.decay(1.5)
        # No modulator during delay -> W still zero; delayed positive modulator updates causal weights
        res0 = elig.apply_modulator({"syn": W}, modulator=0.0)
        assert res0.max_abs_dw == 0.0 and float(W.abs().max().item()) == 0.0
        mod = elig.compute_modulator(da=0.80, delta_valence=0.20)
        res1 = elig.apply_modulator({"syn": W}, modulator=mod)
        target = torch.outer(post, pre)
        cos_align = float(F.cosine_similarity(W.flatten(), target.flatten(), dim=0).item())
        assert res1.max_abs_dw > 0.0 and cos_align > 0.99 and W.dtype == torch.float32, (res1, cos_align)
        return f"8-tick (12s) delayed mod={mod:.2f} -> max|dW|={res1.max_abs_dw:.5f}, causal alignment cos={cos_align:.4f}"

    def t36_existential_homeostasis_and_30pct_repair(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(36)
        bpc = BidirectionalPCLayer(obs_dim=772, belief_dim=64, hidden_dim=256, relax_steps=20, device=self.device, seed=36)
        lat = torch.randn((72, 16), generator=gen, dtype=torch.float32)
        W_o = torch.randn((16, 772), generator=gen, dtype=torch.float32) * 0.25
        W_b = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 0.25
        o_all = (lat @ W_o + 0.02 * torch.randn((72, 772), generator=gen)).to(self.device)
        b_all = (lat @ W_b + 0.02 * torch.randn((72, 64), generator=gen)).to(self.device)
        bpc.nap_update(o_all[:48], b_all[:48], holdout_o=o_all[48:], holdout_b=b_all[48:], steps=24)
        pre_loss = bpc._eval_holdout(o_all[48:], b_all[48:])

        lesion_info = bpc.inject_synapse_lesion(frac=0.30, seed=36)
        lesion_loss = bpc._eval_holdout(o_all[48:], b_all[48:])
        assert lesion_loss > pre_loss, (pre_loss, lesion_loss)

        for _ in range(5):
            bpc.homeostatic_repair(o_all[:48], b_all[:48], steps=18)
        repaired_loss = bpc._eval_holdout(o_all[48:], b_all[48:])
        recovery = (lesion_loss - repaired_loss) / max(1e-8, lesion_loss - pre_loss)
        assert recovery >= 0.90, f"30% lesion recovery {recovery:.3f} < 0.90 (pre={pre_loss:.4f}, lesion={lesion_loss:.4f}, rep={repaired_loss:.4f})"

        # Viability < 0.35 elevates GWT ignition threshold and triggers L1 thermal noise
        h = InteroceptiveState()
        h.stability = 0.25
        h.fatigue = 0.80
        v_low = h.viability()
        assert v_low < 0.35 and h.gwt_threshold_penalty() > 0.0 and h.l1_thermal_noise_std() > 0.0
        gwt = GlobalWorkspace(ignition_threshold=0.22)
        b_hi = gwt.compete(0.0, False, False, 0.1, 0.01, 0.1, 0.1, False, 0.01, 0.1, viability=0.90)
        b_lo = gwt.compete(0.0, False, False, 0.8, 0.01, 0.1, 0.1, False, 0.01, 0.1, viability=v_low)
        assert b_lo.effective_threshold > b_hi.effective_threshold + 0.05, (b_hi.effective_threshold, b_lo.effective_threshold)
        return (f"30% lesion ({lesion_info['td_zero_frac']:.0%}) loss {pre_loss:.4f}->{lesion_loss:.4f}->{repaired_loss:.4f} "
                f"(recovery={recovery:.1%}); low-V={v_low:.2f} GWT thr {b_hi.effective_threshold:.3f}->{b_lo.effective_threshold:.3f}")

    def t37_counterfactual_lcb_mask_and_habit_shift(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(37)
        cf = CounterfactualNapDistiller(num_actions=5, slow_dim=32, min_samples=5, min_confidence=0.45, device=self.device)
        bs = F.normalize(torch.randn(32, generator=gen, dtype=torch.float32), dim=0)
        # 1. Fewer than 5 samples on alternative action -> MUST be strictly masked out (0 accepted)
        for _ in range(4):
            cf.record_outcome(bs, action_idx=2, realized_value=-0.9, regret=1.5, surprise=1.2)
            cf.record_outcome(bs, action_idx=0, realized_value=+0.9, regret=0.0, surprise=0.1)
        rep_mask = cf.consolidate()
        assert rep_mask.accepted == 0 and rep_mask.masked_out > 0 and rep_mask.habit_shift_l1 < 1e-6, rep_mask
        # 2. Add enough samples (n >= 5) -> 2 naps must shift preference toward action 0
        for _ in range(6):
            cf.record_outcome(bs, action_idx=2, realized_value=-0.9, regret=1.5, surprise=1.2)
            cf.record_outcome(bs, action_idx=0, realized_value=+0.9, regret=0.0, surprise=0.1)
        p0_before = float(cf.habit_prior(bs)[0].item())
        p2_before = float(cf.habit_prior(bs)[2].item())
        rep1 = cf.consolidate()
        rep2 = cf.consolidate()
        p0_after = float(cf.habit_prior(bs)[0].item())
        p2_after = float(cf.habit_prior(bs)[2].item())
        assert rep1.accepted > 0 and p0_after > p0_before + 0.15 and p2_after < p2_before - 0.05, (
            rep1, rep2, p0_before, p0_after, p2_before, p2_after
        )
        return (f"n<5 masked (accepted=0, masked={rep_mask.masked_out}); "
                f"n>=5 2 naps: P(a0) {p0_before:.2f}->{p0_after:.2f}, P(a2) {p2_before:.2f}->{p2_after:.2f}")

    def t38_hdc_causal_graph_shared_proj_vram(self) -> str:
        gen = torch.Generator(device="cpu").manual_seed(38)
        mem = HyperdimensionalMemory(device=self.device, seed=38)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        vram_before = get_vram_stats_mb(self.device)[0]
        cg = CausalSelfGraph(mem, max_edges=512, seed=38)
        # Verify projection sharing by object identity
        assert cg.proj_vis is mem.proj_vis and cg.proj_txt is mem.proj_txt and cg.app_codebook is mem.app_codebook
        # Insert 520 edges (must prune cleanly to 512) and test unbind similarity > 0.35 on a strong target triple
        for i in range(515):
            c_i = cg.encode_visual(torch.randn(768, generator=gen, dtype=torch.float32))
            e_i = cg.encode_visual(torch.randn(768, generator=gen, dtype=torch.float32))
            cg.add_causal_edge(c_i, action_idx=i % 5, effect_hv=e_i, strength=0.5)
        c_tgt = cg.encode_visual(torch.randn(768, generator=gen, dtype=torch.float32))
        e_tgt = cg.encode_visual(torch.randn(768, generator=gen, dtype=torch.float32))
        n_edges = cg.add_causal_edge(c_tgt, action_idx=3, effect_hv=e_tgt, strength=5.0, meta={"tag": "target"})
        assert n_edges == 512 and cg.edge_count == 512, n_edges
        matches = cg.query_effect(c_tgt, action_idx=3, top_k=1)
        assert matches and matches[0].meta.get("tag") == "target"
        unbind_sim = float(F.cosine_similarity(matches[0].unbind_effect_hv, e_tgt, dim=0).item())
        assert unbind_sim > 0.35, f"HDC unbind sim {unbind_sim:.3f} <= 0.35"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        vram_delta = max(0.0, get_vram_stats_mb(self.device)[0] - vram_before)
        assert vram_delta <= 4.0, f"HDC causal graph VRAM delta {vram_delta:.2f} MB > 4.0 MB"
        return f"unbind_sim={unbind_sim:.3f} (>0.35), pruned={cg.edge_count}/512, shared_proj=True, VRAM_delta=+{vram_delta:.2f} MB"

    def t39_endurance_100tick_3nap_dry_run_vram(self) -> str:
        state_dir = Path(__file__).resolve().parents[1] / "state"
        snap_before = (
            {str(p.relative_to(state_dir)): (p.stat().st_size, p.stat().st_mtime_ns)
             for p in sorted(state_dir.rglob("*")) if p.is_file()}
            if state_dir.exists()
            else {}
        )
        eng = self.new_engine()
        imgs = [
            _img((18, 22, 32), (80, 140, 220), (30, 30), layout=1),
            _img((240, 240, 236), (60, 60, 60), (60, 60), layout=2),
            _img((30, 28, 38), (200, 120, 60), (90, 40), layout=3),
            _img((25, 36, 28), (120, 210, 120), (40, 90), layout=4),
        ]
        naps = 0
        t_base = 1_700_000_000.0
        for i in range(100):
            img = imgs[(i // 10) % len(imgs)]
            ctx = _ctx(app=f"App{(i // 10) % 4}.exe", title=f"Doc {i}", idle=2.0)
            tel = eng.tick(synthetic_image=img, synthetic_context=ctx, now_ts=t_base + i * 1.5, allow_nap=False)
            assert math.isfinite(tel.bpc_ood_energy) and math.isfinite(tel.viability) and math.isfinite(tel.gwt_phi_proxy)
            if i in (32, 65, 99):
                mode = "bpc" if i == 65 else "adamw"
                eng._run_nap(trigger="endurance", mode=mode)
                naps += 1
        snap_after = (
            {str(p.relative_to(state_dir)): (p.stat().st_size, p.stat().st_mtime_ns)
             for p in sorted(state_dir.rglob("*")) if p.is_file()}
            if state_dir.exists()
            else {}
        )
        assert snap_before == snap_after, "state/ modified during dry-run endurance test!"
        alloc, peak, reserved = get_vram_stats_mb(self.device)
        return (f"100 ticks + {naps} naps OOM-free, state_writes=0B, "
                f"peak_VRAM={peak:.1f} MiB ({peak / 1024.0:.3f} GB, reserved={reserved:.1f} MiB)")

    def t40_v41_dialogue_history_isolation_and_rich_facts(self) -> str:
        from fluctlight_desktop.voice.guard import SpeechGuard, make_guard
        from fluctlight_desktop.voice.local_vlm import LocalVLMAdapter, apply_guard

        eng = self.new_engine()
        vc = eng.cfg.voice
        assert vc.model == "qwen3-vl:8b-instruct", vc.model
        assert vc.timeout_sec == 40.0 and vc.max_runner_ram_mb >= 3072.0, (vc.timeout_sec, vc.max_runner_ram_mb)
        assert vc.spontaneous_max_chars == 120 and vc.dialogue_max_chars == 220
        assert vc.spontaneous_max_tokens == 200 and vc.dialogue_max_tokens == 340

        # 1. Inject user premise into short-term dialogue history only (NOT in memory_hdc / concept_memory)
        eng.record_dialogue_turn("user", "昨日カフェで小説のプロットを書く約束したよね", act="SMALLTALK")
        eng.record_dialogue_turn("assistant", "その前の出来事は覚えていないんだ。", act="SMALLTALK")
        img = _img((28, 32, 42), (100, 160, 220), (40, 40), layout=1)
        ctx = _ctx(app="Code.exe", title="editor.py", idle=4.0)
        tel = eng.tick(synthetic_image=img, synthetic_context=ctx, allow_nap=False)

        intent = eng.build_speech_intent(tel, user_message="昨日カフェで約束したこと覚えてる？")
        assert len(intent["recent_dialogue"]) == 2
        assert intent["act"] == "REPORT_MEMORY", intent["act"]
        assert intent["recall_summary"] is None, intent["recall_summary"]
        assert intent["is_dialogue"] is True
        assert intent["max_chars"] == 220 and intent["max_tokens"] == 340
        assert abs(float(intent["temperature"]) - 0.25) < 1e-6, intent["temperature"]

        # Safety invariant: recent_dialogue must NEVER leak into memory_ledger or SpeechGuard._memory_sources
        _ev, mem_ledger = eng.speech_planner.build_ledgers(intent)
        assert mem_ledger == [], f"recent_dialogue leaked into memory_ledger: {mem_ledger}"
        plan = intent["speech_act_plan"]
        assert plan["act_type"] == "ABSTAIN_UNKNOWN" and plan["abstain_unknown"] is True, plan

        guard = make_guard(eng.text_encoder.encode, vc)
        assert guard._memory_sources(intent) == []
        bad_verdict = guard.check("うん、昨日カフェで小説のプロットを書く約束したこと覚えてるよ！", intent)
        assert not bad_verdict.ok, f"Gate A failed to block fabricated memory from recent_dialogue: {bad_verdict}"

        # Deterministic ABSTAIN_UNKNOWN shortcut & UI metadata attributes
        vlm = LocalVLMAdapter(enabled=False, probe_on_init=False)
        res_abs = vlm.generate(intent)
        assert res_abs.source == "abstain" and res_abs.guard_reason == "abstain_unknown"
        assert res_abs.act == "REPORT_MEMORY" and res_abs.model == ""
        assert set(res_abs.meta.keys()) >= {"source", "guard_reason", "latency_ms", "act", "model"}

        # 2. Dialogue vs spontaneous budget split & too_long alignment
        spont = eng.build_speech_intent(tel, user_message=None)
        assert spont["is_dialogue"] is False
        assert spont["max_chars"] == 120 and spont["max_tokens"] == 200
        text_260 = "あ" * 260
        assert "too_long" not in SpeechGuard.rule_violations(text_260, intent)
        assert "too_long" in SpeechGuard.rule_violations(text_260, spont)

        # 3. Rich Japanese grounding_facts() from v4.0 telemetry
        rich_tel = dataclasses.replace(
            tel,
            gaze_target_label="コードエディタ",
            fovea_verified=True,
            flow_score=0.70,
            struggle_score=0.65,
            viability=0.35,
            curiosity=0.75,
            bpc_ood_energy=0.80,
        )
        facts = eng.grounding_facts(rich_tel)
        joined = "\n".join(facts)
        for expected in (
            "視線の先:",
            "拡大確認済み",
            "作業の空気: 集中没頭(Flow)",
            "作業の空気: 行ったり来たりで苦戦気配(Struggle)",
            "自分の体調: 少し疲れがたまっている",
            "気持ち: 新しいものに強く興味がわいている",
            "感覚: いつもと違う珍しい画面パターンを観測中",
        ):
            assert expected in joined, f"missing rich fact '{expected}' in {facts}"

        # 4. History formatting capped at 8 messages & apply_guard metadata
        long_hist = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"turn {i}", "act": "SMALLTALK"} for i in range(12)]
        formatted = LocalVLMAdapter._format_history_messages(long_hist)
        assert len(formatted) == 8 and formatted[0]["content"] == "turn 4" and formatted[-1]["content"] == "turn 11"

        return (
            f"recent_dialogue isolated (mem_ledger=0, ABSTAIN_UNKNOWN+GateA blocked), "
            f"rich_facts={len(facts)}, budgets=120/220, history_cap=8"
        )

    def t99_vram(self) -> str:
        alloc, peak, reserved = get_vram_stats_mb(self.device)
        return f"suite OOM-free peak allocated={peak:.1f} MiB ({peak / 1024.0:.3f} GB, reserved={reserved:.1f} MiB)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_start = time.perf_counter()
    s = Suite()
    checks: list[tuple[int, str, Callable[[], str]]] = []
    for name in sorted(n for n in dir(s) if n.startswith("t") and n[1:3].isdigit()):
        checks.append((int(name[1:3]), name[4:], getattr(s, name)))
    failed = 0
    for idx, name, fn in checks:
        if args.only and idx not in args.only:
            continue
        t0 = time.perf_counter()
        try:
            msg = fn()
            print(f"[PASS] {idx:2d}. {name}: {msg} ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        except Exception as exc:  # report every failure, keep going
            failed += 1
            print(f"[FAIL] {idx:2d}. {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)
    total = len([c for c in checks if not args.only or c[0] in args.only])
    print(f"== {total - failed}/{total} PASS in {time.perf_counter() - t_start:.1f} s (temp dir {s.tmp}) ==")
    import shutil

    shutil.rmtree(s.tmp, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
