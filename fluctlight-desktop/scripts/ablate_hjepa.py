"""Phase 2 Fast-Slow H-JEPA & CfC Chunk BPTT Ablation Benchmark (v4.0).

Strictly read-only under --dry-run (0 bytes written to state/) and strict IEEE FP32.
Measures:
  1. 30-tick-ahead prediction MSE: single-layer Fast CfC vs Fast-Slow H-JEPA (>= 20% improvement)
  2. Simulated Flow mis-interruption reduction (>= 40%) and Struggle detection Recall (>= 85%)
  3. Irregular dt in [0.05, 30.0]s & missing-observation (obs_mask=0) robustness + Chunk BPTT (L=8)
  4. Zero-byte state/ write verification and peak VRAM (< 1500 MB)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F

from fluctlight_desktop.brain.hierarchical_cfc import HierarchicalFastSlowCfC
from fluctlight_desktop.brain.precision import configure_strict_fp32, get_vram_stats_mb
from fluctlight_desktop.brain.social_pomdp import SOCIAL_ACTIONS, SPEECH_ACTS, SocialPOMDP
from fluctlight_desktop.brain.world_model import JEPACfCWorldModel
from fluctlight_desktop.config import load_config


def _snapshot_state_dir(state_dir: Path) -> dict[str, tuple[int, int]]:
    if not state_dir.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(state_dir.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[str(p.relative_to(state_dir))] = (st.st_size, st.st_mtime_ns)
    return snap


def _state_bytes_diff(before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]) -> int:
    changed = 0
    for k, (sz, mt) in after.items():
        if k not in before:
            changed += sz
        elif before[k] != (sz, mt):
            changed += abs(sz - before[k][0]) or sz
    for k, (sz, _) in before.items():
        if k not in after:
            changed += sz
    return changed


def bench_long_horizon_30tick(device: str, seed: int = 42) -> dict[str, float | bool]:
    """Compare 30-tick-ahead belief MSE: Fast-only baseline vs Slow-conditioned H-JEPA."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fast_dim = 64
    horizon = 30
    hjepa = HierarchicalFastSlowCfC(
        fast_dim=fast_dim,
        slow_units=64,
        slow_dim=32,
        tau_slow=24.0,
        long_horizon_ticks=horizon,
        long_head_lr=3e-3,
        device=device,
        seed=seed,
    )

    # Non-Markovian 3-regime desktop workflow (e.g., Coding, Docs, Debugging):
    # Each regime begins with its macro context (ticks 0..19), then enters a shared sub-tool
    # (ticks 20..49: e.g. terminal/search overlay with ZERO regime info in instantaneous b_fast),
    # then returns to the regime's macro target (ticks 50..79).
    # At ticks 20..49, predicting b_fast(t+30) is genuinely non-Markovian: Fast-only sees only the
    # shared sub-tool, whereas Slow CfC retains the macro regime over tau_slow=24s.
    regimes = [F.normalize(torch.randn(fast_dim, generator=gen), dim=0) * 2.4 for _ in range(3)]
    shared_state = F.normalize(torch.randn(fast_dim, generator=gen), dim=0) * 1.6
    drifts = [F.normalize(torch.randn(fast_dim, generator=gen), dim=0) * 0.4 for _ in range(3)]

    regime_len = 80
    total_ticks = 960  # 3 full cycles (720 ticks) training + 1 full cycle (240 ticks) frozen held-out test
    stream: list[tuple[torch.Tensor, bool, float, float]] = []
    for t in range(total_ticks):
        r_idx = (t // regime_len) % len(regimes)
        step_in_r = t % regime_len
        phase = step_in_r / float(regime_len)
        switched = (t > 0) and (step_in_r == 0)
        if step_in_r < 20:
            macro = regimes[r_idx]
        elif step_in_r < 50:
            macro = shared_state
        else:
            macro = regimes[r_idx] + math.sin(phase * math.pi) * drifts[r_idx]
        hf_noise = torch.randn(fast_dim, generator=gen) * 0.15
        b_fast = (macro + hf_noise).to(device=device, dtype=torch.float32)
        vfe_z = 2.4 if switched else 0.15
        stream.append((b_fast, switched, vfe_z, 1.0))

    mse_slow_eval: list[float] = []
    mse_fast_eval: list[float] = []
    eval_start = 720  # freeze weights on final cycle for genuine held-out 30-tick-ahead evaluation
    for t, (b_fast, switched, vfe_z, dt) in enumerate(stream):
        out = hjepa.step(
            b_fast=b_fast,
            dt=dt,
            vfe_z=vfe_z,
            app_switched=switched,
            idle_seconds=1.0,
            plasticity_gain=1.0,
            learn=(t < eval_start),
        )
        if t >= eval_start and out.long_horizon.long_mse_fast_only > 0.0:
            mse_slow_eval.append(out.long_horizon.long_mse_slow_cond)
            mse_fast_eval.append(out.long_horizon.long_mse_fast_only)

    mean_slow = sum(mse_slow_eval) / max(1, len(mse_slow_eval))
    mean_fast = sum(mse_fast_eval) / max(1, len(mse_fast_eval))
    improvement = (mean_fast - mean_slow) / max(mean_fast, 1e-9)
    return {
        "mse_fast_only": mean_fast,
        "mse_hjepa": mean_slow,
        "improvement_pct": improvement * 100.0,
        "passed": improvement >= 0.20,
    }


def bench_flow_and_struggle(device: str, seed: int = 42) -> dict[str, float | bool]:
    """Measure Flow mis-interruption reduction (>= 40%) and Struggle detection Recall (>= 85%)."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    fast_dim = 64

    def _make_pomdp() -> SocialPOMDP:
        p = SocialPOMDP(
            num_patches=12,
            speak_cooldown_sec=0.0,
            saccade_cooldown_sec=0.0,
            idle_busy_threshold_sec=3.0,
            interrupt_cost_init=0.75,
            look_before_speak_enabled=False,
            device=device,
        )
        p.speech_cost = 0.05
        return p

    # --- A. Flow protection: user steadily working, occasional mild surprise spikes ---
    hjepa_flow = HierarchicalFastSlowCfC(fast_dim=fast_dim, device=device, seed=seed)
    pomdp_base = _make_pomdp()
    pomdp_hjepa = _make_pomdp()

    base_anchor = F.normalize(torch.randn(fast_dim, generator=gen), dim=0) * 1.5
    patch_ep = torch.full((12,), 0.2, dtype=torch.float32, device=device)
    patch_err = torch.full((12,), 0.1, dtype=torch.float32, device=device)
    # Modest epistemic & outcome allure on mild spikes: unprotected POMDP interrupts, Flow-protected stays quiet
    dream_ep = {a: (0.0112 if a in ("ASK_QUESTION", "OFFER_INSIGHT") else 0.010) for a in SOCIAL_ACTIONS}
    dream_homeo = {a: 0.0 for a in SOCIAL_ACTIONS}
    outcome_val = {a: (0.30 if a in ("ASK_QUESTION", "OFFER_INSIGHT") else 0.0) for a in SOCIAL_ACTIONS}

    base_interrupts = 0
    hjepa_interrupts = 0
    flow_scores: list[float] = []
    t_now = 1000.0
    for step in range(80):
        t_now += 2.0
        b_fast = (base_anchor + torch.randn(fast_dim, generator=gen) * 0.05).to(device=device, dtype=torch.float32)
        # Periodic mild surprise that should NOT interrupt a user in deep Flow
        vfe_z = 1.65 if (step >= 15 and step % 4 == 0) else 0.10
        h_out = hjepa_flow.step(
            b_fast=b_fast,
            dt=2.0,
            vfe_z=vfe_z,
            app_switched=False,
            idle_seconds=0.8,
            learn=True,
        )
        if step < 15:
            continue
        flow_scores.append(h_out.flow_score)
        # User is in Flow (brief pause idle=3.5s right past naive 3.0s busy threshold)
        d_base = pomdp_base.step(
            obs_idx=1 if vfe_z >= 1.4 else 0,
            patch_epistemic=patch_ep,
            patch_errors=patch_err,
            vfe_z=vfe_z,
            idle_seconds=3.5,
            now_ts=t_now,
            learn=False,
            dream_epistemic=dream_ep,
            dream_homeo=dream_homeo,
            outcome_value=outcome_val,
            concept_epistemic=0.30,
            fovea_verified=True,
            flow_score=0.0,
            struggle_score=0.0,
        )
        d_hjepa = pomdp_hjepa.step(
            obs_idx=1 if vfe_z >= 1.4 else 0,
            patch_epistemic=patch_ep,
            patch_errors=patch_err,
            vfe_z=vfe_z,
            idle_seconds=3.5,
            now_ts=t_now,
            learn=False,
            dream_epistemic=dream_ep,
            dream_homeo=dream_homeo,
            outcome_value=outcome_val,
            concept_epistemic=0.30,
            fovea_verified=True,
            flow_score=h_out.flow_score,
            struggle_score=h_out.struggle_score,
        )
        if d_base.action in SPEECH_ACTS:
            base_interrupts += 1
        if d_hjepa.action in SPEECH_ACTS:
            hjepa_interrupts += 1

    flow_reduction = (base_interrupts - hjepa_interrupts) / max(1, base_interrupts)

    # --- B. Struggle detection recall: repeated high VFE + app thrashing ---
    hjepa_st = HierarchicalFastSlowCfC(fast_dim=fast_dim, device=device, seed=seed + 2)
    struggle_hits = 0
    struggle_total = 0
    struggle_scores: list[float] = []
    for step in range(50):
        b_fast = (torch.randn(fast_dim, generator=gen) * 1.8).to(device=device, dtype=torch.float32)
        h_out = hjepa_st.step(
            b_fast=b_fast,
            dt=2.0,
            vfe_z=2.3,
            app_switched=(step % 2 == 0),
            idle_seconds=1.0,
            learn=True,
        )
        if step >= 10:  # allow brief warmup after onset of struggle
            struggle_total += 1
            struggle_scores.append(h_out.struggle_score)
            if h_out.struggle_score >= 0.60:
                struggle_hits += 1

    struggle_recall = struggle_hits / max(1, struggle_total)
    return {
        "base_flow_interrupts": float(base_interrupts),
        "hjepa_flow_interrupts": float(hjepa_interrupts),
        "flow_reduction_pct": flow_reduction * 100.0,
        "mean_flow_score": sum(flow_scores) / max(1, len(flow_scores)),
        "struggle_recall_pct": struggle_recall * 100.0,
        "mean_struggle_score": sum(struggle_scores) / max(1, len(struggle_scores)),
        "flow_passed": base_interrupts > 0 and flow_reduction >= 0.40,
        "struggle_passed": struggle_recall >= 0.85,
    }


def bench_irregular_dt_and_chunk_bptt(device: str, seed: int = 42) -> dict[str, float | bool]:
    """Verify irregular dt in [0.05, 30.0]s, obs_mask=0 missing-obs, and L=8 Chunk BPTT in strict FP32."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 3)
    wm = JEPACfCWorldModel(
        vis_dim=64,
        text_dim=32,
        intero_dim=4,
        action_dim=8,
        num_patches=12,
        patch_proj_dim=16,
        cfc_input_dim=64,
        cfc_units=64,
        belief_dim=32,
        ensemble_size=3,
        nap_chunk_len=8,
        nap_chunk_batch=4,
        device=device,
        seed=seed,
    )
    dt_pattern = [0.05, 0.25, 1.0, 4.5, 12.0, 30.0, 0.1, 2.0]
    all_finite = True
    all_fp32 = True
    online_losses: list[float] = []

    wm.reset_episode()
    for step in range(40):
        dt = dt_pattern[step % len(dt_pattern)]
        obs_mask = 0.0 if (step % 7 == 3) else 1.0
        zv = F.normalize(torch.randn(64, generator=gen), dim=0).to(device=device, dtype=torch.float32)
        zp = F.normalize(torch.randn(12, 64, generator=gen), dim=-1).to(device=device, dtype=torch.float32)
        zt = F.normalize(torch.randn(32, generator=gen), dim=0).to(device=device, dtype=torch.float32)
        intero = torch.tensor([0.3, 0.4, 0.2, 0.7], dtype=torch.float32, device=device)
        act = torch.zeros(8, dtype=torch.float32, device=device)
        act[step % 5] = 1.0

        per = wm.perceive(zv, zp, zt, obs_mask=obs_mask)
        if not math.isfinite(per.vis_pred_err):
            all_finite = False
        if per.z_vis_fused.dtype != torch.float32:
            all_fp32 = False
        _, oloss = wm.learn_transition(intero, dt=dt, vfe_z=per.vfe_zscore, learn=True)
        if not math.isfinite(oloss):
            all_finite = False
        online_losses.append(oloss)
        com = wm.commit(act)
        if not bool(torch.isfinite(com.belief).all().item()):
            all_finite = False
        if com.belief.dtype != torch.float32:
            all_fp32 = False

    nap = wm.consolidate_nap(steps=8, batch_size=32, mode="adamw", chunk_len=8)
    acts = torch.eye(5, 8, dtype=torch.float32, device=device)
    dream = wm.dream(acts, horizon=4, dt_schedule=[0.05, 0.5, 5.0, 30.0])
    dream_ok = (
        bool(torch.isfinite(dream.epistemic).all().item())
        and dream.final_belief is not None
        and bool(torch.isfinite(dream.final_belief).all().item())
        and dream.final_belief.dtype == torch.float32
    )
    chunk_len_used = float(nap.get("chunk_len", 0.0))
    cfc_grad = float(nap.get("cfc_grad_norm", 0.0))
    min_std = float(nap.get("min_std_b", 0.0))
    return {
        "all_finite": all_finite and dream_ok,
        "all_fp32": all_fp32,
        "chunk_len_used": chunk_len_used,
        "cfc_grad_norm": cfc_grad,
        "min_std_b": min_std,
        "nap_guard": str(nap.get("guard", "")),
        "passed": bool(all_finite and dream_ok and all_fp32 and chunk_len_used >= 4.0 and cfc_grad > 0.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Fast-Slow H-JEPA ablation benchmark.")
    parser.add_argument("--dry-run", action="store_true", help="Read-only verification mode (0 bytes written to state/).")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    state_dir = cfg.resolve_state_path().parent
    snap_before = _snapshot_state_dir(state_dir)

    prec = configure_strict_fp32(seed=cfg.runtime.seed, requested_device=cfg.runtime.device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    print(f"=== Phase 2 H-JEPA Ablation ({prec.device}, strict_fp32={prec.fp32_mode}, tf32_off={prec.tf32_disabled}) ===")

    r_long = bench_long_horizon_30tick(prec.device, seed=cfg.runtime.seed)
    print(
        f"[1] 30-tick Pred MSE: Fast-only={r_long['mse_fast_only']:.4f} vs H-JEPA={r_long['mse_hjepa']:.4f} "
        f"| gain={r_long['improvement_pct']:+.1f}% (req >= +20.0%) -> {'PASS' if r_long['passed'] else 'FAIL'}"
    )

    r_fs = bench_flow_and_struggle(prec.device, seed=cfg.runtime.seed)
    print(
        f"[2] Flow Mis-Interrupts: baseline={int(r_fs['base_flow_interrupts'])} vs H-JEPA={int(r_fs['hjepa_flow_interrupts'])} "
        f"| reduction={r_fs['flow_reduction_pct']:+.1f}% (req >= +40.0%, mean_flow={r_fs['mean_flow_score']:.2f}) "
        f"-> {'PASS' if r_fs['flow_passed'] else 'FAIL'}"
    )
    print(
        f"[3] Struggle Recall: {r_fs['struggle_recall_pct']:.1f}% (req >= 85.0%, mean_struggle={r_fs['mean_struggle_score']:.2f}) "
        f"-> {'PASS' if r_fs['struggle_passed'] else 'FAIL'}"
    )

    r_irreg = bench_irregular_dt_and_chunk_bptt(prec.device, seed=cfg.runtime.seed)
    print(
        f"[4] Irregular dt [0.05..30s] + obs_mask + Chunk BPTT: finite={r_irreg['all_finite']} fp32={r_irreg['all_fp32']} "
        f"L={int(r_irreg['chunk_len_used'])} cfc_grad={r_irreg['cfc_grad_norm']:.4f} min_std={r_irreg['min_std_b']:.3f} "
        f"guard={r_irreg['nap_guard']} -> {'PASS' if r_irreg['passed'] else 'FAIL'}"
    )

    alloc_mb, peak_mb, _ = get_vram_stats_mb(prec.device)
    snap_after = _snapshot_state_dir(state_dir)
    bytes_written = _state_bytes_diff(snap_before, snap_after)
    vram_ok = peak_mb < 1500.0
    io_ok = bytes_written == 0
    elapsed = time.perf_counter() - t0
    print(
        f"[5] Safety & Resources: state_bytes_written={bytes_written} (req 0) | "
        f"VRAM alloc={alloc_mb:.1f} MB peak={peak_mb:.1f} MB (req < 1500 MB) | elapsed={elapsed:.2f}s "
        f"-> {'PASS' if (vram_ok and io_ok) else 'FAIL'}"
    )

    all_ok = bool(
        r_long["passed"]
        and r_fs["flow_passed"]
        and r_fs["struggle_passed"]
        and r_irreg["passed"]
        and vram_ok
        and io_ok
    )
    print(f"=== Result: {'ALL PASS' if all_ok else 'FAILED'} ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
