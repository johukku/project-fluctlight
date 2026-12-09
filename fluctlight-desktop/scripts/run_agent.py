"""CLI entry point for Mini-Fluctlight Desktop v3.5 (GUI overlay, --dry-run, --headless-steps, --diagnose).

Resident modes (GUI, --headless-steps) take a single-instance lock; --dry-run / --diagnose only warn."""

from __future__ import annotations

import argparse
import sys
import time

from fluctlight_desktop.brain.engine import MiniFluctlightEngine
from fluctlight_desktop.brain.precision import configure_strict_fp32
from fluctlight_desktop.config import FluctlightConfig, load_config
from fluctlight_desktop.single_instance import InstanceStatus, check_instance
from fluctlight_desktop.voice.diagnostics import format_report, run_diagnostics
from fluctlight_desktop.voice.guard import SpeechGuard, make_guard
from fluctlight_desktop.voice.local_vlm import LocalVLMAdapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mini-Fluctlight Desktop v3.5 (MVF-Desktop)")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 3 ticks read-only (no checkpoint/metrics writes); print shapes, dream table, latency, peak VRAM.",
    )
    parser.add_argument("--headless-steps", type=int, default=0, help="Run N live ticks in console without GUI.")
    parser.add_argument("--diagnose", action="store_true", help="Check Ollama / VLM model / GPU / disk and exit.")
    parser.add_argument("--no-sleep-dt", action="store_true", help="Disable offline sleep dt recovery on load.")
    return parser.parse_args()


def make_voice(cfg: FluctlightConfig) -> LocalVLMAdapter:
    return LocalVLMAdapter(
        enabled=cfg.voice.enabled,
        backend=cfg.voice.backend,
        ollama_url=cfg.voice.ollama_url,
        openai_url=cfg.voice.openai_url,
        model=cfg.voice.model,
        timeout_sec=cfg.voice.timeout_sec,
        persona_name=cfg.voice.persona_name,
        intent_extraction=cfg.voice.intent_extraction,
        num_ctx=cfg.voice.num_ctx,
        keep_alive=cfg.voice.keep_alive,
    )


def instance_check(resident: bool) -> InstanceStatus:
    st = check_instance(acquire=resident)
    if not st.ok:
        print(f"[Instance] {'ERROR' if resident else 'warning'}: {st.message_ja()}")
    else:
        print(f"[Instance] {'lock acquired' if resident else 'no resident agent found'}")
    return st


def run_diagnose(config_path: str | None) -> int:
    cfg = load_config(config_path)
    print(format_report(run_diagnostics(cfg)))
    return 0


def run_headless(steps: int, config_path: str | None, apply_sleep_dt: bool, dry_run: bool) -> int:
    import torch

    inst = instance_check(resident=not dry_run)
    if not dry_run and not inst.ok:
        return 2

    cfg = load_config(config_path)
    prec = configure_strict_fp32(seed=cfg.runtime.seed, requested_device=cfg.runtime.device)
    print(
        f"[Precision] device={prec.device} ({prec.device_name}) | "
        f"fp32_mode={prec.fp32_mode} | tf32_disabled={prec.tf32_disabled}"
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # dry-run is read-only: metrics and atlas cache are not written and a mismatching checkpoint is left in place
    engine = MiniFluctlightEngine(
        cfg=cfg,
        device=prec.device,
        metrics_enabled=not dry_run,
        allow_atlas_write=not dry_run,
    )
    wake = engine.load_checkpoint(apply_sleep_dt=apply_sleep_dt, archive_on_mismatch=not dry_run)
    print(
        f"[Wake] loaded={wake.get('loaded')} | schema={wake.get('schema_version')} | "
        f"migrated_from={wake.get('migrated_from')} | sleep_hours={wake.get('sleep_hours', 0.0):.2f} | "
        f"archived_legacy={wake.get('archived_legacy')}"
    )
    if wake.get("warning"):
        print(f"[Wake] warning: {wake['warning']}")

    voice = make_voice(cfg)
    print(f"[Voice] {voice.status_text()}")

    lat: list[float] = []
    for i in range(steps):
        t = engine.tick(allow_nap=not dry_run)
        lat.append(t.latency_ms)
        if i == 0:
            print(f"[Shapes] {t.shapes} | screen_capture_ok={t.capture_ok}")
        belief_top = max(t.pomdp_belief.items(), key=lambda kv: kv[1])
        print(
            f"[Step {i + 1}/{steps}] app={t.app_name} | vis_err={t.vis_pred_err:.4f} (z={t.vfe_zscore:+.2f}) | "
            f"intero_err={t.intero_pred_err:.4f} | GWT={t.gwt_winner} | "
            f"POMDP={belief_top[0]}({belief_top[1]:.2f})->{t.action}(#{t.target_patch}) | "
            f"Mem={t.memory_count} | Latency={t.latency_ms:.2f}ms | VRAM={t.vram_alloc_mb:.1f}/{t.vram_peak_mb:.1f} MB"
        )
        if dry_run:
            print(
                f"  Intero: A={t.arousal:.2f} C={t.curiosity:.2f} F={t.fatigue:.2f} S={t.stability:.2f} "
                f"V={t.valence:+.2f} prior_w={t.prior_weight:.2f} | NE={t.ne:.2f} ACh={t.ach:.2f} DA={t.da:+.2f}"
            )
            print(f"  Dream (H={t.dream_horizon}): " + " | ".join(
                f"{a[:6]} ep={t.dream_table[a]['epistemic']:.2e} lat={t.latent_epistemic.get(a, 0):.2f} "
                f"homeo={t.homeo_value.get(a, 0):+.4f}" for a in t.dream_table))
            print(f"  q_pi={ {k: round(v, 3) for k, v in t.q_pi.items()} } | habits ln E={ {k: round(v, 2) for k, v in t.habit_prior.items()} }")
            print(
                f"  v4.0-P2: g_event={t.g_event:.2f} | rho_sync={t.rho_sync:.2f} (halt={t.halted_by_sync}) | "
                f"flow={t.flow_score:.2f} struggle={t.struggle_score:.2f} C_int_eff={t.effective_interrupt_cost:.2f} | "
                f"slow_rank={t.slow_eff_rank:.1f} std={t.slow_min_std:.3f} rb={t.slow_rollback_count} | "
                f"cfc_grad={t.cfc_grad_norm:.3f}"
            )
            print(
                f"  v4.0-P3: bPC_ood={t.bpc_ood_energy:.4f} (imp={t.bpc_imputed}) | "
                f"viability={t.viability:.2f} | phi_s~={t.gwt_phi_proxy:.4f} | "
                f"elig_dw={t.elig_dw_max:.5f} | causal_edges={t.causal_edge_count} | comp={t.self_competence:.2f}"
            )
            print(f"  v3: screen unknown={t.unknown_score:.2f} (raw {t.uncertainty_raw:.2f}) concept='{t.concept_label or '-'}' "
                  f"ask_concept={t.ask_concept} | wm_conf={t.wm_confidence:.2f} | outcome value="
                  + " ".join(f"{a[:5]}={t.outcome_value.get(a, 0.0):+.2f}" for a in t.q_pi))
            print(f"  v3.5: surprise={t.surprise:+.2f} think_depth={t.think_depth} (+{t.think_ms:.1f} ms) "
                  f"trace={t.think_trace} | concept thr={t.concept_threshold:.3f} readiness={t.concept_readiness:.2f}")
            print(f"  v4.0-P1: atlas={t.atlas_active} gaze='{t.gaze_target_label}' "
                  f"fovea_verified={t.fovea_verified} kl_gain={t.fovea_kl_gain:.3f}")
        if i + 1 < steps:
            time.sleep(0.25 if dry_run else cfg.runtime.tick_interval_sec)

    if dry_run:
        warm = lat[1:] if len(lat) > 1 else lat
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
        reserved = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0
        print(
            f"[Summary] tick latency first={lat[0]:.1f} ms, warm mean={sum(warm) / len(warm):.1f} ms | "
            f"peak VRAM allocated={peak:.1f} MB (reserved {reserved:.1f} MB) | writes: none (dry-run)"
        )
    engine.release_gpu_memory()
    inst.release()
    return 0


def run_gui(config_path: str | None, apply_sleep_dt: bool) -> int:
    from PySide6.QtWidgets import QApplication
    from fluctlight_desktop.ui.overlay import FluctlightOverlayApp

    inst = instance_check(resident=True)
    if not inst.ok:  # never load a second brain: warn in a dialog and exit before touching state/ or the GPU
        qt_tmp = QApplication(sys.argv)
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.warning(None, "Mini-Fluctlight", inst.message_ja())
        del qt_tmp
        return 2

    cfg = load_config(config_path)
    prec = configure_strict_fp32(seed=cfg.runtime.seed, requested_device=cfg.runtime.device)
    engine = MiniFluctlightEngine(cfg=cfg, device=prec.device)
    wake = engine.load_checkpoint(apply_sleep_dt=apply_sleep_dt)
    voice = make_voice(cfg)
    guard = (
        make_guard(engine.text_encoder.encode, cfg.voice)
        if cfg.voice.guard_enabled else None
    )
    diags = run_diagnostics(cfg)
    print(format_report(diags))

    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(False)
    overlay = FluctlightOverlayApp(
        app=qt_app, cfg=cfg, engine=engine, voice=voice, wake_report=wake,
        guard=guard, diagnostics=diags, instance_lock=inst,
    )
    overlay.start()
    return qt_app.exec()


def main() -> int:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # Japanese diagnostics on a cp932 console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    apply_sleep_dt = not args.no_sleep_dt
    if args.diagnose:
        return run_diagnose(args.config)
    if args.dry_run:
        return run_headless(steps=3, config_path=args.config, apply_sleep_dt=apply_sleep_dt, dry_run=True)
    if args.headless_steps > 0:
        return run_headless(args.headless_steps, args.config, apply_sleep_dt, dry_run=False)
    return run_gui(config_path=args.config, apply_sleep_dt=apply_sleep_dt)


if __name__ == "__main__":
    raise SystemExit(main())
