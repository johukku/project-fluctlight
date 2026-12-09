"""Growth summary from state/metrics.jsonl (read-only; writes nothing).

Prints, from measured rows only:
  - per-app visual prediction error: first vs last quarter of the windows (does the world model get better?)
  - nap effect: tick-weighted prediction error in the 15 min before vs after each nap, and the nap's own loss drop
  - autonomous speech: accepted / ignored / dismissed and the acceptance rate per act
  - v3.5 thinking depth: how often surprise bought deliberation and how often it changed the decision

Usage:
  uv run python scripts/growth_summary.py                 # state/metrics.jsonl from config.yaml
  uv run python scripts/growth_summary.py --path X.jsonl
  uv run python scripts/growth_summary.py --dry-run       # synthetic rows in RAM, shows the format, reads/writes nothing
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fluctlight_desktop.brain.metrics import GrowthMetrics  # noqa: E402


def _synthetic_rows() -> list[dict[str, Any]]:
    """A made-up day for --dry-run only (clearly labelled as synthetic in the output)."""
    rng = random.Random(0)
    rows: list[dict[str, Any]] = []
    t = 1_700_000_000.0
    err = {"Code.exe": 0.30, "chrome.exe": 0.40}
    for w in range(60):
        apps = {}
        for a in err:
            err[a] *= 0.985
            apps[a] = {"n": 20, "vis_err": round(err[a] + rng.uniform(-0.02, 0.02), 5), "extero_err": 0.0,
                       "online_loss": 0.0, "vfe_z": 0.0}
        depth = {"1": 37, "2": 2, "3": 1} if w % 5 == 0 else {"1": 40}
        rows.append({"type": "window", "t0": t, "ts": t + 60.0, "ticks": 40, "apps": apps, "actions": {},
                     "think_depth": depth, "think_changed": 1 if w % 10 == 0 else 0,
                     "viability_mean": round(0.74 + rng.uniform(-0.04, 0.04), 4),
                     "gwt_phi_proxy_mean": round(0.18 + 0.002 * w + rng.uniform(-0.01, 0.01), 4),
                     "bpc_ood_energy_mean": round(max(0.05, 0.32 - 0.003 * w), 4),
                     "self_competence_mean": round(min(0.95, 0.55 + 0.004 * w), 4)})
        t += 60.0
        if w in (20, 45):
            rows.append({"type": "nap", "ts": t, "mode": "adamw", "loss_before": 0.4, "loss_after": 0.25})
            for a in err:
                err[a] *= 0.9
        if w % 7 == 3:
            rows.append({"type": "speech", "ts": t, "act": rng.choice(["ASK_QUESTION", "OFFER_INSIGHT", "EMPATHIZE_REST"]),
                         "outcome": rng.choice(["accepted", "ignored", "dismissed", "accepted"])})
    return rows


def report(rows: list[dict[str, Any]]) -> str:
    s = GrowthMetrics.summarize(rows, top_apps=6)
    out = [f"rows: {s['rows']} (window {sum(1 for r in rows if r.get('type') == 'window')}, "
           f"nap {s['nap_total']}, speech {sum(s['outcomes'].values())})"]
    if rows:
        ts = [float(r.get("ts", 0.0)) for r in rows if r.get("ts")]
        if ts:
            span_h = (max(ts) - min(ts)) / 3600.0
            out.append(f"period: {time.strftime('%Y-%m-%d %H:%M', time.localtime(min(ts)))} .. "
                       f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(max(ts)))} ({span_h:.1f} h)")
    out.append("\n[1] per-app prediction error (1 - cos), first quarter -> last quarter of its windows")
    for app, pts in s["apps"].items():
        if len(pts) < 4:
            out.append(f"  {app:24s} n_ticks={s['app_counts'][app]:6d}  only {len(pts)} windows (need >= 4)")
            continue
        q = max(1, len(pts) // 4)
        a = sum(v for _, v in pts[:q]) / q
        b = sum(v for _, v in pts[-q:]) / q
        out.append(f"  {app:24s} n_ticks={s['app_counts'][app]:6d}  {a:.4f} -> {b:.4f}  ({(b - a) / max(a, 1e-9):+.1%})")
    out.append("\n[2] nap effect (tick-weighted error, 15 min before vs after; nap loss drop on its own buffer)")
    eff = s["nap_effect"]
    if eff:
        for tn, b, a in eff[-10:]:
            out.append(f"  {time.strftime('%m-%d %H:%M', time.localtime(tn))}  {b:.4f} -> {a:.4f}  ({(a - b) / max(b, 1e-9):+.1%})")
        mb = sum(b for _, b, _ in eff) / len(eff)
        ma = sum(a for _, _, a in eff) / len(eff)
        better = sum(1 for _, b, a in eff if a < b)
        out.append(f"  mean {mb:.4f} -> {ma:.4f} ({(ma - mb) / max(mb, 1e-9):+.1%}); error fell after {better}/{len(eff)} naps")
    else:
        out.append("  no nap with windows on both sides yet")
    drop = [d for _, d in s["nap_loss_drop"]]
    if drop:
        out.append(f"  nap buffer loss drop: mean {sum(drop) / len(drop):+.1%} over {len(drop)} naps, modes {s['nap_modes']}")
    out.append("\n[3] autonomous speech outcomes")
    oc = s["outcomes"]
    rate = "-" if s["acceptance_rate"] is None else f"{s['acceptance_rate']:.0%}"
    out.append(f"  accepted {oc['accepted']} / ignored {oc['ignored']} / dismissed {oc['dismissed']}  acceptance {rate}")
    per_act: dict[str, dict[str, int]] = {}
    for r in rows:
        if r.get("type") == "speech" and r.get("outcome") in oc:
            d = per_act.setdefault(str(r.get("act", "?")), {"accepted": 0, "ignored": 0, "dismissed": 0})
            d[str(r["outcome"])] += 1
    for act, d in sorted(per_act.items()):
        n = sum(d.values())
        out.append(f"  {act:16s} n={n:3d} accepted {d['accepted'] / n:.0%} ignored {d['ignored'] / n:.0%} dismissed {d['dismissed'] / n:.0%}")
    out.append("\n[4] adaptive thinking depth (v3.5)")
    if s["think_rate"] is None:
        out.append("  no v3.5 window rows yet")
    else:
        out.append(f"  depth histogram {s['think_depth']}; deliberated on {s['think_rate']:.1%} of ticks; "
                   f"deliberation changed the decision {s['think_changed']} times")
    p3_rows = [r for r in rows if r.get("type") == "window" and "viability_mean" in r]
    out.append("\n[5] v4.0 Phase 3 existential homeostasis, bPC OOD & phi_s~")
    if not p3_rows:
        out.append("  no v4.0 Phase 3 window rows yet")
    else:
        v_mean = sum(float(r.get("viability_mean", 0.0)) for r in p3_rows) / len(p3_rows)
        phi_mean = sum(float(r.get("gwt_phi_proxy_mean", 0.0)) for r in p3_rows) / len(p3_rows)
        bpc_mean = sum(float(r.get("bpc_ood_energy_mean", 0.0)) for r in p3_rows) / len(p3_rows)
        comp_mean = sum(float(r.get("self_competence_mean", 0.0)) for r in p3_rows) / len(p3_rows)
        out.append(
            f"  windows={len(p3_rows)} | viability={v_mean:.3f} | phi_s~={phi_mean:.4f} | "
            f"bPC_ood={bpc_mean:.4f} | self_competence={comp_mean:.3f}"
        )
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None)
    ap.add_argument("--dry-run", action="store_true", help="synthetic rows in RAM; reads and writes nothing")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    if args.dry_run:
        rows = _synthetic_rows()
        print("[dry-run] SYNTHETIC rows (format check only, not measurements)")
    else:
        if args.path:
            path = Path(args.path)
        else:
            from fluctlight_desktop.config import load_config

            path = Path(load_config().resolve_metrics_path())
        if not path.exists():
            print(f"no metrics file at {path}")
            return 1
        rows = GrowthMetrics.read_rows(path, max_rows=200_000)
        print(f"source: {path} ({path.stat().st_size / 1024:.0f} KB, read-only)")
    print(report(rows))
    print(f"\n(summary computed in {(time.perf_counter() - t0) * 1000:.0f} ms, nothing written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
