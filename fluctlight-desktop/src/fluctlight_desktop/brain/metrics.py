"""Growth metrics: windowed aggregation in RAM, buffered append to state/metrics.jsonl.

SSD policy (AGENTS.md section 4): ticks are aggregated into one "window" row per
`window_ticks` ticks (default 40 ticks x 1.5 s = 1 min). Rows are appended only when
`flush_rows` rows are pending or `flush_interval_sec` has elapsed (default 15 rows / 15 min),
plus on save / exit. Every number written is a measured value from the running brain.

Row types
    window  per-app prediction-error means, action histogram, interoception means, habit costs,
            v3.5 thinking-depth histogram (how often a surprising moment bought deliberation, and whether
            deliberation changed the decision)
    nap     one consolidation (mode, loss before/after, trigger)
    speech  outcome of one autonomous utterance (accepted / ignored / dismissed)
v2.0 per-tick rows (no "type" key) are still readable for the HUD.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import time
from typing import Any


class _Window:
    def __init__(self) -> None:
        self.t0: float | None = None
        self.ticks = 0
        self.apps: dict[str, dict[str, float]] = {}
        self.actions: dict[str, int] = {}
        self.sums: dict[str, float] = {}
        self.vram_peak = 0.0
        self.last: dict[str, Any] = {}
        self.chat_n = 0
        self.chat_valence = 0.0
        self.think_depth: dict[str, int] = {}
        self.think_changed = 0
        self.think_ms = 0.0

    def add(self, t: Any) -> None:
        if self.t0 is None:
            self.t0 = float(t.timestamp)
        self.ticks += 1
        app = str(t.app_name)[:64]
        a = self.apps.setdefault(app, {"n": 0.0, "vis_err": 0.0, "extero_err": 0.0, "online_loss": 0.0, "vfe_z": 0.0})
        a["n"] += 1.0
        a["vis_err"] += float(t.vis_pred_err)
        a["extero_err"] += float(t.extero_err)
        a["online_loss"] += float(t.online_loss)
        a["vfe_z"] += float(t.vfe_zscore)
        self.actions[t.action] = self.actions.get(t.action, 0) + 1
        for key in (
            "valence", "fatigue", "curiosity", "arousal", "prior_weight",
            "latency_ms", "intero_pred_err", "epistemic_global",
            "viability", "gwt_phi_proxy", "bpc_ood_energy", "self_competence",
        ):
            self.sums[key] = self.sums.get(key, 0.0) + float(getattr(t, key, 0.0))
        self.vram_peak = max(self.vram_peak, float(t.vram_peak_mb))
        d = int(getattr(t, "think_depth", 1) or 1)
        self.think_depth[str(d)] = self.think_depth.get(str(d), 0) + 1
        trace = getattr(t, "think_trace", None) or []
        if len(trace) > 1 and trace[0][1] != trace[-1][1]:
            self.think_changed += 1
        self.think_ms += float(getattr(t, "think_ms", 0.0))
        self.last = {
            "mem_n": int(t.memory_count),
            "nap_count": int(t.nap_count),
            "speech_cost": round(float(t.speech_cost), 4),
            "interrupt_cost": round(float(t.interrupt_cost), 4),
            "min_std_b": round(float(t.min_std_b), 4),
        }
        if t.user_intent:
            self.chat_n += 1
            self.chat_valence += float(t.user_intent.get("valence", 0.0))

    def to_row(self, end_ts: float) -> dict[str, Any]:
        n = max(1, self.ticks)
        apps = {
            k: {
                "n": int(v["n"]),
                "vis_err": round(v["vis_err"] / v["n"], 5),
                "extero_err": round(v["extero_err"] / v["n"], 5),
                "online_loss": round(v["online_loss"] / v["n"], 5),
                "vfe_z": round(v["vfe_z"] / v["n"], 3),
            }
            for k, v in self.apps.items()
        }
        row: dict[str, Any] = {
            "type": "window",
            "ts": round(end_ts, 3),
            "t0": round(self.t0 or end_ts, 3),
            "ticks": self.ticks,
            "apps": apps,
            "actions": dict(self.actions),
            "vram_peak_mb": round(self.vram_peak, 1),
            "chat_n": self.chat_n,
            "think_depth": dict(self.think_depth),
            "think_changed": self.think_changed,
            "think_ms_mean": round(self.think_ms / n, 3),
        }
        for key, val in self.sums.items():
            row[f"{key}_mean"] = round(val / n, 5)
        if self.chat_n:
            row["chat_valence_mean"] = round(self.chat_valence / self.chat_n, 3)
        row.update(self.last)
        return row


class GrowthMetrics:
    def __init__(
        self,
        path: Path,
        window_ticks: int = 40,
        flush_rows: int = 15,
        flush_interval_sec: float = 900.0,
        enabled: bool = True,
    ) -> None:
        self.path = Path(path)
        self.window_ticks = max(1, int(window_ticks))
        self.flush_rows = max(1, int(flush_rows))
        self.flush_interval_sec = float(flush_interval_sec)
        self.enabled = enabled
        self.pending: list[dict[str, Any]] = []
        self.session_rows: deque[dict[str, Any]] = deque(maxlen=3000)
        self._win = _Window()
        self._last_flush = time.time()
        self.flush_count = 0
        self.rows_written = 0

    # ------------------------------------------------------------------ input
    def observe_tick(self, t: Any) -> None:
        self._win.add(t)
        if self._win.ticks >= self.window_ticks:
            self._emit(self._win.to_row(float(t.timestamp)))
            self._win = _Window()
        self.maybe_flush(float(t.timestamp))

    def log_event(self, kind: str, **fields: Any) -> dict[str, Any]:
        row = {"type": kind, "ts": round(float(fields.pop("ts", time.time())), 3)}
        for k, v in fields.items():
            row[k] = round(v, 5) if isinstance(v, float) else v
        self._emit(row)
        return row

    def _emit(self, row: dict[str, Any]) -> None:
        self.session_rows.append(row)
        if self.enabled:
            self.pending.append(row)

    # ------------------------------------------------------------------ output
    def maybe_flush(self, now: float | None = None) -> None:
        if not self.enabled or not self.pending:
            return
        now = time.time() if now is None else now
        if len(self.pending) >= self.flush_rows or (now - self._last_flush) >= self.flush_interval_sec:
            self.flush()

    def flush(self, close_window: bool = False, path: Path | None = None) -> int:
        if close_window and self._win.ticks > 0:
            self._emit(self._win.to_row(time.time()))
            self._win = _Window()
        if not self.enabled or not self.pending:
            return 0
        target = Path(path) if path is not None else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.pending))
        n = len(self.pending)
        self.pending.clear()
        self._last_flush = time.time()
        self.flush_count += 1
        self.rows_written += n
        return n

    # ------------------------------------------------------------------ reading (HUD)
    @staticmethod
    def read_rows(path: Path, max_rows: int = 6000) -> list[dict[str, Any]]:
        p = Path(path)
        if not p.exists():
            return []
        rows: deque[dict[str, Any]] = deque(maxlen=max_rows)
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
        return list(rows)

    def all_rows(self) -> list[dict[str, Any]]:
        """Rows on disk + this session's rows that are not yet written (read-only)."""
        rows = self.read_rows(self.path) if self.path.exists() else []
        return rows + list(self.pending) if self.enabled else rows + list(self.session_rows)

    @staticmethod
    def summarize(rows: list[dict[str, Any]], top_apps: int = 4) -> dict[str, Any]:
        """Series for the growth tab: per-app error trend, speech acceptance rate, nap count."""
        app_series: dict[str, list[tuple[float, float]]] = {}
        app_counts: dict[str, int] = {}
        legacy_acc: dict[str, list[tuple[float, float]]] = {}
        accept_series: list[tuple[float, float]] = []
        nap_series: list[tuple[float, int]] = []
        nap_modes: dict[str, int] = {}
        loss_drop: list[tuple[float, float]] = []
        outcome_counts = {"accepted": 0, "ignored": 0, "dismissed": 0}
        cost_series: list[tuple[float, float, float]] = []
        n_naps = 0
        window_err: list[tuple[float, float, float]] = []  # (t0, ts, tick-weighted mean vis_err over apps)
        nap_ts: list[float] = []
        think_hist: dict[str, int] = {}
        think_changed = 0

        for r in rows:
            kind = r.get("type")
            ts = float(r.get("ts", 0.0))
            if kind == "window":
                tot = sum(int(st.get("n", 0)) for st in (r.get("apps") or {}).values())
                if tot:
                    werr = sum(float(st.get("vis_err", 0.0)) * int(st.get("n", 0)) for st in r["apps"].values()) / tot
                    window_err.append((float(r.get("t0", ts)), ts, werr))
                for d, c in (r.get("think_depth") or {}).items():
                    think_hist[str(d)] = think_hist.get(str(d), 0) + int(c)
                think_changed += int(r.get("think_changed", 0))
                for app, st in (r.get("apps") or {}).items():
                    app_series.setdefault(app, []).append((ts, float(st.get("vis_err", 0.0))))
                    app_counts[app] = app_counts.get(app, 0) + int(st.get("n", 0))
                if "speech_cost" in r:
                    cost_series.append((ts, float(r["speech_cost"]), float(r.get("interrupt_cost", 0.0))))
            elif kind == "nap":
                n_naps += 1
                nap_ts.append(ts)
                mode = str(r.get("mode", "?"))
                nap_modes[mode] = nap_modes.get(mode, 0) + 1
                nap_series.append((ts, n_naps))
                lb, la = float(r.get("loss_before", 0.0)), float(r.get("loss_after", 0.0))
                if lb > 0:
                    loss_drop.append((ts, (lb - la) / lb))
            elif kind == "speech":
                out = str(r.get("outcome", ""))
                if out in outcome_counts:
                    outcome_counts[out] += 1
                    total = sum(outcome_counts.values())
                    accept_series.append((ts, outcome_counts["accepted"] / max(1, total)))
            elif kind is None and "vis_err" in r and "app" in r:
                # v2.0 per-tick rows: bucket 40 consecutive rows per app into one point
                app = str(r["app"])
                buf = legacy_acc.setdefault(app, [])
                buf.append((ts, float(r["vis_err"])))
                app_counts[app] = app_counts.get(app, 0) + 1
                if len(buf) >= 40:
                    app_series.setdefault(app, []).append((buf[-1][0], sum(v for _, v in buf) / len(buf)))
                    buf.clear()
        for app, buf in legacy_acc.items():
            if buf:
                app_series.setdefault(app, []).append((buf[-1][0], sum(v for _, v in buf) / len(buf)))

        # nap effect: prediction error in the windows within `span` before vs after each nap (measured, not modelled)
        span = 900.0
        nap_effect: list[tuple[float, float, float]] = []
        for tn in nap_ts:
            before = [e for t0, t1, e in window_err if tn - span <= t1 <= tn]
            after = [e for t0, t1, e in window_err if tn <= t0 <= tn + span]
            if before and after:
                nap_effect.append((tn, sum(before) / len(before), sum(after) / len(after)))
        n_think = sum(think_hist.values())

        ranked = sorted(app_counts, key=lambda a: app_counts[a], reverse=True)[:top_apps]
        for app in app_series:
            app_series[app].sort()
        total_out = sum(outcome_counts.values())
        return {
            "apps": {a: app_series.get(a, []) for a in ranked},
            "app_counts": {a: app_counts[a] for a in ranked},
            "acceptance": accept_series,
            "acceptance_rate": (outcome_counts["accepted"] / total_out) if total_out else None,
            "outcomes": outcome_counts,
            "naps": nap_series,
            "nap_total": n_naps,
            "nap_modes": nap_modes,
            "nap_loss_drop": loss_drop,
            "costs": cost_series,
            "nap_effect": nap_effect,
            "think_depth": dict(sorted(think_hist.items())),
            "think_rate": (1.0 - think_hist.get("1", 0) / n_think) if n_think else None,
            "think_changed": think_changed,
            "rows": len(rows),
        }
