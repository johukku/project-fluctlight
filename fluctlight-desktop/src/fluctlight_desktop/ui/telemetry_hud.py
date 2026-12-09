"""Tabbed telemetry HUD (v4.1): Live / Growth / Values (A, C) / Memory explorer.

Live      Active Influences board, Interoception & Dynamics, v4.0 Brain Core metrics, L1 JEPAxCfC,
          Dream rollouts, Social POMDP EFE, GWT / Neuromodulation / AST, Torchhd memory
Growth    state/metrics.jsonl (read-only) + unsaved rows + Phase 3 metrics snapshot
Values    Social POMDP likelihood A (learned vs initial), preferences C, learned habit costs
Memory    Torchhd episodes, taught concepts, and Causal Edges / Self-Competence summary
"""

from __future__ import annotations

from collections import deque
import time
from typing import Any, Callable
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fluctlight_desktop.brain.metrics import GrowthMetrics
from fluctlight_desktop.brain.social_pomdp import SOCIAL_ACTIONS, SOCIAL_OBS, SOCIAL_STATES

ACT_SHORT = {
    "STAY_QUIET": "QUIET",
    "SACCADE_ZOOM": "ZOOM",
    "ASK_QUESTION": "ASK",
    "OFFER_INSIGHT": "INSIGHT",
    "EMPATHIZE_REST": "REST",
}

ACT_LABELS = {
    "STAY_QUIET": "静観 (QUIET)",
    "SACCADE_ZOOM": "拡大注視 (ZOOM)",
    "ASK_QUESTION": "質問 (ASK)",
    "OFFER_INSIGHT": "気づき共有 (INSIGHT)",
    "EMPATHIZE_REST": "休憩提案 (REST)",
}

STATE_LABELS = {
    "FOCUSED": "集中中 (FOCUSED)",
    "STUCK": "行き詰まり (STUCK)",
    "RELAXED": "くつろぎ (RELAXED)",
    "AWAY": "離席中 (AWAY)",
}

OBS_LABELS = {
    "STEADY_WORK": "順調作業 (STEADY)",
    "HIGH_SURPRISE_STUCK": "驚異・詰まり (STUCK)",
    "USER_ENGAGED": "対話反応 (ENGAGED)",
    "USER_DISMISSED": "拒否・スルー (DISMISSED)",
    "LONG_IDLE": "長時間放置 (IDLE)",
}

MOOD_LABELS = {
    "Tired": "眠い (Tired)",
    "Surprised": "びっくり (Surprised)",
    "Uneasy": "そわそわ (Uneasy)",
    "Curious": "わくわく (Curious)",
    "Happy": "うれしい (Happy)",
    "Focused": "集中 (Focused)",
    "Calm": "おだやか (Calm)",
}

SERIES_COLORS = [
    QColor(72, 224, 255),
    QColor(255, 190, 68),
    QColor(140, 235, 140),
    QColor(235, 120, 200),
]

HUD_STYLE = """
QWidget { background-color: #0b101b; color: #e4ecfa; font-family: "Yu Gothic UI", "Segoe UI", sans-serif; font-size: 11px; }
QFrame#sectionCard { background-color: #101829; border: 1px solid #243554; border-radius: 8px; }
QFrame#influenceCard { background-color: #111c32; border: 1px solid #35588c; border-radius: 9px; }
QFrame#metricTile { background-color: #0d1524; border: 1px solid #1e2d48; border-radius: 6px; }
QScrollArea { border: none; background-color: #0b101b; }
QLabel.section { color: #7cdfff; font-weight: bold; font-size: 11px; }
QLabel.subhint { color: #8ea5c7; font-size: 9.5px; }
QLabel.mono { font-family: Consolas, "Yu Gothic UI"; font-size: 10px; color: #d8e5f8; }
QProgressBar { border: 1px solid #263248; border-radius: 4px; background: #131b2b; text-align: center; height: 15px; font-size: 10px; color: #f0f6ff; }
QProgressBar::chunk { border-radius: 3px; }
QPushButton { background-color: #19253b; border: 1px solid #30476e; border-radius: 5px; padding: 5px 8px; color: #e4ecfa; }
QPushButton:hover { background-color: #243656; }
QPushButton#danger { background-color: #351a27; border-color: #7c3552; }
QPushButton#danger:hover { background-color: #4b2336; }
QTabWidget::pane { border: 1px solid #263248; border-radius: 6px; }
QTabBar::tab { background: #131b2b; padding: 6px 10px; border: 1px solid #263248; border-top-left-radius: 5px; border-top-right-radius: 5px; }
QTabBar::tab:selected { background: #213457; color: #b7e9ff; font-weight: bold; }
QTableWidget { background-color: #101829; gridline-color: #263248; font-size: 10px; }
QHeaderView::section { background-color: #19253b; color: #b7e9ff; border: 1px solid #263248; padding: 3px; }
QLineEdit, QComboBox { background-color: #141e33; border: 1px solid #354c75; border-radius: 4px; padding: 4px; }
"""


def _section(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("class", "section")
    lbl.setWordWrap(True)
    return lbl


def _mono(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("class", "mono")
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


def _make_card(title: str | None = None, object_name: str = "sectionCard") -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName(object_name)
    lay = QVBoxLayout(card)
    lay.setContentsMargins(10, 8, 10, 8)
    lay.setSpacing(6)
    if title:
        lay.addWidget(_section(title))
    return card, lay


def _wrap_scroll(parent: QWidget) -> tuple[QScrollArea, QVBoxLayout]:
    outer = QVBoxLayout(parent)
    outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    inner = QWidget()
    content_lay = QVBoxLayout(inner)
    content_lay.setContentsMargins(8, 8, 8, 8)
    content_lay.setSpacing(8)
    scroll.setWidget(inner)
    outer.addWidget(scroll)
    return scroll, content_lay


# ---------------------------------------------------------------------------------------- widgets
class ForceBalanceWidget(QWidget):
    """Visual tug-of-war bar comparing Push-to-Speak vs Hold-Back forces."""

    def __init__(self) -> None:
        super().__init__()
        self._push = 0.35
        self._hold = 0.65
        self.setMinimumHeight(24)
        self.setMaximumHeight(28)

    def set_forces(self, push: float, hold: float) -> None:
        self._push = max(0.0, float(push))
        self._hold = max(0.0, float(hold))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.rect().adjusted(1, 2, -1, -2)
        p.fillRect(r, QColor(18, 26, 42))
        p.setPen(QPen(QColor(46, 66, 98), 1))
        p.drawRoundedRect(r, 4, 4)

        total = self._push + self._hold
        ratio = 0.5 if total <= 1e-6 else max(0.08, min(0.92, self._push / total))
        inner = r.adjusted(2, 2, -2, -2)
        pw = int(inner.width() * ratio)
        hw = inner.width() - pw

        p.fillRect(inner.left(), inner.top(), pw, inner.height(), QColor(52, 186, 224, 210))
        p.fillRect(inner.left() + pw, inner.top(), hw, inner.height(), QColor(68, 128, 96, 200))

        # Center marker
        mid = inner.left() + inner.width() // 2
        p.setPen(QPen(QColor(230, 240, 255, 160), 1, Qt.PenStyle.DashLine))
        p.drawLine(mid, inner.top(), mid, inner.bottom())

        p.setFont(QFont("Yu Gothic UI", 8, QFont.Weight.Bold))
        p.setPen(QColor(245, 250, 255))
        push_pct = int(round(ratio * 100))
        hold_pct = 100 - push_pct
        p.drawText(inner.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   f"話したい力 {push_pct}%")
        p.drawText(inner.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   f"控える力 {hold_pct}%")


class ActiveInfluencesCard(QFrame):
    """Top LiveTab board explaining active brain influences, causal summary, and push/hold balance."""

    BADGE_SPECS: list[tuple[str, str, str, str]] = [
        ("flow", "没頭保護中 (Flow 高)", "#143d2b", "#4ade80"),
        ("struggle", "苦戦・迷走検知 (Struggle 高)", "#4a2218", "#ff8a65"),
        ("look_before_speak", "拡大裏取り中 (Look-Before-Speak)", "#103747", "#38bdf8"),
        ("deep_dream", "深い熟考中 (Deep Dream)", "#2e1b4d", "#c084fc"),
        ("bpc_ood", "未知パターン検知 (bPC OOD 高)", "#47320d", "#fbbf24"),
        ("low_viability", "生存性低下・要休息 (Low Viability)", "#4c141d", "#f87171"),
        ("gwt_ignited", "意識点火 (GWT Ignited)", "#112d52", "#60a5fa"),
        ("eligibility", "三因子学習作動 (3-Factor Eligibility)", "#2c3e12", "#a3e635"),
        ("nap", "昼寝・自己修復 (Nap / Repair)", "#2c2452", "#c4b5fd"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("influenceCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        lay.addWidget(_section("★ いま受けている影響 (Active Influences)"))

        # Chip grid (3 columns x up to 3 rows, hidden when inactive)
        self._chip_grid = QGridLayout()
        self._chip_grid.setSpacing(4)
        self.badges: dict[str, QLabel] = {}
        for key, text, bg, fg in self.BADGE_SPECS:
            chip = QLabel(text)
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chip.setWordWrap(True)
            chip.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
                "border-radius: 5px; padding: 3px 6px; font-size: 9.5px; font-weight: bold;"
            )
            chip.setVisible(False)
            self.badges[key] = chip

        self.badge_baseline = QLabel("平常運転・安定観測 (Baseline)")
        self.badge_baseline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge_baseline.setStyleSheet(
            "background-color: #182338; color: #9db4d4; border: 1px solid #354c72; "
            "border-radius: 5px; padding: 3px 8px; font-size: 9.5px; font-weight: bold;"
        )
        self._chip_grid.addWidget(self.badge_baseline, 0, 0)
        lay.addLayout(self._chip_grid)

        self.lbl_causal_summary = QLabel("計測待機中（最初のステップを受信すると因果サマリーを表示します）")
        self.lbl_causal_summary.setWordWrap(True)
        self.lbl_causal_summary.setStyleSheet(
            "background-color: #0c1424; border: 1px solid #203250; border-radius: 6px; "
            "padding: 6px 8px; color: #e8f2ff; font-size: 10.5px;"
        )
        lay.addWidget(self.lbl_causal_summary)

        self.force_bar = ForceBalanceWidget()
        lay.addWidget(self.force_bar)

        self.lbl_force_summary = _mono(
            "話したい力 (好奇心・異常度・苦戦): -  vs  控える力 (集中保護・疲労・習慣コスト): -"
        )
        lay.addWidget(self.lbl_force_summary)
        self.active_badge_keys: list[str] = []

    def update_telemetry(self, t: Any) -> None:
        flow = float(getattr(t, "flow_score", 0.0) or 0.0)
        struggle = float(getattr(t, "struggle_score", 0.0) or 0.0)
        fovea_verified = bool(getattr(t, "fovea_verified", False))
        action = str(getattr(t, "action", "STAY_QUIET") or "STAY_QUIET")
        unknown = float(getattr(t, "unknown_score", 0.0) or 0.0)
        think_depth = int(getattr(t, "think_depth", 1) or 1)
        bpc_ood = float(getattr(t, "bpc_ood_energy", 0.0) or 0.0)
        viability = float(getattr(t, "viability", 1.0) if getattr(t, "viability", None) is not None else 1.0)
        gwt_ignited = bool(getattr(t, "gwt_ignited", False))
        elig_dw = float(getattr(t, "elig_dw_max", 0.0) or 0.0)
        napped = bool(getattr(t, "napped", False))

        lbs_active = (not fovea_verified) and (action == "SACCADE_ZOOM" or unknown >= 0.45)

        states = {
            "flow": flow >= 0.55,
            "struggle": struggle >= 0.55,
            "look_before_speak": lbs_active,
            "deep_dream": think_depth > 1,
            "bpc_ood": bpc_ood >= 0.65,
            "low_viability": viability < 0.45,
            "gwt_ignited": gwt_ignited,
            "eligibility": elig_dw > 0.0,
            "nap": napped,
        }

        # Re-pack visible chips cleanly into 3 columns
        while self._chip_grid.count():
            item = self._chip_grid.takeAt(0)
            if item and item.widget():
                item.widget().setVisible(False)

        active_keys = [k for k, _, _, _ in self.BADGE_SPECS if states.get(k)]
        self.active_badge_keys = active_keys
        if not active_keys:
            self.badge_baseline.setVisible(True)
            self._chip_grid.addWidget(self.badge_baseline, 0, 0, 1, 3)
        else:
            self.badge_baseline.setVisible(False)
            for idx, key in enumerate(active_keys):
                w = self.badges[key]
                w.setVisible(True)
                self._chip_grid.addWidget(w, idx // 3, idx % 3)

        # Build plain Japanese causal summary (1-2 sentences with measured values)
        act_lbl = ACT_LABELS.get(action, action)
        base_ic = float(getattr(t, "interrupt_cost", 0.0) or 0.0)
        eff_ic = float(getattr(t, "effective_interrupt_cost", base_ic) or base_ic)
        patch_idx = int(getattr(t, "target_patch", 0) or 0)
        gaze_label = str(getattr(t, "gaze_target_label", "") or "").strip()
        target_desc = f"区画#{patch_idx} ({gaze_label})" if gaze_label else f"区画#{patch_idx}"
        rho_sync = float(getattr(t, "rho_sync", 0.0) or 0.0)

        sentences: list[str] = []
        if states["flow"]:
            sentences.append(
                f"集中没頭 (Flow {flow:.2f}) を検知しているため、実効割込コストが {base_ic:.2f} → {eff_ic:.2f} に上がり、{act_lbl} を選んでいます。"
            )
        if states["look_before_speak"]:
            sentences.append(
                f"{target_desc} が未確認（未知度 {unknown:.2f}）のため、話す前に 拡大注視 (ZOOM) での中心窩確認を優先しています。"
            )
        if states["struggle"] and len(sentences) < 2:
            sentences.append(
                f"苦戦・迷走気配 (Struggle {struggle:.2f}) により実効割込コストが {eff_ic:.2f} に調整され、{act_lbl} の価値が高まっています。"
            )
        if states["low_viability"] and len(sentences) < 2:
            sentences.append(
                f"生存性 (Viability {viability:.2f}) が低下しているため、GWT 点火閾値を引き上げて負荷を抑えています。"
            )
        if states["bpc_ood"] and len(sentences) < 2:
            sentences.append(
                f"異常度 (bPC OOD {bpc_ood:.2f}) が閾値を超え、普段と異なる未知パターンを警戒しています。"
            )
        if states["deep_dream"] and len(sentences) < 2:
            sentences.append(
                f"深い熟考 (思考深度 {think_depth} / 同期 ρ={rho_sync:.2f}) を行い、{act_lbl} を選びました。"
            )
        if states["nap"] and len(sentences) < 2:
            sentences.append("昼寝・自己修復サイクルが作動し、世界モデルと記憶の整理を行いました。")
        if not sentences:
            sentences.append(
                f"強い割込抑制や異常はなく（Flow {flow:.2f} / Struggle {struggle:.2f} / 生存性 {viability:.2f}）、"
                f"現在は {act_lbl} で様子を見ています。"
            )
        self.lbl_causal_summary.setText(" ".join(sentences[:2]))

        # Action Push vs Hold balance
        curiosity = float(getattr(t, "curiosity", 0.0) or 0.0)
        fatigue = float(getattr(t, "fatigue", 0.0) or 0.0)
        speech_cost = float(getattr(t, "speech_cost", 0.0) or 0.0)
        z_pos = max(0.0, float(getattr(t, "vfe_zscore", 0.0) or 0.0))
        ood_norm = min(1.0, bpc_ood)
        cost_norm = min(1.0, (speech_cost + eff_ic) / 3.0)

        push = 0.35 * curiosity + 0.30 * struggle + 0.20 * ood_norm + 0.15 * min(1.0, z_pos / 2.5)
        hold = 0.35 * flow + 0.25 * fatigue + 0.20 * max(0.0, 1.0 - viability) + 0.20 * cost_norm
        self.force_bar.set_forces(push, hold)
        self.lbl_force_summary.setText(
            f"話したい力={push:.2f} (好奇心 {curiosity:.2f} / 異常度 {bpc_ood:.2f} / 苦戦 {struggle:.2f})  vs  "
            f"控える力={hold:.2f} (没頭 {flow:.2f} / 疲労 {fatigue:.2f} / コスト {speech_cost + eff_ic:.2f})"
        )


class SparklineWidget(QWidget):
    """Rolling exteroceptive surprise z-score."""

    def __init__(self, max_points: int = 60) -> None:
        super().__init__()
        self._values: deque[float] = deque(maxlen=max_points)
        self.setMinimumHeight(48)

    def push(self, val: float) -> None:
        self._values.append(float(val))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, QColor(14, 19, 30, 210))
        p.setPen(QPen(QColor(46, 62, 92), 1))
        p.drawRect(r)
        if len(self._values) < 2:
            return
        vals = list(self._values)
        lo, hi = min(min(vals), -1.0), max(max(vals), 2.5)
        span = max(1e-4, hi - lo)
        y_thr = r.bottom() - ((1.4 - lo) / span) * (r.height() - 8) - 4
        p.setPen(QPen(QColor(255, 130, 90, 140), 1, Qt.PenStyle.DashLine))
        p.drawLine(r.left() + 2, int(y_thr), r.right() - 2, int(y_thr))
        path = QPainterPath()
        for i, v in enumerate(vals):
            x = r.left() + 4 + (i / max(1, len(vals) - 1)) * (r.width() - 8)
            y = r.bottom() - 4 - ((v - lo) / span) * (r.height() - 8)
            path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
        p.setPen(QPen(QColor(72, 224, 255), 1.8))
        p.drawPath(path)


class PatchHeatmapWidget(QWidget):
    """Spatial surprise x forecast uncertainty grid with the saccade target outlined."""

    def __init__(self, cols: int = 4, rows: int = 3) -> None:
        super().__init__()
        self.cols, self.rows = cols, rows
        self._vals: list[float] = [0.0] * (cols * rows)
        self._target = 0
        self.setMinimumHeight(74)

    def update_grid(self, vals: list[float], target_patch: int) -> None:
        self._vals, self._target = list(vals), target_patch
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, QColor(14, 19, 30, 210))
        if not self._vals:
            return
        max_e = max(max(self._vals), 1e-9)
        cw, ch = r.width() / max(1, self.cols), r.height() / max(1, self.rows)
        p.setFont(QFont("Consolas", 8))
        for idx, v in enumerate(self._vals):
            x, y = r.left() + (idx % self.cols) * cw + 2, r.top() + (idx // self.cols) * ch + 2
            k = min(1.0, v / max_e)
            p.fillRect(int(x), int(y), int(cw - 4), int(ch - 4),
                       QColor(int(24 + 215 * k), int(48 + 75 * (1.0 - abs(k - 0.5) * 2.0)), int(110 + 135 * (1.0 - k)), 215))
            hit = idx == self._target
            p.setPen(QPen(QColor(255, 240, 120) if hit else QColor(40, 56, 80), 2.0 if hit else 1.0))
            p.drawRect(int(x), int(y), int(cw - 4), int(ch - 4))
            p.setPen(QColor(240, 246, 255))
            p.drawText(int(x + 4), int(y + 13), f"#{idx}")


class EFEBarWidget(QWidget):
    """Per-act epistemic (cyan), pragmatic (amber/red), habit prior ln E (grey) and q(pi)."""

    def __init__(self) -> None:
        super().__init__()
        self._ep: dict[str, float] = {}
        self._pr: dict[str, float] = {}
        self._habit: dict[str, float] = {}
        self._qpi: dict[str, float] = {}
        self._chosen = "STAY_QUIET"
        self.setMinimumHeight(112)

    def update_efe(self, ep: dict[str, float], pr: dict[str, float], q_pi: dict[str, float],
                   chosen: str, habit: dict[str, float] | None = None) -> None:
        self._ep, self._pr, self._qpi, self._chosen = dict(ep), dict(pr), dict(q_pi), chosen
        self._habit = dict(habit or {})
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, QColor(14, 19, 30, 210))
        p.setFont(QFont("Yu Gothic UI", 8))
        row_h = r.height() / len(SOCIAL_ACTIONS)
        label_w = 136
        q_w = 54
        x0 = r.left() + label_w
        bw = max(48, r.width() - label_w - q_w - 8)
        for i, act in enumerate(SOCIAL_ACTIONS):
            y = r.top() + i * row_h + 2
            p.setPen(QColor(115, 240, 255) if act == self._chosen else QColor(195, 208, 226))
            p.drawText(r.left() + 6, int(y + 13), ACT_LABELS.get(act, ACT_SHORT[act]))
            p.fillRect(int(x0), int(y + 1), int(bw), 16, QColor(28, 36, 54))
            ep = max(0.0, self._ep.get(act, 0.0))
            p.fillRect(int(x0), int(y + 1), min(int(bw), int(ep / 3.0 * bw)), 5, QColor(64, 214, 255))
            pr = self._pr.get(act, 0.0)
            p.fillRect(int(x0), int(y + 6), min(int(bw), int(abs(pr) / 2.0 * bw)), 5,
                       QColor(255, 190, 68) if pr >= 0 else QColor(215, 80, 95))
            hb = abs(min(0.0, self._habit.get(act, 0.0)))
            p.fillRect(int(x0), int(y + 11), min(int(bw), int(hb / 5.0 * bw)), 5, QColor(140, 150, 170))
            p.setPen(QColor(220, 232, 248))
            p.drawText(int(x0 + bw + 6), int(y + 13), f"q={self._qpi.get(act, 0.0):.2f}")


class LineChartWidget(QWidget):
    """Small multi-series time chart (x = unix time)."""

    def __init__(self, min_h: int = 120, y_fmt: str = "{:.3f}") -> None:
        super().__init__()
        self.setMinimumHeight(min_h)
        self.y_fmt = y_fmt
        self._series: list[tuple[str, QColor, list[tuple[float, float]]]] = []
        self._y_range: tuple[float, float] | None = None
        self._step = False
        self._empty_text = "データなし（稼働すると約1分ごとに集計されます）"

    def set_series(self, series: list[tuple[str, QColor, list[tuple[float, float]]]],
                   y_range: tuple[float, float] | None = None, step: bool = False) -> None:
        self._series, self._y_range, self._step = series, y_range, step
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, QColor(14, 19, 30, 210))
        p.setPen(QPen(QColor(46, 62, 92), 1))
        p.drawRect(r)
        pts = [pt for _, _, s in self._series for pt in s]
        p.setFont(QFont("Yu Gothic UI", 8))
        if not pts:
            p.setPen(QColor(127, 150, 184))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return
        xs, ys = [x for x, _ in pts], [y for _, y in pts]
        x_lo, x_hi = min(xs), max(xs)
        y_lo, y_hi = self._y_range if self._y_range else (min(ys), max(ys))
        if y_hi - y_lo < 1e-9:
            y_lo, y_hi = y_lo - 0.5, y_hi + 0.5
        plot = r.adjusted(48, 18, -8, -18)

        def px(x: float) -> float:
            return plot.left() + (0.5 if x_hi == x_lo else (x - x_lo) / (x_hi - x_lo)) * plot.width()

        def py(y: float) -> float:
            return plot.bottom() - (y - y_lo) / (y_hi - y_lo) * plot.height()

        p.setPen(QColor(127, 150, 184))
        p.drawText(r.left() + 4, int(plot.top() + 8), self.y_fmt.format(y_hi))
        p.drawText(r.left() + 4, int(plot.bottom()), self.y_fmt.format(y_lo))
        p.drawText(int(plot.left()), r.bottom() - 3, time.strftime("%m/%d %H:%M", time.localtime(x_lo)))
        p.drawText(int(plot.right() - 74), r.bottom() - 3, time.strftime("%m/%d %H:%M", time.localtime(x_hi)))
        lx = plot.left()
        for name, color, s in self._series:
            if not s:
                continue
            path = QPainterPath()
            for i, (x, y) in enumerate(s):
                if i == 0:
                    path.moveTo(px(x), py(y))
                else:
                    if self._step:
                        path.lineTo(px(x), py(s[i - 1][1]))
                    path.lineTo(px(x), py(y))
            p.setPen(QPen(color, 1.6))
            p.drawPath(path)
            if len(s) == 1:
                p.setBrush(color)
                p.drawEllipse(int(px(s[0][0])) - 2, int(py(s[0][1])) - 2, 4, 4)
            p.setPen(color)
            label = name[:18]
            p.drawText(int(lx), r.top() + 13, label)
            lx += 12 + 8 * len(label)


class MatrixWidget(QWidget):
    """Heatmap of a probability matrix with the change from its initial value in each cell."""

    def __init__(self, row_labels: list[str], col_labels: list[str]) -> None:
        super().__init__()
        self.row_labels, self.col_labels = row_labels, col_labels
        self._vals: list[list[float]] = []
        self._init: list[list[float]] = []
        self.setMinimumHeight(34 + 28 * len(row_labels))

    def set_matrix(self, vals: list[list[float]], init: list[list[float]]) -> None:
        self._vals, self._init = vals, init
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, QColor(14, 19, 30, 210))
        if not self._vals:
            return
        p.setFont(QFont("Yu Gothic UI", 8))
        label_w = 172
        x0, y0 = r.left() + label_w, r.top() + 22
        cw = (r.width() - label_w - 4) / max(1, len(self.col_labels))
        ch = (r.height() - 24) / max(1, len(self.row_labels))
        p.setPen(QColor(183, 233, 255))
        for j, c in enumerate(self.col_labels):
            p.drawText(int(x0 + j * cw + 3), int(r.top() + 15), c[:12])
        for i, row in enumerate(self._vals):
            p.setPen(QColor(210, 222, 240))
            p.drawText(r.left() + 6, int(y0 + i * ch + ch * 0.62), self.row_labels[i])
            for j, v in enumerate(row):
                k = max(0.0, min(1.0, v))
                p.fillRect(int(x0 + j * cw + 1), int(y0 + i * ch + 1), int(cw - 2), int(ch - 2),
                           QColor(int(20 + 40 * k), int(40 + 150 * k), int(70 + 170 * k)))
                d = v - self._init[i][j] if self._init else 0.0
                p.setPen(QColor(240, 246, 255))
                p.drawText(int(x0 + j * cw + 4), int(y0 + i * ch + ch * 0.44), f"{v:.2f}")
                if abs(d) >= 0.005:
                    p.setPen(QColor(140, 235, 140) if d > 0 else QColor(255, 120, 120))
                    p.drawText(int(x0 + j * cw + 4), int(y0 + i * ch + ch * 0.88), f"{d:+.2f}")


class PreferenceBarWidget(QWidget):
    """Preference vector C: current value (bar) vs initial value (white tick)."""

    def __init__(self, labels: list[str]) -> None:
        super().__init__()
        self.labels = labels
        self._cur: list[float] = []
        self._init: list[float] = []
        self.setMinimumHeight(26 * len(labels) + 8)

    def set_values(self, cur: list[float], init: list[float]) -> None:
        self._cur, self._init = cur, init
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, QColor(14, 19, 30, 210))
        if not self._cur:
            return
        p.setFont(QFont("Yu Gothic UI", 8))
        label_w = 172
        val_w = 72
        bar_area = max(60, r.width() - label_w - val_w - 8)
        x_mid = r.left() + label_w + bar_area / 2
        half = bar_area / 2
        row_h = r.height() / len(self.labels)
        p.setPen(QPen(QColor(70, 90, 120), 1))
        p.drawLine(int(x_mid), r.top(), int(x_mid), r.bottom())
        for i, lab in enumerate(self.labels):
            y = r.top() + i * row_h
            v, v0 = self._cur[i], self._init[i]
            w = int(min(1.0, abs(v) / 3.0) * half)
            col = QColor(255, 190, 68) if v >= 0 else QColor(215, 80, 95)
            p.fillRect(int(x_mid) if v >= 0 else int(x_mid) - w, int(y + 6), w, int(row_h - 12), col)
            x_init = x_mid + max(-1.0, min(1.0, v0 / 3.0)) * half
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.drawLine(int(x_init), int(y + 4), int(x_init), int(y + row_h - 4))
            p.setPen(QColor(210, 222, 240))
            p.drawText(r.left() + 6, int(y + row_h * 0.68), lab)
            p.drawText(int(r.right() - val_w), int(y + row_h * 0.68), f"{v:+.2f}({v - v0:+.2f})")


# ---------------------------------------------------------------------------------------- tabs
class LiveTab(QWidget):
    CORE_METRICS_SPEC: list[tuple[str, str, str]] = [
        ("g_event", "イベント境界 (g_event)", "画面展開の区切り検知"),
        ("rho_sync", "思考同期 (CTM ρ_sync)", "高いほど脳内同期・即決"),
        ("c_int_eff", "実効割込コスト (C_int_eff)", "高いほど話しかけを控える"),
        ("slow_rank", "Slow有効ランク (slow_rank)", "長期表現の多様性"),
        ("bpc_ood", "異常度 (bPC OOD)", "高いほど未知画面パターン"),
        ("imputation", "欠落補完 (Imputation)", "視覚欠落の補完作動"),
        ("phi_proxy", "統合度プロキシ (φs~)", "情報の統合度合い"),
        ("elig_dw", "三因子更新 (Eligibility ΔW)", "遅延報酬による学習幅"),
        ("causal_edges", "因果エッジ (Causal Edges)", "行動→結果の結びつき数"),
        ("self_comp", "自己信頼度 (Self-Competence)", "高いほど自己予測が安定"),
    ]

    def __init__(self, grid_cols: int, grid_rows: int) -> None:
        super().__init__()
        self.scroll_area, root = _wrap_scroll(self)

        # Context header bar
        ctx_card, ctx_lay = _make_card()
        self.lbl_context = QLabel("気分 (Mood): - | アプリ (App): - | 放置 (Idle): 0s")
        self.lbl_context.setWordWrap(True)
        self.lbl_context.setStyleSheet("color: #d9ecff; font-weight: bold;")
        ctx_lay.addWidget(self.lbl_context)
        root.addWidget(ctx_card)

        # Track 3-1: Top new card "Active Influences"
        self.influences_card = ActiveInfluencesCard()
        root.addWidget(self.influences_card)

        # Interoception & Dynamics meters (2-column grid with %)
        meter_card, meter_lay = _make_card("内受容・状態メーター (Interoception & Dynamics)")
        meter_grid = QGridLayout()
        meter_grid.setHorizontalSpacing(10)
        meter_grid.setVerticalSpacing(6)
        self.bars: dict[str, QProgressBar] = {}
        self.bar_labels: dict[str, QLabel] = {}
        meter_specs = (
            ("arousal", "覚醒 (Arousal)", "#4cc9f0"),
            ("curiosity", "好奇心 (Curiosity)", "#72efdd"),
            ("fatigue", "疲労 (Fatigue)", "#f77f00"),
            ("stability", "安定 (Stability)", "#80ed99"),
            ("valence", "快-不快 (Valence)", "#c77dff"),
            ("viability", "生存性 (Viability)", "#38d9a9"),
            ("flow", "没頭 (Flow)", "#38b000"),
            ("struggle", "苦戦 (Struggle)", "#ef476f"),
        )
        for idx, (key, title, color) in enumerate(meter_specs):
            r_idx, c_idx = idx // 2, idx % 2
            cell = QVBoxLayout()
            cell.setSpacing(2)
            lbl = QLabel(title)
            lbl.setStyleSheet("font-size: 10px; color: #cfe2fa;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setFormat("%p%")
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {color}; }}")
            cell.addWidget(lbl)
            cell.addWidget(bar)
            meter_grid.addLayout(cell, r_idx, c_idx)
            self.bars[key] = bar
            self.bar_labels[key] = lbl
        meter_lay.addLayout(meter_grid)
        self.lbl_intero = _mono("内受容根拠 (Interoception Evidence): -")
        meter_lay.addWidget(self.lbl_intero)
        root.addWidget(meter_card)

        # v4.0 Brain Core Metrics card (2-column grid with short Japanese hints)
        core_card, core_lay = _make_card("v4.0 脳コア指標 (Brain Core Metrics)")
        core_grid = QGridLayout()
        core_grid.setHorizontalSpacing(8)
        core_grid.setVerticalSpacing(6)
        self.core_metric_values: dict[str, QLabel] = {}
        for idx, (key, title, hint) in enumerate(self.CORE_METRICS_SPEC):
            tile = QFrame()
            tile.setObjectName("metricTile")
            tlay = QVBoxLayout(tile)
            tlay.setContentsMargins(7, 5, 7, 5)
            tlay.setSpacing(1)
            top_row = QHBoxLayout()
            lbl_t = QLabel(title)
            lbl_t.setStyleSheet("color: #b7d9fa; font-size: 9.5px; font-weight: bold;")
            lbl_v = QLabel("-")
            lbl_v.setStyleSheet("color: #7ef2c8; font-family: Consolas, 'Yu Gothic UI'; font-size: 10px; font-weight: bold;")
            lbl_v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            top_row.addWidget(lbl_t, 1)
            top_row.addWidget(lbl_v)
            tlay.addLayout(top_row)
            lbl_h = QLabel(hint)
            lbl_h.setProperty("class", "subhint")
            tlay.addWidget(lbl_h)
            core_grid.addWidget(tile, idx // 2, idx % 2)
            self.core_metric_values[key] = lbl_v
        core_lay.addLayout(core_grid)
        self.lbl_hjepa = _mono("H-JEPA 状態: -")
        core_lay.addWidget(self.lbl_hjepa)
        root.addWidget(core_card)

        # 1. L1 JEPA x CfC & Spatial Salience
        wm_card, wm_lay = _make_card("1. 世界モデル予測誤差 (L1 JEPA×CfC) & 画面注目")
        self.lbl_wm = _mono("-")
        wm_lay.addWidget(self.lbl_wm)
        self.lbl_concept = _mono("画面概念 (Concept): -")
        wm_lay.addWidget(self.lbl_concept)
        wm_lay.addWidget(_section("予測誤差の驚き推移 (Surprise z-score)"))
        self.sparkline = SparklineWidget()
        wm_lay.addWidget(self.sparkline)
        wm_lay.addWidget(_section("画面 4×3 注目ヒートマップ (Spatial Salience & Target)"))
        self.lbl_gaze_target = _mono("視線ターゲット (Gaze Target): -")
        wm_lay.addWidget(self.lbl_gaze_target)
        self.heatmap = PatchHeatmapWidget(cols=grid_cols, rows=grid_rows)
        wm_lay.addWidget(self.heatmap)
        root.addWidget(wm_card)

        # 2. Dream rollouts
        dream_card, dream_lay = _make_card("2. 未来予測・夢ロールアウト (Dream Rollouts)")
        self.lbl_dream = _mono("-")
        dream_lay.addWidget(self.lbl_dream)
        root.addWidget(dream_card)

        # 3. Social POMDP EFE
        efe_card, efe_lay = _make_card(
            "3. 行動価値 (Social POMDP EFE) — シアン=知りたい (認識 Epistemic) / 橙=役立ちたい (実用 Pragmatic) / 灰=遠慮 (習慣 Habit)"
        )
        self.lbl_pomdp = _mono("-")
        efe_lay.addWidget(self.lbl_pomdp)
        self.efe_bars = EFEBarWidget()
        efe_lay.addWidget(self.efe_bars)
        root.addWidget(efe_card)

        # 4. GWT / Neuromodulation / AST
        gwt_card, gwt_lay = _make_card("4. 意識作業台 (GWT) / 神経修飾 (Neuromod) / 注意理由 (AST)")
        self.lbl_gwt = _mono("-")
        gwt_lay.addWidget(self.lbl_gwt)
        root.addWidget(gwt_card)

        # 5. Torchhd Associative Memory
        mem_card, mem_lay = _make_card("5. 連想記憶 (Torchhd Associative Memory)")
        self.lbl_memory = _mono("-")
        mem_lay.addWidget(self.lbl_memory)
        root.addWidget(mem_card)

        root.addStretch(1)

    def update_telemetry(self, t: Any) -> None:
        mood_txt = MOOD_LABELS.get(str(getattr(t, "mood_label", "")), str(getattr(t, "mood_label", "-")))
        act_txt = ACT_LABELS.get(str(getattr(t, "action", "")), str(getattr(t, "action", "-")))
        self.lbl_context.setText(
            f"気分 (Mood): {mood_txt} | 行動 (Act): {act_txt} | "
            f"アプリ (App): {t.app_name} ({str(t.window_title)[:36]}) | 放置 (Idle): {t.idle_seconds:.0f}s"
        )

        # Active Influences board
        self.influences_card.update_telemetry(t)

        # Interoception & Dynamics meters
        for key in ("arousal", "curiosity", "fatigue", "stability"):
            val = max(0.0, min(1.0, float(getattr(t, key, 0.0) or 0.0)))
            self.bars[key].setValue(int(round(val * 100)))
        val_v = float(getattr(t, "valence", 0.0) or 0.0)
        self.bars["valence"].setValue(int(round(max(0.0, min(1.0, (val_v + 1.0) * 0.5)) * 100)))
        viab_v = float(getattr(t, "viability", 1.0) if getattr(t, "viability", None) is not None else 1.0)
        self.bars["viability"].setValue(int(round(max(0.0, min(1.0, viab_v)) * 100)))
        flow_v = float(getattr(t, "flow_score", 0.0) or 0.0)
        struggle_v = float(getattr(t, "struggle_score", 0.0) or 0.0)
        self.bars["flow"].setValue(int(round(max(0.0, min(1.0, flow_v)) * 100)))
        self.bars["struggle"].setValue(int(round(max(0.0, min(1.0, struggle_v)) * 100)))

        ev = t.intero_evidence or {}
        self.lbl_intero.setText(
            f"事前重み (prior_weight)={t.prior_weight:.2f} | 快-不快 (valence)={val_v:+.2f} | "
            "根拠 (evidence): " + (" ".join(f"{k[:4]}={v:.2f}" for k, v in ev.items()) or "-")
        )

        # v4.0 Brain Core Metrics
        g_ev = float(getattr(t, "g_event", 0.0) or 0.0)
        rho_sync = float(getattr(t, "rho_sync", 0.0) or 0.0)
        halted = bool(getattr(t, "halted_by_sync", False))
        c_int_eff = float(getattr(t, "effective_interrupt_cost", getattr(t, "interrupt_cost", 0.0)) or 0.0)
        slow_rank = float(getattr(t, "slow_eff_rank", 0.0) or 0.0)
        bpc_ood = float(getattr(t, "bpc_ood_energy", 0.0) or 0.0)
        bpc_imp = bool(getattr(t, "bpc_imputed", False))
        phi_p = float(getattr(t, "gwt_phi_proxy", 0.0) or 0.0)
        elig_dw = float(getattr(t, "elig_dw_max", 0.0) or 0.0)
        c_edges = int(getattr(t, "causal_edge_count", 0) or 0)
        self_comp = float(getattr(t, "self_competence", 0.5) if getattr(t, "self_competence", None) is not None else 0.5)

        self.core_metric_values["g_event"].setText(f"{g_ev:.2f}")
        self.core_metric_values["rho_sync"].setText(f"{rho_sync:.2f}" + (" [停止]" if halted else ""))
        self.core_metric_values["c_int_eff"].setText(f"{c_int_eff:.2f}")
        self.core_metric_values["slow_rank"].setText(f"{slow_rank:.1f}")
        self.core_metric_values["bpc_ood"].setText(f"{bpc_ood:.3f}")
        self.core_metric_values["imputation"].setText("作動 (ON)" if bpc_imp else "待機 (OFF)")
        self.core_metric_values["phi_proxy"].setText(f"{phi_p:.3f}")
        self.core_metric_values["elig_dw"].setText(f"{elig_dw:.4f}")
        self.core_metric_values["causal_edges"].setText(f"{c_edges} 本")
        self.core_metric_values["self_comp"].setText(f"{self_comp:.2f}")

        self.lbl_hjepa.setText(
            f"H-JEPA 詳細: slow_min_std={float(getattr(t, 'slow_min_std', 0.0) or 0.0):.3f} | "
            f"ロールバック (rb)={int(getattr(t, 'slow_rollback_count', 0) or 0)} | "
            f"熟考深度 (think_depth)={int(getattr(t, 'think_depth', 1) or 1)} "
            f"({float(getattr(t, 'think_ms', 0.0) or 0.0):.1f} ms)"
        )

        # L1 WM + Concept + Spatial Salience
        self.lbl_wm.setText(
            f"視覚誤差 (vis)={t.vis_pred_err:.4f} 外受容 (ext)={t.extero_err:.4f} 驚き (z)={t.vfe_zscore:+.2f} | "
            f"内受容 (intero)={t.intero_pred_err:.4f} | 探索 (ep)={t.epistemic_global:.2e}\n"
            f"オンライン損失={t.online_loss:.4f} | std(b)={t.min_std_b:.3f} | "
            f"バッファ={t.ring_buffer_size} | 昼寝回数={t.nap_count}"
        )
        known = f"既知『{t.concept_label}』 類似度={t.concept_sim:.2f}" if t.concept_label else "未学習の画面 (Unknown)"
        self.lbl_concept.setText(
            f"画面概念 (Concept): {known} | 未知度 {t.unknown_score:.2f} (raw {t.uncertainty_raw:.2f})"
            + (" | ★この画面について質問中" if t.ask_concept else "")
            + (f" | ★教わった『{t.concept_learned}』" if t.concept_learned else "")
            + "\n"
            + f"結果モデル信頼度 平均 {sum(t.outcome_conf.values()) / max(1, len(t.outcome_conf)):.2f}"
            + f" | 世界モデル信頼度 {t.wm_confidence:.2f}"
            + " | 予測価値 " + " ".join(f"{ACT_SHORT[a][:4]}={t.outcome_value.get(a, 0.0):+.2f}" for a in SOCIAL_ACTIONS)
        )
        self.sparkline.push(t.vfe_zscore)

        gaze_label = str(getattr(t, "gaze_target_label", "") or "").strip()
        fovea_ver = bool(getattr(t, "fovea_verified", False))
        kl_gain = float(getattr(t, "fovea_kl_gain", 0.0) or 0.0)
        self.lbl_gaze_target.setText(
            f"注目ターゲット (Target): 区画#{t.target_patch} "
            f"({gaze_label if gaze_label else '意味ラベル未付与'}) | "
            f"中心窩確認: {'済 (Verified)' if fovea_ver else '未確認 (Peripheral)'} | KL利得={kl_gain:.3f}"
        )
        pe_max = max(t.patch_epistemic) if t.patch_epistemic else 1.0
        er_max = max(t.patch_errors) if t.patch_errors else 1.0
        comb = [e / max(er_max, 1e-9) * 0.35 + u / max(pe_max, 1e-9) * 0.65
                for e, u in zip(t.patch_errors, t.patch_epistemic)]
        self.heatmap.update_grid(comb, t.target_patch)

        # Dream table (Japanese + English headers)
        lines = [
            f"思考ホライズン H={t.dream_horizon} | 行動 (Act)          潜在探索(LatEp) 内受容(Homeo) 視覚変化(ΔVis) 予測疲労(Fatigue')"
        ]
        for a in SOCIAL_ACTIONS:
            d = t.dream_table.get(a, {})
            mark = "▶" if a == t.action else " "
            lbl_a = ACT_LABELS.get(a, ACT_SHORT[a])
            lines.append(
                f"{mark} {lbl_a:<16s}  {t.latent_epistemic.get(a, 0.0):7.2f}       "
                f"{t.homeo_value.get(a, 0.0):+7.4f}      {d.get('vis_change', 0.0):6.4f}       {d.get('fatigue_pred', 0.0):6.3f}"
            )
        self.lbl_dream.setText("\n".join(lines))

        # Social POMDP EFE
        obs_lbl = OBS_LABELS.get(str(t.pomdp_obs), str(t.pomdp_obs))
        belief = " / ".join(f"{STATE_LABELS.get(k, k).split(' ')[0]}={v:.2f}" for k, v in t.pomdp_belief.items())
        self.lbl_pomdp.setText(
            f"観測 (Obs): {obs_lbl} | 推定状態 (Belief): {belief}\n"
            f"選択行動 (Act): {act_txt} (#{t.target_patch}) | 作業中判定 (busy)={t.user_busy} | "
            f"習慣コスト: 発話={t.speech_cost:.2f} / 割込={t.interrupt_cost:.2f} (実効 {c_int_eff:.2f})"
            + (f" | 反応={t.speech_feedback}" if t.speech_feedback else "")
        )
        self.efe_bars.update_efe(t.epistemic_map, t.pragmatic_map, t.q_pi, t.action, t.habit_prior)

        # GWT / Neuromod / AST
        gwt_state = "点火 (IGNITED)" if t.gwt_ignited else "待機 (quiet)"
        self.lbl_gwt.setText(
            f"意識作業台 (GWT): {gwt_state} [{', '.join(t.gwt_tags) or '-'}]\n"
            f"神経修飾: 驚き (NE)={t.ne:.2f} | 注意精度 (ACh)={t.ach:.2f} | "
            f"報酬誤差 (DA)={t.da:+.2f} | 可塑性倍率 (M)={t.plasticity_gain:.2f}\n"
            f"注意理由 (AST): {t.reason}"
        )

        # Memory
        recall = t.recall_summary[:48] if t.recall_summary else "なし"
        self.lbl_memory.setText(
            f"エピソード数={t.memory_count} | 新規性 (novelty)={t.novelty:.2f} | "
            f"最大類似度 (sim)={t.top_similarity:.2f}\n想起内容 (Recall): {recall}"
        )


class GrowthTab(QWidget):
    def __init__(self, metrics: GrowthMetrics | None) -> None:
        super().__init__()
        self.metrics = metrics
        self.scroll_area, root = _wrap_scroll(self)

        sum_card, sum_lay = _make_card("成長サマリー (Growth Summary)")
        self.lbl_summary = _mono("-")
        sum_lay.addWidget(self.lbl_summary)
        root.addWidget(sum_card)

        p3_card, p3_lay = _make_card("v4.0 Phase 3 コア指標スナップショット (Viability / bPC OOD / φs~ / Self-Competence)")
        self.lbl_phase3 = _mono(
            "生存性 (Viability): - | 異常度 (bPC OOD): - | 統合度 (φs~): - | 自己信頼度 (Self-Competence): -"
        )
        p3_lay.addWidget(self.lbl_phase3)
        root.addWidget(p3_card)

        c1_card, c1_lay = _make_card("アプリ別 予測誤差の推移 (Per-App Prediction Error: 1 - cos)")
        self.chart_err = LineChartWidget(135)
        c1_lay.addWidget(self.chart_err)
        root.addWidget(c1_card)

        c2_card, c2_lay = _make_card("自発発話の受容率 (Speech Acceptance Rate)")
        self.chart_accept = LineChartWidget(100, "{:.2f}")
        c2_lay.addWidget(self.chart_accept)
        root.addWidget(c2_card)

        c3_card, c3_lay = _make_card("昼寝回数・累積 (Cumulative Naps) & 習慣コスト (Habit Costs)")
        self.chart_nap = LineChartWidget(95, "{:.0f}")
        c3_lay.addWidget(self.chart_nap)
        self.chart_cost = LineChartWidget(95, "{:.2f}")
        c3_lay.addWidget(self.chart_cost)
        root.addWidget(c3_card)

        btn = QPushButton("再読み込み (Refresh)")
        btn.clicked.connect(self.refresh)
        root.addWidget(btn)
        root.addStretch(1)
        self.last_summary: dict[str, Any] = {}

    def update_phase3(self, t: Any) -> None:
        viab = float(getattr(t, "viability", 1.0) if getattr(t, "viability", None) is not None else 1.0)
        ood = float(getattr(t, "bpc_ood_energy", 0.0) or 0.0)
        phi_p = float(getattr(t, "gwt_phi_proxy", 0.0) or 0.0)
        comp = float(getattr(t, "self_competence", 0.5) if getattr(t, "self_competence", None) is not None else 0.5)
        edges = int(getattr(t, "causal_edge_count", 0) or 0)
        self.lbl_phase3.setText(
            f"生存性 (Viability): {viab:.2f} | 異常度 (bPC OOD): {ood:.3f}\n"
            f"統合度 (φs~): {phi_p:.3f} | 自己信頼度 (Self-Competence): {comp:.2f} | 因果エッジ: {edges} 本"
        )

    def refresh(self) -> None:
        if self.metrics is None:
            return
        s = GrowthMetrics.summarize(self.metrics.all_rows())
        self.last_summary = s
        series = [(app, SERIES_COLORS[i % 4], pts) for i, (app, pts) in enumerate(s["apps"].items())]
        self.chart_err.set_series(series)
        self.chart_accept.set_series([("受容率 (Accept)", SERIES_COLORS[2], s["acceptance"])], y_range=(0.0, 1.0))
        self.chart_nap.set_series([("昼寝回数 (Naps)", SERIES_COLORS[1], [(t, float(n)) for t, n in s["naps"]])], step=True)
        self.chart_cost.set_series([
            ("発話コスト (speech_cost)", SERIES_COLORS[0], [(t, a) for t, a, _ in s["costs"]]),
            ("割込コスト (interrupt_cost)", SERIES_COLORS[3], [(t, b) for t, _, b in s["costs"]]),
        ])
        oc = s["outcomes"]
        rate = "-" if s["acceptance_rate"] is None else f"{s['acceptance_rate']:.0%}"
        drop = [d for _, d in s["nap_loss_drop"]]
        drop_txt = f"{sum(drop) / len(drop):+.1%}" if drop else "-"
        eff = s.get("nap_effect") or []
        eff_txt = (f"前{sum(b for _, b, _ in eff) / len(eff):.4f}→後{sum(a for _, _, a in eff) / len(eff):.4f}（{len(eff)}回）"
                   if eff else "-")
        tr = s.get("think_rate")
        think_txt = ("-" if tr is None else
                     f"{tr:.1%} の tick で熟考 {s.get('think_depth')}、熟考で判断が変わった {s.get('think_changed', 0)} 回")
        self.lbl_summary.setText(
            f"記録行数 (rows)={s['rows']} | 発話 受容{oc['accepted']} 無視{oc['ignored']} 拒否{oc['dismissed']} (受容率 {rate}) | "
            f"昼寝 {s['nap_total']}回 {s['nap_modes']} 平均loss低下 {drop_txt}\n"
            f"昼寝の効果（前後15分の実測予測誤差）: {eff_txt} | 思考の深さ: {think_txt}\n"
            "SSD保護: 約1分ごとに集計し 15行/15分ごとに追記（dry-run は書き込みなし）"
        )


class ValuesTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.scroll_area, root = _wrap_scroll(self)

        obs_labels_ja = [OBS_LABELS.get(o, o) for o in SOCIAL_OBS]
        state_labels_ja = [STATE_LABELS.get(s, s) for s in SOCIAL_STATES]

        a_card, a_lay = _make_card("尤度行列 A = P(観測 | ユーザー状態)（Likelihood A・下段は初期値からの変化）")
        self.matrix = MatrixWidget(obs_labels_ja, state_labels_ja)
        a_lay.addWidget(self.matrix)
        root.addWidget(a_card)

        c_card, c_lay = _make_card("選好ベクトル C（Preferences C・棒=現在値 / 白線=初期値）")
        self.prefs = PreferenceBarWidget(obs_labels_ja)
        c_lay.addWidget(self.prefs)
        root.addWidget(c_card)

        h_card, h_lay = _make_card("学習された習慣コスト (Learned Habit Prior ln E)")
        self.lbl_habits = _mono("-")
        h_lay.addWidget(self.lbl_habits)
        root.addWidget(h_card)

        root.addStretch(1)

    def update_values(self, snap: dict[str, Any]) -> None:
        self.matrix.set_matrix(snap["A"], snap["A_init"])
        self.prefs.set_values(snap["C"], snap["C_init"])
        fc = snap.get("feedback_counts", {})
        self.lbl_habits.setText(
            f"発話コスト (speech_cost)={snap['speech_cost']:.3f}（発話そのもののコスト）\n"
            f"割込コスト (interrupt_cost)={snap['interrupt_cost']:.3f}（作業中に割り込むコスト）\n"
            f"自発発話への反応: 受容 {fc.get('accepted', 0)} / 無視 {fc.get('ignored', 0)} / 拒否 {fc.get('dismissed', 0)}"
        )


class MemoryExplorerTab(QWidget):
    COLS = ["uid", "日時", "アプリ", "気分", "要約", "顕著度", "保護", "類似度"]

    def __init__(self, engine: Any | None) -> None:
        super().__init__()
        self.engine = engine
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Causal Edges & Self-Competence summary card
        cs_card, cs_lay = _make_card("因果記憶グラフ (Causal Edges) & 自己能力台帳 (Self-Competence)")
        self.lbl_causal_self = _mono(
            "因果エッジ数 (Causal Edges): 0 本 | 自己信頼度 (Self-Competence): 0.50"
        )
        cs_lay.addWidget(self.lbl_causal_self)
        root.addWidget(cs_card)

        row = QHBoxLayout()
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("キーワード または 思い出したい内容（例：Unity のエラー）")
        self.search_box.returnPressed.connect(self.search)
        self.mode = QComboBox()
        self.mode.addItems(["キーワード (Keyword)", "類似度 (ruri→HDC)"])
        btn_search = QPushButton("検索 (Search)")
        btn_search.clicked.connect(self.search)
        btn_all = QPushButton("全件 (All)")
        btn_all.clicked.connect(self.refresh)
        row.addWidget(self.search_box, 3)
        row.addWidget(self.mode, 2)
        row.addWidget(btn_search)
        row.addWidget(btn_all)
        root.addLayout(row)

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, 1)

        row2 = QHBoxLayout()
        self.btn_protect = QPushButton("保護 / 解除 (Protect)")
        self.btn_protect.clicked.connect(self.toggle_protect)
        self.btn_delete = QPushButton("削除… (Delete)")
        self.btn_delete.setObjectName("danger")
        self.btn_delete.clicked.connect(lambda: self.delete_selected(confirm=True))
        row2.addWidget(self.btn_protect)
        row2.addWidget(self.btn_delete)
        root.addLayout(row2)
        self.lbl_status = QLabel("保護した記憶は睡眠統合で合併・忘却されず、削除もできません。変更は次の自動保存/おやすみで保存されます。")
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)

        root.addWidget(_section("教わった画面の概念 (Taught Concepts: ユーザーの説明 ↔ SigLIP2 画面キー)"))
        self.concept_table = QTableWidget(0, 5)
        self.concept_table.setHorizontalHeaderLabels(["uid", "名前", "アプリ", "再認回数", "教わった回数"])
        self.concept_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.concept_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.concept_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.concept_table.verticalHeader().setVisible(False)
        self.concept_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.concept_table.setMaximumHeight(140)
        root.addWidget(self.concept_table)
        self.btn_forget_concept = QPushButton("選んだ概念を忘れる… (Forget)")
        self.btn_forget_concept.setObjectName("danger")
        self.btn_forget_concept.clicked.connect(lambda: self.delete_concept(confirm=True))
        root.addWidget(self.btn_forget_concept)

    def update_causal_summary(self, t: Any | None = None) -> None:
        edge_count = 0
        self_comp = 0.5
        if t is not None:
            edge_count = int(getattr(t, "causal_edge_count", 0) or 0)
            sc = getattr(t, "self_competence", None)
            if sc is not None:
                self_comp = float(sc)
        cg = getattr(self.engine, "causal_graph", None) if self.engine is not None else None
        extra = ""
        if cg is not None:
            edges_obj = getattr(cg, "edges", None)
            if isinstance(edges_obj, (dict, list, tuple, set)) and edge_count == 0:
                edge_count = len(edges_obj)
            comp_fn = getattr(cg, "overall_competence", None)
            if callable(comp_fn) and t is None:
                try:
                    self_comp = float(comp_fn())
                except Exception:
                    pass
            summary_fn = getattr(cg, "summary_text", None)
            if callable(summary_fn):
                try:
                    s_txt = str(summary_fn() or "").strip()
                    if s_txt:
                        extra = f"\n{s_txt[:140]}"
                except Exception:
                    pass
        self.lbl_causal_self.setText(
            f"因果エッジ数 (Causal Edges): {edge_count} 本 | "
            f"自己信頼度 (Self-Competence): {self_comp:.2f}（高いほど自己の行動結果を安定予測）"
            + extra
        )

    @property
    def concepts(self) -> Any | None:
        return getattr(self.engine, "concepts", None)

    def refresh_concepts(self) -> None:
        if self.concepts is None:
            return
        rows = self.concepts.list_concepts()
        self.concept_table.setRowCount(len(rows))
        for i, c in enumerate(rows):
            for j, v in enumerate([str(c.get("uid")), str(c.get("label")), str(c.get("app_name", ""))[:18],
                                   str(c.get("hits", 0)), str(c.get("taught", 1))]):
                self.concept_table.setItem(i, j, QTableWidgetItem(v))

    def delete_concept(self, confirm: bool = True) -> bool:
        row = self.concept_table.currentRow()
        if self.concepts is None or row < 0:
            return False
        uid = int(self.concept_table.item(row, 0).text())
        label = self.concept_table.item(row, 1).text()
        if confirm:
            ans = QMessageBox.question(self, "概念を忘れる", f"『{label}』を忘れますか？（次の保存で確定）")
            if ans != QMessageBox.StandardButton.Yes:
                return False
        ok = self.concepts.delete(uid)
        self.refresh_concepts()
        return ok

    @property
    def memory(self) -> Any | None:
        return getattr(self.engine, "memory", None)

    def _fill(self, rows: list[tuple[dict[str, Any], float | None]]) -> None:
        self.table.setRowCount(len(rows))
        for i, (m, sim) in enumerate(rows):
            mood_raw = str(m.get("mood_label", ""))
            vals = [
                str(m.get("uid", "")),
                time.strftime("%m/%d %H:%M", time.localtime(float(m.get("timestamp", 0.0)))),
                str(m.get("app_name", ""))[:18],
                MOOD_LABELS.get(mood_raw, mood_raw),
                str(m.get("summary", "")),
                f"{float(m.get('salience', 1.0)):.1f}",
                "🔒" if m.get("protected") else "",
                "" if sim is None else f"{sim:+.3f}",
            ]
            for j, v in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(v))

    def refresh(self) -> None:
        self.update_causal_summary()
        if self.memory is None:
            return
        eps = list(reversed(self.memory.list_episodes()))[:500]
        self._fill([(m, None) for m in eps])
        self.lbl_status.setText(f"{len(self.memory.episodes_meta)} 件（新しい順、最大500件表示）")

    def search(self) -> None:
        if self.memory is None:
            return
        q = self.search_box.text().strip()
        if not q:
            self.refresh()
            return
        if self.mode.currentIndex() == 0:
            res = [(m, None) for m in reversed(self.memory.search_keyword(q, limit=300))]
        else:
            z = self.engine.text_encoder.encode(q, is_query=True)
            res = [(m, s) for m, s in self.memory.search_by_text(z, top_k=30)]
        self._fill(res)
        self.lbl_status.setText(f"「{q}」: {len(res)} 件")

    def selected_uid(self) -> int | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return int(item.text()) if item and item.text().isdigit() else None

    def toggle_protect(self) -> None:
        uid = self.selected_uid()
        if uid is None or self.memory is None:
            return
        idx = self.memory._index_of(uid)
        cur = bool(self.memory.episodes_meta[idx].get("protected")) if idx is not None else False
        self.memory.set_protected(uid, not cur)
        self.lbl_status.setText(f"記憶 #{uid} を{'保護解除' if cur else '保護'}しました")
        self.search() if self.search_box.text().strip() else self.refresh()

    def delete_selected(self, confirm: bool = True) -> bool:
        uid = self.selected_uid()
        if uid is None or self.memory is None:
            return False
        idx = self.memory._index_of(uid)
        if idx is not None and self.memory.episodes_meta[idx].get("protected"):
            self.lbl_status.setText(f"記憶 #{uid} は保護中のため削除できません（先に保護解除）")
            return False
        if confirm:
            summary = str(self.memory.episodes_meta[idx].get("summary", ""))[:40] if idx is not None else ""
            ans = QMessageBox.question(self, "記憶の削除", f"記憶 #{uid}「{summary}」を削除します。元に戻せません。よろしいですか？")
            if ans != QMessageBox.StandardButton.Yes:
                return False
        ok = self.memory.delete_episode(uid)
        self.lbl_status.setText(f"記憶 #{uid} を削除しました" if ok else f"記憶 #{uid} を削除できませんでした")
        self.search() if self.search_box.text().strip() else self.refresh()
        return ok


# ---------------------------------------------------------------------------------------- window
class TelemetryHUD(QWidget):
    def __init__(
        self,
        on_chat: Callable[[], None],
        on_scan: Callable[[], None],
        on_speak: Callable[[], None],
        on_nap: Callable[[], None],
        on_sleep_exit: Callable[[], None],
        grid_cols: int = 4,
        grid_rows: int = 3,
        engine: Any | None = None,
    ) -> None:
        super().__init__(None)
        self.engine = engine
        self.setWindowTitle("Mini-Fluctlight v4.1 HUD")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.resize(560, 860)
        self.setStyleSheet(HUD_STYLE)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)
        self.lbl_header = QLabel("Mini-Fluctlight v4.1 HUD // 初期化中 (Initializing)...")
        self.lbl_header.setStyleSheet("font-size: 12.5px; font-weight: bold; color: #b7e9ff;")
        root.addWidget(self.lbl_header)

        self.tabs = QTabWidget()
        self.live = LiveTab(grid_cols, grid_rows)
        self.growth = GrowthTab(getattr(engine, "metrics", None))
        self.values = ValuesTab()
        self.explorer = MemoryExplorerTab(engine)
        self.tabs.addTab(self.live, "ライブ (Live)")
        self.tabs.addTab(self.growth, "成長 (Growth)")
        self.tabs.addTab(self.values, "価値観 (Values: A・C)")
        self.tabs.addTab(self.explorer, "記憶 (Memory)")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self.tabs, 1)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(sep)
        self.lbl_sys = _mono("VRAM: - | 言語野 (Voice): -")
        root.addWidget(self.lbl_sys)
        btn_row = QHBoxLayout()
        for title, fn in (
            ("チャット (Chat)", on_chat),
            ("視線スキャン (Scan)", on_scan),
            ("話しかける (Speak)", on_speak),
            ("昼寝固定化 (Nap)", on_nap),
        ):
            b = QPushButton(title)
            b.clicked.connect(fn)
            btn_row.addWidget(b)
        root.addLayout(btn_row)
        btn_exit = QPushButton("おやすみ（状態セーブして完全終了・VRAM解放）")
        btn_exit.setObjectName("danger")
        btn_exit.clicked.connect(on_sleep_exit)
        root.addWidget(btn_exit)

        self._growth_timer = QTimer(self)
        self._growth_timer.setInterval(60_000)
        self._growth_timer.timeout.connect(self._refresh_growth_if_visible)
        self._growth_timer.start()
        self.diag_text = ""

    def _on_tab_changed(self, idx: int) -> None:
        w = self.tabs.widget(idx)
        if w is self.growth:
            self.growth.refresh()
        elif w is self.values and self.engine is not None:
            self.values.update_values(self.engine.pomdp.values_snapshot())
        elif w is self.explorer:
            self.explorer.refresh()
            self.explorer.refresh_concepts()

    def _refresh_growth_if_visible(self) -> None:
        if self.isVisible() and self.tabs.currentWidget() is self.growth:
            self.growth.refresh()

    def update_telemetry(self, t: Any, voice_status: str) -> None:
        mood_txt = MOOD_LABELS.get(str(getattr(t, "mood_label", "")), str(getattr(t, "mood_label", "-")))
        act_txt = ACT_LABELS.get(str(getattr(t, "action", "")), str(getattr(t, "action", "-")))
        self.lbl_header.setText(f"Mini-Fluctlight v4.1 HUD // {mood_txt} // {act_txt}")
        self.growth.update_phase3(t)
        self.explorer.update_causal_summary(t)
        current = self.tabs.currentWidget()
        if current is self.live:
            self.live.update_telemetry(t)
        elif current is self.values and self.engine is not None:
            self.values.update_values(self.engine.pomdp.values_snapshot())
        self.lbl_sys.setText(
            f"VRAM {t.vram_alloc_mb:.0f} MB (peak {t.vram_peak_mb:.0f}) | 処理 {t.latency_ms:.1f} ms | "
            f"{voice_status}"
            + (f"\n{self.diag_text}" if self.diag_text else "")
        )
