"""Transparent always-on-top Fluctlight v4.1 orb overlay (speaking pulse while the bubble shows, nap sleep), chat, tray."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import threading
import time
from typing import Any
from PySide6.QtCore import QPoint, QPointF, QRectF, QTimer, Qt, Signal, QObject
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from fluctlight_desktop.brain.engine import MiniFluctlightEngine, StepTelemetry
from fluctlight_desktop.brain.social_pomdp import SPEECH_ACTS
from fluctlight_desktop.config import FluctlightConfig
from fluctlight_desktop.ui.chat_panel import ChatPanelWidget
from fluctlight_desktop.ui.gaze_overlay import GazeReticleOverlay
from fluctlight_desktop.ui.telemetry_hud import TelemetryHUD
from fluctlight_desktop.voice.diagnostics import DiagItem, chat_summary
from fluctlight_desktop.voice.guard import SpeechGuard
from fluctlight_desktop.voice.local_vlm import LocalVLMAdapter, apply_guard


class _VoiceSignals(QObject):
    finished = Signal(object, bool)      # (SpeechResult, intent, telemetry), is_chat_reply
    intent_ready = Signal(str, object)   # user text, VLM intent JSON (or None)


class SpeechBubbleWidget(QWidget):
    """Translucent floating speech bubble anchored next to the Fluctlight orb."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._text = ""
        self._note = ""
        self._opacity = 0.0
        self._fade_mode = "idle"
        self._hold_ticks = 0

        self._anim = QTimer(self)
        self._anim.setInterval(33)
        self._anim.timeout.connect(self._tick)

    def show_message(self, text: str, note: str | None = None, duration_sec: float = 9.0) -> None:
        self._text = text.strip()
        self._note = (note or "").strip()
        self._hold_ticks = max(30, int(duration_sec / 0.033))
        self._fade_mode = "in"
        self._opacity = max(self._opacity, 0.1)
        self._resize_to_text()
        self.show()
        self.raise_()
        self._anim.start()
        self.update()

    def _resize_to_text(self) -> None:
        w = 300
        lines = max(2, math.ceil(len(self._text) / 18) + (1 if self._note else 0))
        h = min(220, 38 + lines * 20 + (22 if self._note else 0))
        self.resize(w, h)

    def anchor_to_orb(self, orb_pos: QPoint, orb_size: int) -> None:
        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry() if screen else None
        bx = orb_pos.x() - self.width() - 12
        if geo and bx < geo.left() + 10:
            bx = orb_pos.x() + orb_size + 12
        by = orb_pos.y() + (orb_size // 2) - (self.height() // 2)
        if geo:
            by = max(geo.top() + 8, min(geo.bottom() - self.height() - 8, by))
        self.move(bx, by)

    def _tick(self) -> None:
        if self._fade_mode == "in":
            self._opacity = min(1.0, self._opacity + 0.14)
            if self._opacity >= 1.0:
                self._fade_mode = "hold"
        elif self._fade_mode == "hold":
            self._hold_ticks -= 1
            if self._hold_ticks <= 0:
                self._fade_mode = "out"
        elif self._fade_mode == "out":
            self._opacity = max(0.0, self._opacity - 0.04)
            if self._opacity <= 0.0:
                self._fade_mode = "idle"
                self._anim.stop()
                self.hide()
                return
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._opacity <= 0.01 or not self._text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setOpacity(self._opacity)

        rect = QRectF(4, 4, self.width() - 8, self.height() - 8)
        path = QPainterPath()
        path.addRoundedRect(rect, 12, 12)
        p.fillPath(path, QColor(13, 20, 34, 232))
        p.setPen(QPen(QColor(90, 224, 255, 205), 1.5))
        p.drawPath(path)

        p.setPen(QColor(238, 246, 255))
        p.setFont(QFont("Yu Gothic UI", 10))
        text_rect = QRectF(14, 12, self.width() - 28, self.height() - (38 if self._note else 22))
        p.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            self._text,
        )
        if self._note:
            p.setPen(QColor(132, 224, 255, 210))
            p.setFont(QFont("Yu Gothic UI", 8))
            p.drawText(
                QRectF(14, self.height() - 28, self.width() - 28, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"💭 {self._note}",
            )


class FluctlightOrbWidget(QWidget):
    """Draggable procedural Light-Cube crystal core responding to homeostatic state & gaze."""

    double_clicked = Signal()
    request_menu = Signal(QPoint)
    moved_to = Signal(QPoint)

    def __init__(self, orb_size: int = 92) -> None:
        super().__init__(None)
        self.orb_size = orb_size
        self.setFixedSize(orb_size, orb_size)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._phase = 0.0
        self._gaze_x = 0.0
        self._gaze_y = 0.0
        self._target_gaze_x = 0.0
        self._target_gaze_y = 0.0
        self._arousal = 0.3
        self._curiosity = 0.4
        self._fatigue = 0.1
        self._vfe_pulse = 0.0
        self._paused = False
        self._drag_offset: QPoint | None = None
        # v2.2 creature cues
        self._speak_until = 0.0      # speaking pulse (follows the speech bubble)
        self._speak_env = 0.0        # smoothed mouth/ripple envelope
        self._sleep_until = 0.0      # nap / drowsy animation
        self._sleep_amt = 0.0        # 0 awake .. 1 asleep (smoothed)
        self._valence = 0.0

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_timer.start()

    def apply_telemetry(self, t: StepTelemetry) -> None:
        self._arousal = t.arousal
        self._curiosity = t.curiosity
        self._fatigue = t.fatigue
        self._valence = getattr(t, "valence", 0.0)
        if t.vfe_zscore >= 1.4:
            self._vfe_pulse = min(1.0, 0.5 + 0.25 * t.vfe_zscore)
        if getattr(t, "napped", False):
            self.set_sleeping(8.0)

        col = t.target_patch % max(1, t.grid_cols)
        row = t.target_patch // max(1, t.grid_cols)
        self._target_gaze_x = ((col + 0.5) / max(1, t.grid_cols)) * 2.0 - 1.0
        self._target_gaze_y = ((row + 0.5) / max(1, t.grid_rows)) * 2.0 - 1.0

    def trigger_pulse(self) -> None:
        self._vfe_pulse = 1.0
        self._sleep_until = 0.0  # being addressed wakes it up

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.update()

    def set_speaking(self, speaking: bool, duration_sec: float = 0.0) -> None:
        now = time.monotonic()
        self._speak_until = now + max(0.8, duration_sec) if speaking else min(self._speak_until, now)

    def set_sleeping(self, duration_sec: float) -> None:
        self._sleep_until = time.monotonic() + max(0.0, duration_sec)

    @property
    def is_speaking(self) -> bool:
        return time.monotonic() < self._speak_until

    @property
    def sleep_amount(self) -> float:
        return self._sleep_amt

    def _animate(self) -> None:
        now = time.monotonic()
        asleep = now < self._sleep_until
        self._sleep_amt += ((1.0 if asleep else 0.0) - self._sleep_amt) * 0.06
        speed = (0.03 + 0.06 * self._arousal * (1.0 - 0.5 * self._fatigue)) * (1.0 - 0.75 * self._sleep_amt)
        if self._paused:
            speed *= 0.2
        self._phase = (self._phase + speed) % (2.0 * math.pi * 100.0)
        self._gaze_x += (self._target_gaze_x * (1.0 - self._sleep_amt) - self._gaze_x) * 0.18
        self._gaze_y += (self._target_gaze_y * (1.0 - self._sleep_amt) - self._gaze_y) * 0.18
        self._vfe_pulse = max(0.0, self._vfe_pulse - 0.035)
        # syllable-rate envelope (~4.5 Hz) while speaking
        target_env = (0.55 + 0.45 * math.sin(now * 2.0 * math.pi * 4.5)) if now < self._speak_until else 0.0
        self._speak_env += (target_env - self._speak_env) * 0.45
        self.update()

    def _core_color(self) -> QColor:
        if self._paused:
            return QColor(120, 138, 165)
        if self._sleep_amt > 0.5:
            return QColor(126, 118, 214)
        if self._vfe_pulse > 0.35:
            return QColor(255, 132, 92)
        if self._fatigue > 0.65:
            return QColor(246, 178, 86)
        if self._curiosity > 0.60:
            return QColor(88, 245, 224)
        return QColor(78, 198, 255)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        r_base = min(cx, cy) * 0.62
        breath = (1.0 + (0.06 + 0.05 * self._sleep_amt) * math.sin(self._phase * 1.4)
                  + 0.12 * self._vfe_pulse + 0.07 * self._speak_env)
        r = r_base * breath
        col = self._core_color()

        # speaking: concentric ripples driven by the syllable envelope
        if self._speak_env > 0.03:
            for k in range(2):
                frac = ((self._phase * 2.2 + k * 0.5) % 1.0)
                ring = QColor(col)
                ring.setAlpha(int(170 * self._speak_env * (1.0 - frac)))
                p.setPen(QPen(ring, 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), r * (1.05 + 0.45 * frac), r * (1.05 + 0.45 * frac))

        aura = QRadialGradient(QPointF(cx, cy), r * 1.55)
        c_mid = QColor(col)
        c_mid.setAlpha(int(95 + 75 * self._vfe_pulse))
        c_edge = QColor(col)
        c_edge.setAlpha(0)
        aura.setColorAt(0.0, c_mid)
        aura.setColorAt(1.0, c_edge)
        p.setBrush(aura)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(cx, cy), r * 1.5, r * 1.5)

        if self._vfe_pulse > 0.05:
            ring_r = r * (1.1 + (1.0 - self._vfe_pulse) * 0.55)
            ring_col = QColor(col)
            ring_col.setAlpha(int(210 * self._vfe_pulse))
            p.setPen(QPen(ring_col, 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), ring_r, ring_r)

        p.save()
        p.translate(cx, cy)
        p.rotate(math.degrees(self._phase * 0.35))
        poly_r = r * 0.98
        path = QPainterPath()
        for i in range(6):
            ang = (2.0 * math.pi * i) / 6
            px = math.cos(ang) * poly_r
            py = math.sin(ang) * poly_r
            path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
        path.closeSubpath()

        fill_grad = QLinearGradient(-poly_r, -poly_r, poly_r, poly_r)
        fill_grad.setColorAt(0.0, QColor(24, 38, 68, 220))
        fill_grad.setColorAt(1.0, QColor(14, 22, 42, 235))
        p.fillPath(path, fill_grad)
        p.setPen(QPen(col, 1.8))
        p.drawPath(path)
        p.restore()

        gx = cx + self._gaze_x * (r * 0.28)
        gy = cy + self._gaze_y * (r * 0.22)
        open_amt = 1.0 - 0.9 * self._sleep_amt           # eyelid closes while napping
        pr = r * (0.42 + 0.06 * self._speak_env)
        pupil_grad = QRadialGradient(QPointF(gx, gy), pr)
        pupil_grad.setColorAt(0.0, QColor(255, 255, 255, int(245 * (0.4 + 0.6 * open_amt))))
        pupil_grad.setColorAt(0.45, QColor(col.red(), col.green(), col.blue(), 220))
        pupil_grad.setColorAt(1.0, QColor(col.red(), col.green(), col.blue(), 0))
        p.setBrush(pupil_grad)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(gx, gy), pr, pr * max(0.12, open_amt))

        # napping: drifting "z"
        if self._sleep_amt > 0.2:
            p.setFont(QFont("Segoe UI", 8 + int(3 * self._sleep_amt), QFont.Weight.Bold))
            for k in range(3):
                frac = ((self._phase * 0.25 + k / 3.0) % 1.0)
                zc = QColor(200, 196, 255)
                zc.setAlpha(int(220 * self._sleep_amt * (1.0 - frac)))
                p.setPen(zc)
                p.drawText(QPointF(cx + r * 0.55 + frac * r * 0.35, cy - r * 0.35 - frac * r * 0.6), "z")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif event.button() == Qt.MouseButton.RightButton:
            self.request_menu.emit(event.globalPosition().toPoint())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            self.moved_to.emit(new_pos)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()


def _create_tray_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    grad = QRadialGradient(QPointF(32, 32), 28)
    grad.setColorAt(0.0, QColor(240, 252, 255))
    grad.setColorAt(0.45, QColor(78, 198, 255))
    grad.setColorAt(1.0, QColor(20, 35, 70, 0))
    p.setBrush(grad)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(4, 4, 56, 56)
    p.end()
    return QIcon(pm)


class FluctlightOverlayApp(QObject):
    """Coordinates the v3.5 brain, language cortex (VLM + guard), speech bubble, chat, HUD and clean exit."""

    def __init__(
        self,
        app: QApplication,
        cfg: FluctlightConfig,
        engine: MiniFluctlightEngine,
        voice: LocalVLMAdapter,
        wake_report: dict[str, Any],
        guard: SpeechGuard | None = None,
        diagnostics: list[DiagItem] | None = None,
        instance_lock: Any | None = None,
    ) -> None:
        super().__init__()
        self.app = app
        self.instance_lock = instance_lock
        self.cfg = cfg
        self.engine = engine
        self.voice = voice
        self.wake_report = wake_report
        self.guard = guard
        self.diagnostics = diagnostics or []

        self._paused = False
        self._show_reticle = cfg.ui.show_gaze_reticle
        self._voice_busy = False
        self._last_telemetry: StepTelemetry | None = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._voice_signals = _VoiceSignals()
        self._voice_signals.finished.connect(self._on_voice_finished)
        self._voice_signals.intent_ready.connect(self._process_chat)
        self.guard_stats = {"checked": 0, "rejected": 0}

        self.orb = FluctlightOrbWidget(orb_size=cfg.ui.orb_size)
        self.bubble = SpeechBubbleWidget()
        self.reticle = GazeReticleOverlay()
        self.chat_panel = ChatPanelWidget()
        self.chat_panel.message_submitted.connect(self.on_user_chat)
        self.hud = TelemetryHUD(
            on_chat=self.toggle_chat,
            on_scan=self.force_scan,
            on_speak=self.force_speak,
            on_nap=self.run_nap_consolidation,
            on_sleep_exit=self.sleep_and_exit,
            grid_cols=cfg.sensors.grid_cols,
            grid_rows=cfg.sensors.grid_rows,
            engine=engine,
        )

        screen = app.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            start_pos = QPoint(geo.right() - cfg.ui.orb_size - 28, geo.bottom() - cfg.ui.orb_size - 32)
        else:
            start_pos = QPoint(1200, 700)
        self.orb.move(start_pos)
        self.bubble.anchor_to_orb(start_pos, cfg.ui.orb_size)

        self.orb.double_clicked.connect(self.toggle_hud)
        self.orb.request_menu.connect(self._show_context_menu)
        self.orb.moved_to.connect(lambda pos: self.bubble.anchor_to_orb(pos, self.cfg.ui.orb_size))

        self.tray = QSystemTrayIcon(_create_tray_icon(), self)
        self.tray.setToolTip("Mini-Fluctlight Desktop v4.1")
        self.tray_menu = self._build_menu()
        self.tray.setContextMenu(self.tray_menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

        self.tick_timer = QTimer(self)
        self.tick_timer.setInterval(int(cfg.runtime.tick_interval_sec * 1000))
        self.tick_timer.timeout.connect(self._on_brain_tick)

        # 45-minute autosave interval to protect the SSD (AGENTS.md section 4)
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(int(cfg.runtime.autosave_interval_sec * 1000))
        self.autosave_timer.timeout.connect(lambda: self.engine.save_checkpoint(run_sleep_replay=False))

        # RAM watchdog for the VLM runner: Ollama 0.40 starts llama-server with llama.cpp's 8 GB host prompt
        # cache; measured here it grew to ~6-7 GB over 60 varied requests. Unloading the model frees it.
        self.vlm_ram_timer = QTimer(self)
        self.vlm_ram_timer.setInterval(60_000)
        self.vlm_ram_timer.timeout.connect(self.check_vlm_ram)

    # ------------------------------------------------------------------ menu / windows
    def _build_menu(self) -> QMenu:
        menu = QMenu()
        menu.setStyleSheet(
            "QMenu { background-color: #101726; color: #e6eefc; border: 1px solid #30476e; }"
            "QMenu::item:selected { background-color: #213457; }"
        )
        for title, fn in (
            ("会話パネルを開く / 閉じる (Chat)", self.toggle_chat),
            ("HUD（ライブ・成長・価値観・記憶）を開く / 閉じる (v4.1)", self.toggle_hud),
            ("いま視線スキャン (Scan)", self.force_scan),
            ("いま話しかける (Speak)", self.force_speak),
        ):
            act = QAction(title, menu)
            act.triggered.connect(fn)
            menu.addAction(act)

        self.act_reticle = QAction("視線ハイライト表示 (Gaze: ON)", menu)
        self.act_reticle.setCheckable(True)
        self.act_reticle.setChecked(self._show_reticle)
        self.act_reticle.triggered.connect(self._toggle_reticle)
        menu.addAction(self.act_reticle)


        act_nap = QAction(f"昼寝固定化を実行 (Nap: mode={self.cfg.world_model.nap_mode})", menu)
        act_nap.triggered.connect(self.run_nap_consolidation)
        menu.addAction(act_nap)

        self.act_pause = QAction("一時停止 (Pause)", menu)
        self.act_pause.triggered.connect(self._toggle_pause)
        menu.addAction(self.act_pause)

        menu.addSeparator()
        act_sleep = QAction("おやすみ（状態セーブして完全終了・VRAM解放）", menu)
        act_sleep.triggered.connect(self.sleep_and_exit)
        menu.addAction(act_sleep)
        return menu

    def _status_texts(self) -> tuple[str]:
        return (self.voice.status_text(),)

    def start(self) -> None:
        self.orb.show()
        if self.cfg.ui.start_hud_open:
            self.hud.show()
        self.tick_timer.start()
        self.autosave_timer.start()
        self.vlm_ram_timer.start()
        if self.voice.backend == "ollama":
            # warm the VLM on its own thread (never blocks chat replies); proto speech is used until it is ready
            threading.Thread(target=self.voice.preload, name="vlm-preload", daemon=True).start()

        wake_intent = {
            "wake_greeting": True,
            "sleep_hours": self.wake_report.get("sleep_hours", 0.0),
            "app_name": "Windows",
            "mood_label": self.engine.homeostasis.mood_label(),
        }
        res = self.voice.generate(wake_intent)
        self.bubble.anchor_to_orb(self.orb.pos(), self.cfg.ui.orb_size)
        note = f"起床復元 ({self.engine.memory.episodes_hv.shape[0]}記憶)"
        if self.wake_report.get("migrated_from"):
            note = f"v{self.wake_report['migrated_from']} 形式の記憶を v4 へ移行して起床"
        if self.wake_report.get("archived_legacy"):
            note = "互換のない旧記憶を安全退避して起動"
        self.bubble.show_message(res.text, note=note)
        self.chat_panel.append_agent(
            res.text,
            tag="Wake",
            memory_note=note,
            meta={"route_label": "起床挨拶 (Wake)", "act": "WAKE"},
        )
        if self.wake_report.get("warning"):
            self.chat_panel.append_system(f"チェックポイント警告: {self.wake_report['warning']}")
        if self.diagnostics:
            self.chat_panel.append_system(chat_summary(self.diagnostics))
            missing = [d.name for d in self.diagnostics if d.status in ("missing", "warn")]
            self.hud.diag_text = ("診断: " + ", ".join(missing) + " を確認（チャット参照）") if missing else ""
        self._pulse_while_bubble(res.text)

    def _on_tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.toggle_hud()

    def _show_context_menu(self, global_pos: QPoint) -> None:
        self.tray_menu.popup(global_pos)

    def toggle_hud(self) -> None:
        if self.hud.isVisible():
            self.hud.hide()
        else:
            self.hud.show()
            self.hud.raise_()
            if self._last_telemetry is not None:
                self.hud.update_telemetry(self._last_telemetry, *self._status_texts())

    def toggle_chat(self) -> None:
        if self.chat_panel.isVisible():
            self.chat_panel.hide()
        else:
            self.chat_panel.show()
            self.chat_panel.raise_()
            self.chat_panel.input_box.setFocus()

    def _toggle_reticle(self, checked: bool) -> None:
        self._show_reticle = checked
        self.act_reticle.setText(f"視線ハイライト表示 (Gaze: {'ON' if checked else 'OFF'})")

    def check_vlm_ram(self) -> float:
        if self.voice.backend != "ollama":
            return 0.0
        mb = self.voice.runner_ram_mb()
        limit = float(self.cfg.voice.max_runner_ram_mb)
        if limit > 0 and mb > limit:
            ok = self.voice.unload()
            self.chat_panel.append_system(
                f"言語野（Ollama）の RAM が {mb:.0f} MB まで増えたので、モデルを一度降ろしました"
                f"（{'成功' if ok else '失敗'}・次の発話で約4秒かけて読み直します）"
            )
        return mb

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self.orb.set_paused(self._paused)
        self.act_pause.setText("再開 (Resume)" if self._paused else "一時停止 (Pause)")

    # ------------------------------------------------------------------ brain loop
    def _on_brain_tick(self) -> None:
        if self._paused:
            return
        t = self.engine.tick()
        self._handle_telemetry(t)

    def _show_telemetry(self, t: StepTelemetry) -> None:
        self._last_telemetry = t
        self.orb.apply_telemetry(t)
        self.chat_panel.update_status(t)
        if self.hud.isVisible():
            self.hud.update_telemetry(t, *self._status_texts())

    def _handle_telemetry(self, t: StepTelemetry) -> None:
        self._show_telemetry(t)
        if t.action in ("SACCADE_ZOOM",) + SPEECH_ACTS:
            if self._show_reticle and 0 <= t.target_patch < len(t.patch_boxes):
                box = t.patch_boxes[t.target_patch]
                gaze_lbl = f" [{t.gaze_target_label}]" if getattr(t, "gaze_target_label", "") else ""
                act_lbl = "拡大注視 (ZOOM)" if t.action == "SACCADE_ZOOM" else f"注目 ({t.action})"
                self.reticle.show_target(
                    box.left, box.top, box.width, box.height,
                    label=f"{act_lbl} z={t.vfe_zscore:+.1f} | 探索×{t.latent_epistemic.get(t.action, 0.0):.1f} | #{box.index}{gaze_lbl}",
                    is_spike=(t.vfe_zscore >= 1.4),
                )
        if t.napped and t.nap_stats:
            self.chat_panel.append_system(
                f"うとうと昼寝（{t.nap_stats.get('mode')}）: loss {t.nap_stats.get('loss_before', 0):.3f}"
                f" → {t.nap_stats.get('loss_after', 0):.3f}"
            )
        if t.action in SPEECH_ACTS:
            self._dispatch_voice(self.engine.build_speech_intent(t), t, is_chat_reply=False)

    # ------------------------------------------------------------------ chat (comprehension -> brain -> speech)
    def on_user_chat(self, text: str) -> None:
        self.orb.trigger_pulse()
        if self.cfg.voice.intent_extraction == "auto" and self.voice.backend != "proto_only":
            def _worker() -> None:
                js = self.voice.extract_intent_json(text)
                self._voice_signals.intent_ready.emit(text, js)

            self._executor.submit(_worker)
        else:
            self._process_chat(text, None)

    def _process_chat(self, text: str, vlm_json: object) -> None:
        t, intent, ui = self.engine.process_user_message(text, vlm_json if isinstance(vlm_json, dict) else None)
        self._show_telemetry(t)
        self.chat_panel.append_system(
            f"理解: {ui.intent}（{ui.as_dict()['intent_ja']}）/ 話題={ui.topic or '-'} / 感情価={ui.valence:+.2f}"
            f" / 画面言及={ui.mentions_screen} / 質問={ui.is_question} [{ui.source}]"
            + (f" / 前回の自発発話→{t.speech_feedback}" if t.speech_feedback else "")
        )
        self._dispatch_voice(intent, t, is_chat_reply=True)

    def force_scan(self) -> None:
        t = self.engine.tick(force_saccade=True)
        self.orb.trigger_pulse()
        self._handle_telemetry(t)

    def force_speak(self) -> None:
        t = self.engine.tick(force_speak=True)
        self.orb.trigger_pulse()
        self._show_telemetry(t)
        self._dispatch_voice(self.engine.build_speech_intent(t), t, is_chat_reply=False)

    def run_nap_consolidation(self) -> None:
        self.orb.set_sleeping(8.0)
        res = self.engine.run_nap_and_memory_consolidation(trigger="manual")
        nap, mem = res["nap"], res["memory"]
        self.bubble.anchor_to_orb(self.orb.pos(), self.cfg.ui.orb_size)
        msg = (
            f"昼寝固定化（{nap['mode']}）：世界モデル loss {nap['loss_before']:.3f}→{nap['loss_after']:.3f} "
            f"(std={nap['min_std_b']:.3f}) / 記憶統合 {mem['merged_count']}件"
        )
        self.bubble.show_message(msg)
        self.chat_panel.append_agent(
            msg,
            tag="Nap",
            meta={"route_label": "昼寝固定化 (Nap)", "act": "NAP"},
        )

    # ------------------------------------------------------------------ language cortex + voice
    def _dispatch_voice(self, intent: dict[str, Any], t: StepTelemetry, is_chat_reply: bool) -> None:
        if self._voice_busy and not is_chat_reply:
            return
        self._voice_busy = True
        fovea, periph = t.fovea_image, t.peripheral_image

        def _worker() -> None:
            t0 = time.perf_counter()
            res = self.voice.generate(intent, fovea_image=fovea, peripheral_image=periph)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._voice_signals.finished.emit((res, intent, t, elapsed_ms), is_chat_reply)

        self._executor.submit(_worker)

    def _on_voice_finished(self, payload: object, is_chat_reply: bool) -> None:
        self._voice_busy = False
        if isinstance(payload, tuple) and len(payload) == 4:
            res, intent, t, elapsed_ms = payload
        else:
            res, intent, t = payload  # type: ignore[misc]
            elapsed_ms = 0.0
        backend_used = str(getattr(res, "backend_used", "") or "")
        if self.cfg.voice.guard_enabled and self.guard is not None and backend_used != "proto_only":
            res = apply_guard(res, intent, self.guard, self.voice)
            self.guard_stats["checked"] += 1
            backend_used = str(getattr(res, "backend_used", "") or "")
            if backend_used.endswith("->guarded"):
                self.guard_stats["rejected"] += 1
        tag = getattr(res, "gwt_tag", None) or ""
        guard_dict = getattr(res, "guard", None)
        guard_reason = str(getattr(res, "guard_reason", "") or "")
        guard_replaced = backend_used.endswith("->guarded") or (
            isinstance(guard_dict, dict) and not guard_dict.get("ok", True)
        )
        if not guard_reason and isinstance(guard_dict, dict) and not guard_dict.get("ok", True):
            guard_reason = ", ".join(str(v) for v in guard_dict.get("violations", []))[:80]
        if guard_replaced and guard_reason:
            tag += f" | guard: {guard_reason} → 脳の言葉に差し替え"

        res_latency = getattr(res, "latency_ms", None)
        latency_ms = float(res_latency) if (res_latency is not None and float(res_latency) > 0) else float(elapsed_ms)
        act_name = (
            getattr(res, "act", None)
            or (intent.get("act") if isinstance(intent, dict) else None)
            or getattr(t, "action", "")
        )
        meta = {
            "backend_used": backend_used,
            "source": getattr(res, "source", "") or "",
            "model": getattr(res, "model", "") or getattr(self.voice, "model", "") or "",
            "guard_replaced": guard_replaced,
            "guard_reason": guard_reason,
            "act": str(act_name or ""),
            "latency_ms": latency_ms,
        }
        self.bubble.anchor_to_orb(self.orb.pos(), self.cfg.ui.orb_size)
        self.bubble.show_message(res.text, note=res.memory_note, duration_sec=self.cfg.ui.bubble_duration_sec)
        if is_chat_reply or self.chat_panel.isVisible():
            self.chat_panel.append_agent(res.text, tag=tag, memory_note=res.memory_note, meta=meta)
        self._pulse_while_bubble(res.text)
        self.engine.record_spoken_utterance(t, res.text)

    def _pulse_while_bubble(self, text: str) -> None:
        """The orb's speaking pulse follows the bubble: an estimated reading time, never longer than the bubble."""
        self.orb.set_speaking(True, min(float(self.cfg.ui.bubble_duration_sec), max(1.5, 0.11 * len(text))))

    def sleep_and_exit(self) -> None:
        self.tick_timer.stop()
        self.autosave_timer.stop()
        self.vlm_ram_timer.stop()
        self.orb.set_sleeping(10.0)
        self.engine.save_checkpoint(run_sleep_replay=True)
        self.engine.release_gpu_memory()
        self.reticle.hide()
        self.bubble.hide()
        self.chat_panel.hide()
        self.hud.hide()
        self.orb.hide()
        self.tray.hide()
        self._executor.shutdown(wait=False)
        try:
            self.voice.unload()  # free the VLM's VRAM too (AGENTS.md: "おやすみ" releases VRAM completely)
        except Exception:
            pass
        if self.instance_lock is not None:
            self.instance_lock.release()
        self.app.quit()
