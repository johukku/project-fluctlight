"""Bidirectional Chat Panel UI (v4.1) with live brain status bar and response meta tags."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


MOOD_LABELS: dict[str, str] = {
    "Tired": "眠い (Tired)",
    "Surprised": "びっくり (Surprised)",
    "Uneasy": "そわそわ (Uneasy)",
    "Curious": "わくわく (Curious)",
    "Happy": "うれしい (Happy)",
    "Focused": "集中 (Focused)",
    "Calm": "おだやか (Calm)",
}

SPEECH_ACT_LABELS: dict[str, str] = {
    "STAY_QUIET": "静観 (QUIET)",
    "SACCADE_ZOOM": "拡大注視 (ZOOM)",
    "ASK_QUESTION": "質問 (ASK)",
    "OFFER_INSIGHT": "気づき共有 (INSIGHT)",
    "EMPATHIZE_REST": "休憩提案 (REST)",
    "SUGGEST_REST": "休憩提案 (REST)",
    "REPORT_STATE": "状態報告 (STATE)",
    "REPORT_ATTENTION": "視線報告 (ATTENTION)",
    "REPORT_MEMORY": "記憶報告 (MEMORY)",
    "OFFER_HELP": "手伝い提案 (HELP)",
    "EMPATHIZE": "共感 (EMPATHIZE)",
    "THANK": "お礼 (THANK)",
    "GREET": "挨拶 (GREET)",
    "SMALLTALK": "雑談 (SMALLTALK)",
    "ACK_QUIET": "静観了解 (QUIET)",
    "DECLINE_ACTION": "操作不可 (DECLINE)",
    "DECLINE_UNKNOWN": "不明回答 (UNKNOWN)",
    "ABSTAIN_UNKNOWN": "記憶なし保留 (ABSTAIN)",
    "INTRODUCE_SELF": "自己紹介 (SELF)",
    "LEARNED_CONCEPT": "概念学習 (LEARNED)",
    "WAKE": "起床挨拶 (Wake)",
    "NAP": "昼寝固定化 (Nap)",
}


def format_speech_act_ja(act: str | None) -> str:
    if not act:
        return ""
    key = str(act).strip()
    return SPEECH_ACT_LABELS.get(key, key)


def format_route_badge(meta: dict[str, Any] | None) -> tuple[str, str, str]:
    """Return (label, bg_hex, fg_hex) describing the generation route."""
    if not meta:
        return ("", "", "")
    explicit = str(meta.get("route_label", "") or "").strip()
    if explicit:
        return (explicit, "#1a2f4a", "#93d8ff")

    backend = str(meta.get("backend_used", "") or "").strip()
    source = str(meta.get("source", "") or "").strip()
    model = str(meta.get("model", "") or "").strip()
    act = str(meta.get("act", "") or "").strip()
    guard_replaced = bool(meta.get("guard_replaced", False)) or backend.endswith("->guarded")
    guard_reason = str(meta.get("guard_reason", "") or "").strip()

    if guard_replaced:
        reason_short = guard_reason[:36] if guard_reason else "検閲基準"
        return (f"ガード代替 ({reason_short})", "#452814", "#ffb26b")

    if (
        source in ("abstain", "abstain_unknown", "instant_abstain")
        or act in ("ABSTAIN_UNKNOWN", "DECLINE_UNKNOWN")
        or "abstain" in backend.lower()
    ):
        return ("記憶なし即決", "#2d1d47", "#d4b3ff")

    low_b = backend.lower()
    low_m = model.lower()
    if "ollama" in low_b or "8b" in low_m or source in ("ollama", "vlm"):
        if "8b" in low_m:
            return ("8B VLM", "#12382c", "#6ee7b7")
        tag_m = model.split(":")[0] if model else "VLM"
        return (f"VLM ({tag_m})", "#12382c", "#6ee7b7")

    if "mock" in low_b:
        return ("Mock VLM", "#1b3347", "#7dd3fc")

    if "proto" in low_b or source == "proto":
        return ("プロト定型 (Proto)", "#1f293d", "#cbd5e1")

    fallback = backend or source
    return (fallback, "#1f293d", "#cbd5e1") if fallback else ("", "", "")


class ChatPanelWidget(QWidget):
    """Dark-glass floating bidirectional chat window integrated with GWT & Social POMDP."""

    message_submitted = Signal(str)

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowTitle("Mini-Fluctlight v4.1 チャット (Chat)")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.resize(440, 580)
        self.setStyleSheet(
            """
            QWidget {
                background-color: #0b101b;
                color: #e4ecfa;
                font-family: "Yu Gothic UI", "Segoe UI", sans-serif;
                font-size: 11px;
            }
            QFrame#statusBarCard {
                background-color: #10192b;
                border: 1px solid #263858;
                border-radius: 8px;
            }
            QTextEdit {
                background-color: #0e1524;
                border: 1px solid #25344f;
                border-radius: 8px;
                padding: 8px;
                color: #e4ecfa;
            }
            QLineEdit {
                background-color: #141f36;
                border: 1px solid #354e7a;
                border-radius: 6px;
                padding: 7px 10px;
                color: #f0f6ff;
            }
            QLineEdit:focus {
                border: 1px solid #5bc8ff;
            }
            QPushButton {
                background-color: #1c3559;
                border: 1px solid #3e70b0;
                border-radius: 6px;
                padding: 7px 14px;
                color: #eef6ff;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #274a7a;
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Live status bar card: Mood / Flow-Struggle / Gaze Target
        self.status_card = QFrame()
        self.status_card.setObjectName("statusBarCard")
        status_lay = QVBoxLayout(self.status_card)
        status_lay.setContentsMargins(10, 7, 10, 7)
        status_lay.setSpacing(3)

        self.lbl_status = QLabel("気分 (Mood): おだやか (Calm)  |  作業空気 (State): 通常 (Flow 0.00 / Struggle 0.00)")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #7cdfff; font-weight: bold; font-size: 10.5px;")
        status_lay.addWidget(self.lbl_status)

        self.lbl_gaze_status = QLabel("視線の先 (Gaze): 待機中 (Idle)")
        self.lbl_gaze_status.setWordWrap(True)
        self.lbl_gaze_status.setStyleSheet("color: #a9c0de; font-size: 10px;")
        status_lay.addWidget(self.lbl_gaze_status)

        root.addWidget(self.status_card)

        self.history = QTextEdit()
        self.history.setReadOnly(True)
        root.addWidget(self.history, 1)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("話しかける（例：今どこ見てる？ / ちょっと静かにして）...")
        self.input_box.returnPressed.connect(self._submit)
        self.btn_send = QPushButton("送信 (Send)")
        self.btn_send.clicked.connect(self._submit)
        input_row.addWidget(self.input_box, 1)
        input_row.addWidget(self.btn_send)
        root.addLayout(input_row)

        self._last_meta_summary: str = ""

    def update_status(self, t: Any) -> None:
        """Update top real-time status bar from StepTelemetry."""
        mood_raw = str(getattr(t, "mood_label", "Calm") or "Calm")
        mood_txt = MOOD_LABELS.get(mood_raw, mood_raw)

        flow = float(getattr(t, "flow_score", 0.0) or 0.0)
        struggle = float(getattr(t, "struggle_score", 0.0) or 0.0)
        if flow >= 0.55:
            work_txt = f"没頭中 (Flow {flow:.2f})"
        elif struggle >= 0.55:
            work_txt = f"苦戦検知 (Struggle {struggle:.2f})"
        else:
            work_txt = f"通常 (Flow {flow:.2f} / Struggle {struggle:.2f})"

        self.lbl_status.setText(f"気分 (Mood): {mood_txt}  |  集中/苦戦: {work_txt}")

        patch_idx = int(getattr(t, "target_patch", 0) or 0)
        gaze_label = str(getattr(t, "gaze_target_label", "") or "").strip()
        fovea_ok = bool(getattr(t, "fovea_verified", False))
        app_name = str(getattr(t, "app_name", "") or "").strip()
        target_part = f"区画#{patch_idx} ({gaze_label})" if gaze_label else f"区画#{patch_idx}"
        ver_part = "拡大確認済 (Verified)" if fovea_ok else "周辺観測 (Peripheral)"
        app_part = f" | {app_name}" if app_name else ""
        self.lbl_gaze_status.setText(f"視線の先 (Gaze): {target_part} · {ver_part}{app_part}")

    def _submit(self) -> None:
        text = self.input_box.text().strip()
        if not text:
            return
        self.input_box.clear()
        self.append_user(text)
        self.message_submitted.emit(text)

    def append_user(self, text: str) -> None:
        body = self._esc(text).replace("\n", "<br>")
        html = (
            "<table width='100%' cellspacing='0' cellpadding='0' style='margin:6px 0 6px 24px;'>"
            "<tr><td style='background-color:#152742; border-left:3px solid #56d4ff; "
            "border-radius:6px; padding:8px 10px;'>"
            "<div style='color:#7cdfff; font-size:9.5px; font-weight:bold; margin-bottom:3px;'>"
            "あなた (You)</div>"
            f"<div style='color:#eef7ff; font-size:11px; line-height:1.45;'>{body}</div>"
            "</td></tr></table>"
        )
        self.history.append(html)

    def append_agent(
        self,
        text: str,
        tag: str | None = None,
        memory_note: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        body = self._esc(text).replace("\n", "<br>")
        pills: list[str] = []
        plain_parts: list[str] = []

        route_label, route_bg, route_fg = format_route_badge(meta)
        if route_label:
            pills.append(self._pill(route_label, route_bg, route_fg))
            plain_parts.append(route_label)

        act_raw = (meta or {}).get("act") if isinstance(meta, dict) else None
        act_label = format_speech_act_ja(act_raw)
        if act_label:
            pills.append(self._pill(act_label, "#182640", "#b7e1ff"))
            plain_parts.append(act_label)

        lat_val = (meta or {}).get("latency_ms") if isinstance(meta, dict) else None
        if lat_val is not None:
            try:
                lat_f = float(lat_val)
                if lat_f > 0:
                    lat_txt = f"{lat_f:.0f} ms"
                    pills.append(self._pill(lat_txt, "#162033", "#9fb4d1"))
                    plain_parts.append(lat_txt)
            except (TypeError, ValueError):
                pass

        if tag and not route_label and not act_label:
            pills.append(self._pill(tag, "#162033", "#9fb4d1"))
            plain_parts.append(tag)
        elif tag and "guard:" in tag and not (meta and meta.get("guard_replaced")):
            pills.append(self._pill(tag[:48], "#452814", "#ffb26b"))
            plain_parts.append(tag[:48])

        if memory_note:
            pills.append(self._pill(f"記憶: {memory_note}", "#1a2540", "#a6d8ff"))
            plain_parts.append(memory_note)

        self._last_meta_summary = " | ".join(plain_parts)
        footer_html = ""
        if pills:
            footer_html = (
                "<div style='margin-top:6px; line-height:1.6;'>"
                + "&nbsp;".join(pills)
                + "</div>"
            )

        html = (
            "<table width='100%' cellspacing='0' cellpadding='0' style='margin:6px 16px 6px 0;'>"
            "<tr><td style='background-color:#121c30; border-left:3px solid #6ee7b7; "
            "border-radius:6px; padding:8px 10px;'>"
            "<div style='color:#7ef2c8; font-size:9.5px; font-weight:bold; margin-bottom:3px;'>"
            "Fluctlight</div>"
            f"<div style='color:#edf4ff; font-size:11px; line-height:1.5;'>{body}</div>"
            f"{footer_html}"
            "</td></tr></table>"
        )
        self.history.append(html)

    def append_system(self, text: str) -> None:
        body = self._esc(text).replace("\n", "<br>")
        self.history.append(
            f"<p style='color:#7f96b8; font-size:9.5px; margin:3px 4px;'>{body}</p>"
        )

    def _pill(self, label: str, bg: str, fg: str) -> str:
        return (
            f"<span style='background-color:{bg}; color:{fg}; font-size:9px; "
            f"padding:1px 5px; border-radius:3px;'>[{self._esc(label)}]</span>"
        )

    def _esc(self, s: str) -> str:
        return (
            str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
