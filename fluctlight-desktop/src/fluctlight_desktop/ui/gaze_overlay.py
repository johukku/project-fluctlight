"""Click-through screen gaze reticle overlay highlighting the attended saccade patch."""

from __future__ import annotations

from PySide6.QtCore import QRect, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget


class GazeReticleOverlay(QWidget):
    """Translucent click-through sci-fi bracket highlighting Active Inference saccade targets."""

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

        self._alpha = 0.0
        self._label = "拡大注視 (SACCADE)"
        self._accent = QColor(56, 217, 255)
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(33)
        self._fade_timer.timeout.connect(self._on_fade_tick)

    def show_target(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        label: str = "拡大注視 (SACCADE)",
        is_spike: bool = False,
    ) -> None:
        margin = 6
        self.setGeometry(left - margin, top - margin, width + margin * 2, height + margin * 2)
        self._label = label
        self._accent = QColor(255, 118, 92) if is_spike else QColor(56, 217, 255)
        self._alpha = 1.0
        self.show()
        self.raise_()
        self._fade_timer.start()
        self.update()

    def _on_fade_tick(self) -> None:
        self._alpha -= 0.03
        if self._alpha <= 0.0:
            self._alpha = 0.0
            self._fade_timer.stop()
            self.hide()
        else:
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._alpha <= 0.01:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(6, 6, -6, -6)
        fill_col = QColor(self._accent)
        fill_col.setAlpha(int(22 * self._alpha))
        painter.fillRect(rect, fill_col)

        pen_col = QColor(self._accent)
        pen_col.setAlpha(int(230 * self._alpha))
        pen = QPen(pen_col, 2.2)
        painter.setPen(pen)

        c = min(28, rect.width() // 5, rect.height() // 5)
        l, t, r, b = rect.left(), rect.top(), rect.right(), rect.bottom()

        # Four corner brackets
        painter.drawLine(l, t, l + c, t)
        painter.drawLine(l, t, l, t + c)

        painter.drawLine(r - c, t, r, t)
        painter.drawLine(r, t, r, t + c)

        painter.drawLine(l, b - c, l, b)
        painter.drawLine(l, b, l + c, b)

        painter.drawLine(r - c, b, r, b)
        painter.drawLine(r, b - c, r, b)

        # Bilingual Japanese/English label pill
        font = QFont("Yu Gothic UI", 9, QFont.Weight.Bold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        max_w = max(120, rect.width() - 12)
        elided = fm.elidedText(self._label, Qt.TextElideMode.ElideRight, max_w - 10)
        text_w = min(max_w, fm.horizontalAdvance(elided) + 12)
        pill_rect = QRect(l + 6, t + 4, text_w, 20)

        bg_col = QColor(11, 16, 27, int(205 * self._alpha))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_col)
        painter.drawRoundedRect(pill_rect, 4, 4)

        painter.setPen(pen_col)
        painter.drawText(
            pill_rect.adjusted(6, 0, -4, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
