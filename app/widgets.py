"""
Komponen UI bersama: ikon yang digambar dengan QPainter (tanpa file aset),
logo, toggle switch, combo/spin box berpanah untuk halaman bergaya,
pelacak tahap proses, kartu langkah, dan pewarna log.
"""

import re

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QSyntaxHighlighter,
    QTextCharFormat,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyleOptionSpinBox,
    QVBoxLayout,
    QWidget,
)

from app import theme


# =========================
# IKON
# =========================
def _poly(painter, *points, closed=False):
    polygon = QPolygonF([QPointF(x, y) for x, y in points])
    if closed:
        painter.drawPolygon(polygon)
    else:
        painter.drawPolyline(polygon)


def _draw_icon(name, p, color):
    """Menggambar ikon di kanvas 24x24 dengan garis 2px."""

    fill = QBrush(color)

    if name == "upload":
        p.drawLine(QPointF(12, 15), QPointF(12, 4))
        _poly(p, (7, 9), (12, 4), (17, 9))
        _poly(p, (4, 15), (4, 20), (20, 20), (20, 15))
    elif name == "download":
        p.drawLine(QPointF(12, 4), QPointF(12, 15))
        _poly(p, (7, 10), (12, 15), (17, 10))
        _poly(p, (4, 15), (4, 20), (20, 20), (20, 15))
    elif name == "video":
        p.drawRoundedRect(QRectF(3, 6, 13, 12), 2.5, 2.5)
        _poly(p, (16, 10.5), (21, 7.5), (21, 16.5), (16, 13.5), closed=True)
    elif name == "play":
        p.setBrush(fill)
        _poly(p, (8, 5), (19, 12), (8, 19), closed=True)
    elif name == "stop":
        p.setBrush(fill)
        p.drawRoundedRect(QRectF(7, 7, 10, 10), 2, 2)
    elif name == "folder":
        _poly(p, (3, 6.5), (9.5, 6.5), (11.5, 9), (21, 9), (21, 19), (3, 19), closed=True)
    elif name == "file":
        _poly(p, (6, 3), (14, 3), (19, 8), (19, 21), (6, 21), closed=True)
        _poly(p, (14, 3), (14, 8), (19, 8))
    elif name == "cube":
        _poly(p, (12, 3), (20, 7.5), (20, 16.5), (12, 21), (4, 16.5), (4, 7.5), closed=True)
        _poly(p, (4, 7.5), (12, 12), (20, 7.5))
        p.drawLine(QPointF(12, 12), QPointF(12, 21))
    elif name == "scene":
        _poly(p, (3, 19), (9, 10.5), (13, 15), (16, 11.5), (21, 19), closed=True)
        p.drawEllipse(QPointF(16.5, 6.5), 2, 2)
    elif name == "reset":
        p.drawArc(QRectF(4.5, 4.5, 15, 15), 100 * 16, 290 * 16)
        _poly(p, (4, 3.5), (4.8, 8.6), (9.6, 7.2))
    elif name == "contrast":
        p.drawEllipse(QPointF(12, 12), 8, 8)
        path = QPainterPath()
        path.moveTo(12, 4)
        path.arcTo(QRectF(4, 4, 16, 16), 90, 180)
        path.closeSubpath()
        p.fillPath(path, fill)
    elif name == "sliders":
        p.drawLine(QPointF(4, 8), QPointF(20, 8))
        p.drawLine(QPointF(4, 16), QPointF(20, 16))
        p.setBrush(QBrush(QColor(theme.PANEL)))
        p.drawEllipse(QPointF(9, 8), 2.4, 2.4)
        p.drawEllipse(QPointF(15, 16), 2.4, 2.4)
    elif name == "activity":
        _poly(p, (3, 12), (7, 12), (10, 5), (14, 19), (17, 12), (21, 12))
    elif name == "terminal":
        p.drawRoundedRect(QRectF(3, 5, 18, 14), 2.5, 2.5)
        _poly(p, (7, 10), (10, 12.5), (7, 15))
        p.drawLine(QPointF(12, 15), QPointF(16.5, 15))
    elif name == "check":
        _poly(p, (5, 12.5), (10, 17), (19, 7))
    elif name == "info":
        p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
        p.drawLine(QPointF(12, 11), QPointF(12, 16))
        p.setBrush(fill)
        p.drawEllipse(QPointF(12, 7.8), 0.6, 0.6)
    else:
        raise KeyError(name)


def make_icon(name, color=theme.TEXT, size=20, disabled_color="#bcae9e"):
    """QIcon dari ikon bernama; ikut berwarna pudar saat tombol nonaktif."""

    icon = QIcon()
    for mode, tint in ((QIcon.Mode.Normal, color), (QIcon.Mode.Disabled, disabled_color)):
        for scale in (1, 2):
            pixmap = QPixmap(size * scale, size * scale)
            pixmap.setDevicePixelRatio(scale)
            pixmap.fill(Qt.GlobalColor.transparent)

            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.scale(size / 24, size / 24)
            tint_color = QColor(tint)
            pen = QPen(tint_color, 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            _draw_icon(name, painter, tint_color)
            painter.end()

            icon.addPixmap(pixmap, mode)
    return icon


def brand_pixmap(size=34):
    """Logo SplatForge: ubin terakota dengan tiga 'splat' Gaussian."""

    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)

    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 34, size / 34)

    gradient = QLinearGradient(0, 0, 34, 34)
    gradient.setColorAt(0, QColor("#d9875a"))
    gradient.setColorAt(1, QColor("#7e3a1f"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(gradient))
    p.drawRoundedRect(QRectF(0, 0, 34, 34), 9, 9)

    for (x, y, rx, ry, angle, alpha) in [
        (13, 20, 8.5, 5.5, -30, 235),
        (21.5, 13, 6.5, 4.2, 25, 190),
        (22, 23, 3.8, 2.6, -10, 150),
    ]:
        p.save()
        p.translate(x, y)
        p.rotate(angle)
        p.setBrush(QColor(255, 248, 238, alpha))
        p.drawEllipse(QPointF(0, 0), rx, ry)
        p.restore()

    p.end()
    return pixmap


# =========================
# INPUT
# =========================
def _chevron(painter, cx, cy, down, color, half=3.5):
    pen = QPen(QColor(color), 1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    d = 1.8 if down else -1.8
    _poly(painter, (cx - half, cy - d), (cx, cy + d), (cx + half, cy - d))


class ArrowComboBox(QComboBox):
    """Combo box bergaya: style sheet menghapus panah bawaan, ini menggambarnya lagi."""

    def __init__(self, arrow_color=theme.ACCENT_TEXT):
        super().__init__()
        self._arrow_color = QColor(arrow_color)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = self._arrow_color if self.isEnabled() else QColor(theme.FAINT)
        _chevron(painter, self.width() - 15, self.height() / 2, True, color)
        painter.end()


class ArrowSpinBox(QSpinBox):
    """Spin box bergaya dengan panah atas/bawah yang digambar sendiri."""

    def __init__(self, arrow_color=theme.ACCENT_TEXT):
        super().__init__()
        self._arrow_color = QColor(arrow_color)

    def paintEvent(self, event):
        super().paintEvent(event)

        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        style = self.style()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = self._arrow_color if self.isEnabled() else QColor(theme.FAINT)

        for control, down in (
            (QStyle.SubControl.SC_SpinBoxUp, False),
            (QStyle.SubControl.SC_SpinBoxDown, True),
        ):
            rect = style.subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, self)
            _chevron(painter, rect.center().x() + 0.5, rect.center().y() + 0.5, down, color, half=3)

        painter.end()


class ToggleSwitch(QCheckBox):
    """QCheckBox yang tampil sebagai sakelar geser."""

    TRACK_W, TRACK_H = 38, 22

    def __init__(self, text=""):
        super().__init__(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self):
        metrics = self.fontMetrics()
        width = self.TRACK_W + 10 + metrics.horizontalAdvance(self.text())
        return QSize(width, max(self.TRACK_H, metrics.height()) + 4)

    def minimumSizeHint(self):
        return QSize(self.TRACK_W, self.TRACK_H + 4)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        top = (self.height() - self.TRACK_H) / 2
        track = QRectF(0, top, self.TRACK_W, self.TRACK_H)

        on = self.isChecked()
        enabled = self.isEnabled()
        track_color = QColor(theme.ACCENT if on else "#d9cbb8")
        if not enabled:
            track_color.setAlpha(110)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track_color)
        painter.drawRoundedRect(track, self.TRACK_H / 2, self.TRACK_H / 2)

        knob = self.TRACK_H - 6
        x = track.right() - knob - 3 if on else track.left() + 3
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QRectF(x, top + 3, knob, knob))

        painter.setPen(QColor(theme.TEXT if enabled else theme.FAINT))
        text_rect = self.rect().adjusted(self.TRACK_W + 10, 0, 0, 0)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        painter.end()


def make_button(text, name, icon=None, icon_color=None, handler=None):
    button = QPushButton(text)
    button.setObjectName(name)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        color = icon_color or {
            "primary": "#ffffff",
            "danger": theme.DANGER,
        }.get(name, theme.ACCENT_TEXT)
        button.setIcon(make_icon(icon, color, 18))
        button.setIconSize(QSize(17, 17))
    if handler:
        button.clicked.connect(handler)
    return button


def make_label(text="", name=None, wrap=False):
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


# =========================
# KARTU LANGKAH
# =========================
class StepCard(QFrame):
    """Kartu sidebar: lencana nomor, judul, keterangan, lalu isi."""

    def __init__(self, number, title, subtitle):
        super().__init__()
        self.setObjectName("card")

        badge = QLabel(str(number))
        badge.setObjectName("stepBadge")
        badge.setFixedSize(26, 26)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(make_label(title, "cardTitle"))
        titles.addWidget(make_label(subtitle, "cardSubtitle"))

        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(badge, alignment=Qt.AlignmentFlag.AlignTop)
        header.addLayout(titles, stretch=1)

        self.body = QVBoxLayout()
        self.body.setSpacing(9)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(12)
        layout.addLayout(header)
        layout.addLayout(self.body)


# =========================
# AREA LETAK VIDEO
# =========================
class DropZone(QFrame):
    """Bingkai bergaris putus-putus yang menerima video seret-lepas."""

    file_dropped = pyqtSignal(str)

    def __init__(self, extensions):
        super().__init__()
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self._extensions = tuple(e.lower() for e in extensions)

    def _video_url(self, event):
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            path = url.toLocalFile()
            if path.lower().endswith(self._extensions):
                return path
        return None

    def _set_active(self, active):
        self.setProperty("active", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event):
        if self.isEnabled() and self._video_url(event):
            self._set_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._set_active(False)

    def dropEvent(self, event):
        self._set_active(False)
        path = self._video_url(event)
        if path:
            event.acceptProposedAction()
            self.file_dropped.emit(path)

    def set_has_video(self, has_video):
        self.setProperty("hasVideo", "true" if has_video else "false")
        self.style().unpolish(self)
        self.style().polish(self)


# =========================
# PELACAK TAHAP
# =========================
class StageTracker(QWidget):
    """
    Titik-titik tahap pipeline yang menyala sesuai progres:
    selesai (centang), sedang berjalan (cincin), gagal (merah), belum.
    """

    def __init__(self, stages):
        super().__init__()
        # [(label, start, end)], batas mengikuti potongan progress bar Reporter
        self.stages = stages
        self._value = 0
        self._state = "idle"        # idle | running | done | failed
        self.setMinimumHeight(52)

    def reset(self):
        self._value, self._state = 0, "idle"
        self.update()

    def start(self):
        self._value, self._state = 0, "running"
        self.update()

    def set_value(self, value):
        self._value = value
        self.update()

    def finish(self, success):
        self._state = "done" if success else "failed"
        self.update()

    def set_stages(self, stages):
        self.stages = stages
        self.update()

    def _current(self):
        for index, (_, start, end) in enumerate(self.stages):
            if self._value < end:
                return index
        return len(self.stages) - 1

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        count = len(self.stages)
        margin = 22
        span = max(self.width() - 2 * margin, 1)
        xs = [margin + span * i / max(count - 1, 1) for i in range(count)]
        y, r = 13, 9

        current = self._current()

        def status(index):
            if self._state == "done":
                return "done"
            if self._state == "idle":
                return "pending"
            if index < current:
                return "done"
            if index == current:
                return "failed" if self._state == "failed" else "active"
            return "pending"

        # garis penghubung
        for i in range(count - 1):
            done = status(i) == "done"
            painter.setPen(QPen(QColor(theme.ACCENT if done else "#e3d6c5"), 2))
            painter.drawLine(QPointF(xs[i] + r + 3, y), QPointF(xs[i + 1] - r - 3, y))

        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1.5, 7))

        for i, (label, _, _) in enumerate(self.stages):
            state = status(i)
            center = QPointF(xs[i], y)

            if state == "done":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(theme.ACCENT))
                painter.drawEllipse(center, r, r)
                pen = QPen(QColor("#ffffff"), 1.8)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                _poly(painter, (xs[i] - 4, y), (xs[i] - 1, y + 3), (xs[i] + 4.2, y - 3))
            elif state == "active":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(theme.ACCENT_SOFT))
                painter.drawEllipse(center, r + 3, r + 3)
                painter.setBrush(QColor(theme.PANEL))
                painter.setPen(QPen(QColor(theme.ACCENT), 2.2))
                painter.drawEllipse(center, r - 1, r - 1)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(theme.ACCENT))
                painter.drawEllipse(center, 3, 3)
            elif state == "failed":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(theme.DANGER))
                painter.drawEllipse(center, r, r)
                pen = QPen(QColor("#ffffff"), 1.8)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawLine(QPointF(xs[i] - 3, y - 3), QPointF(xs[i] + 3, y + 3))
                painter.drawLine(QPointF(xs[i] + 3, y - 3), QPointF(xs[i] - 3, y + 3))
            else:
                painter.setPen(QPen(QColor("#d9cbb8"), 2))
                painter.setBrush(QColor(theme.PANEL))
                painter.drawEllipse(center, r - 1, r - 1)

            painter.setFont(font)
            painter.setPen(QColor(theme.ACCENT_TEXT if state in ("active", "done") else theme.FAINT))
            if state == "failed":
                painter.setPen(QColor(theme.DANGER))
            rect = QRectF(xs[i] - 45, y + r + 6, 90, 18)
            painter.drawText(rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, label)

        painter.end()


# =========================
# PEWARNA LOG
# =========================
class LogHighlighter(QSyntaxHighlighter):
    """Judul tahap, peringatan, error dan hasil diberi warna di konsol log."""

    RULES = [
        (re.compile(r"^=====.*=====\s*$"), "#e0915f", True),
        (re.compile(r"\[ERROR\]|Traceback|Error:|error:|failed", re.IGNORECASE), "#ef7f72", False),
        (re.compile(r"\[WARNING\]|warning", re.IGNORECASE), "#e5bb63", False),
        (re.compile(r"^(Result:|Main object:|Pipeline Finished|Gaussian pipeline finished)"), "#8fc7a8", True),
        (re.compile(r"^(Project folder:|Mode:)"), "#b9aa98", False),
    ]

    def __init__(self, document):
        super().__init__(document)
        self._formats = []
        for pattern, color, bold in self.RULES:
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            if bold:
                fmt.setFontWeight(QFont.Weight.Bold)
            self._formats.append((pattern, fmt))

    def highlightBlock(self, text):
        for pattern, fmt in self._formats:
            if pattern.search(text):
                self.setFormat(0, len(text), fmt)
                return
