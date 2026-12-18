"""
Dialog Info Sistem: hasil deteksi perangkat dan fitur yang bisa dipakai.

Muncul otomatis saat aplikasi pertama kali dibuka dan setiap kali perangkat
berubah (misalnya driver NVIDIA baru dipasang). Bisa dibuka lagi dari tombol
"Info Sistem" di bilah navigasi.
"""

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app import theme
from app.widgets import make_icon
from core.compute import QUALITY_PRESETS


# Daftar fitur digulir bila layar pendek; dialog dibuka setinggi isinya bila muat
SCROLL_MIN_HEIGHT = 220
DIALOG_WIDTH = 580

DIALOG_EXTRA_STYLE = f"""
QFrame#systemBadge {{ border-radius: 10px; }}
QFrame#systemBadge[ok="true"] {{ background: #e3eee8; border: 1px solid #c4d9cd; }}
QFrame#systemBadge[ok="false"] {{ background: #f6e3c8; border: 1px solid #ead2b0; }}
QFrame#systemBadge QLabel {{ background: transparent; }}
QLabel#badgeText[ok="true"] {{ color: #2f5446; font-weight: 600; }}
QLabel#badgeText[ok="false"] {{ color: #5a3a14; font-weight: 600; }}
QFrame#systemCard {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER}; border-radius: 10px; }}
QLabel#hardwareKey {{ color: {theme.MUTED}; }}
QLabel#hardwareValue {{ color: {theme.TEXT}; font-weight: 600; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
"""


def _caption(text):
    label = QLabel(text)
    label.setObjectName("dialogCaption")
    return label


def _item_row(icon_name, color, text):
    row = QHBoxLayout()
    row.setSpacing(8)

    icon = QLabel()
    icon.setPixmap(make_icon(icon_name, color, 16).pixmap(QSize(16, 16)))
    icon.setFixedWidth(18)
    icon.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

    label = QLabel(text)
    label.setWordWrap(True)

    row.addWidget(icon)
    row.addWidget(label, stretch=1)
    return row


class SystemInfoDialog(QDialog):

    def __init__(self, report, first_run=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Info Sistem")
        self.setMinimumWidth(DIALOG_WIDTH)
        self.setStyleSheet(theme.DIALOG_STYLE + DIALOG_EXTRA_STYLE)

        ok = "true" if report.normal else "false"

        caption = _caption("SELAMAT DATANG · DETEKSI PERANGKAT" if first_run else "INFO SISTEM")

        title = QLabel(report.title)
        title.setObjectName("dialogTitle")
        title.setWordWrap(True)

        # ---- ringkasan berwarna
        badge = QFrame()
        badge.setObjectName("systemBadge")
        badge.setProperty("ok", ok)
        badge_layout = QHBoxLayout(badge)
        badge_layout.setContentsMargins(12, 10, 12, 10)
        badge_layout.setSpacing(10)

        badge_icon = QLabel()
        icon_color = theme.SUCCESS if report.normal else "#5a3a14"
        badge_icon.setPixmap(make_icon("check" if report.normal else "info", icon_color, 20)
                             .pixmap(QSize(20, 20)))
        badge_icon.setAlignment(Qt.AlignmentFlag.AlignTop)

        badge_text = QLabel(report.summary)
        badge_text.setObjectName("badgeText")
        badge_text.setProperty("ok", ok)
        badge_text.setWordWrap(True)

        badge_layout.addWidget(badge_icon)
        badge_layout.addWidget(badge_text, stretch=1)

        # ---- perangkat
        hardware = QFrame()
        hardware.setObjectName("systemCard")
        grid = QGridLayout(hardware)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        for row, (key, value) in enumerate(report.hardware):
            key_label = QLabel(key)
            key_label.setObjectName("hardwareKey")
            value_label = QLabel(value)
            value_label.setObjectName("hardwareValue")
            value_label.setWordWrap(True)
            value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(key_label, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(value_label, row, 1)
        grid.setColumnStretch(1, 1)

        # ---- daftar fitur dan saran (bisa digulir pada layar kecil)
        content = QWidget()
        sections = QVBoxLayout(content)
        sections.setContentsMargins(0, 0, 0, 0)
        sections.setSpacing(6)

        sections.addWidget(_caption("FITUR YANG BISA DIPAKAI"))
        for text in report.available:
            sections.addLayout(_item_row("check", theme.SUCCESS, text))

        if report.limited:
            sections.addSpacing(8)
            sections.addWidget(_caption("DIBATASI PADA MODE CPU"))
            for text in report.limited:
                sections.addLayout(_item_row("info", theme.WARNING, text))

        preset = QUALITY_PRESETS[report.recommended_quality]
        preset_name = preset.label.split(" (")[0]   # "Seimbang (disarankan)" -> "Seimbang"
        advice = (f"Preset kualitas yang disarankan untuk perangkat ini: {preset_name}.",
                  *report.advice)
        sections.addSpacing(8)
        sections.addWidget(_caption("SARAN"))
        for text in advice:
            sections.addLayout(_item_row("sliders", theme.ACCENT, text))
        sections.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        scroll.setMinimumHeight(SCROLL_MIN_HEIGHT)

        footer = QLabel("Info ini bisa dibuka lagi kapan saja lewat tombol Info Sistem.")
        footer.setObjectName("dialogDetail")
        footer.setWordWrap(True)

        close_button = QPushButton("Mulai" if first_run else "Tutup")
        close_button.setDefault(True)
        close_button.clicked.connect(self.accept)

        buttons = QHBoxLayout()
        buttons.addWidget(footer, stretch=1)
        buttons.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(8)
        layout.addWidget(caption)
        layout.addWidget(title)
        layout.addWidget(badge)
        layout.addWidget(hardware)
        layout.addSpacing(6)
        layout.addWidget(scroll, stretch=1)
        layout.addSpacing(4)
        layout.addLayout(buttons)

        # Tinggi awal: seluruh isi tampil tanpa gulir, dibatasi tinggi layar
        content_height = sections.totalHeightForWidth(DIALOG_WIDTH - 48)
        wanted = self.sizeHint().height() - scroll.sizeHint().height() + content_height + 4
        screen = parent.screen() if parent is not None else self.screen()
        limit = int(screen.availableGeometry().height() * 0.88) if screen else wanted
        self.resize(DIALOG_WIDTH, min(wanted, limit))
