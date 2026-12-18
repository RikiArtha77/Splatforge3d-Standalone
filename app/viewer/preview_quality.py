"""
Quality modes of the 3D preview, shared by every viewer and remembered
between sessions. All the numbers to tune are in QUALITIES below.
"""

from typing import NamedTuple, Optional

from PyQt6.QtCore import QObject, QSettings, Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget

from core.config import APP_NAME


SETTINGS_KEY = "preview/quality"

SMOOTH = "smooth"
BALANCED = "balanced"
HIGH = "high"


class QualityProfile(NamedTuple):
    # while the camera moves
    frame_seconds: float            # time one frame may take
    min_pixels: int
    start_pixels: int
    max_pixels: Optional[int]       # None = up to the full widget
    start_detail: float             # fraction of the Gaussians drawn
    min_detail: float
    # once it stops
    still_pixels: Optional[int]     # None = the full widget


class PreviewQuality(NamedTuple):
    key: str
    label: str
    tooltip: str
    gpu: QualityProfile
    cpu: QualityProfile

    def profile(self, device):
        return self.cpu if device == "cpu" else self.gpu


QUALITIES = {
    SMOOTH: PreviewQuality(
        key=SMOOTH,
        label="Lancar",
        tooltip="Gerakan paling halus. Gambar lebih buram, cocok untuk laptop tanpa VGA.",
        gpu=QualityProfile(1 / 40, 60_000, 150_000, 400_000, 0.25, 0.12, 800_000),
        cpu=QualityProfile(1 / 15, 12_000, 20_000, 30_000, 0.25, 0.12, 150_000),
    ),
    BALANCED: PreviewQuality(
        key=BALANCED,
        label="Seimbang",
        tooltip="Gerakan lancar, dan gambar kembali tajam begitu kamera berhenti.",
        gpu=QualityProfile(1 / 30, 120_000, 400_000, None, 0.5, 0.25, None),
        cpu=QualityProfile(1 / 10, 20_000, 40_000, 50_000, 0.5, 0.25, 300_000),
    ),
    HIGH: PreviewQuality(
        key=HIGH,
        label="Kualitas Tinggi",
        tooltip="Gambar paling tajam, juga saat digerakkan. Gerakan bisa terasa berat.",
        gpu=QualityProfile(1 / 15, 400_000, 800_000, None, 1.0, 0.5, None),
        cpu=QualityProfile(1 / 5, 50_000, 80_000, 150_000, 1.0, 0.5, 800_000),
    ),
}

DEFAULT_QUALITY = BALANCED


class _QualitySetting(QObject):

    changed = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self._settings = QSettings(APP_NAME, APP_NAME)
        saved = self._settings.value(SETTINGS_KEY, DEFAULT_QUALITY, type=str)
        self.current = QUALITIES.get(saved, QUALITIES[DEFAULT_QUALITY])

    def select(self, key):
        quality = QUALITIES[key]
        if quality is self.current:
            return
        self.current = quality
        self._settings.setValue(SETTINGS_KEY, key)
        self.changed.emit(quality)


_setting = None


def preview_quality_setting():
    global _setting
    if _setting is None:
        _setting = _QualitySetting()
    return _setting


class PreviewQualitySelector(QWidget):
    """Label + drop-down; every selector in the app shows the same choice."""

    def __init__(self, parent=None, arrow_color=None):
        super().__init__(parent)

        setting = preview_quality_setting()

        if arrow_color:
            # pages whose style sheet takes away the native drop-down arrow
            from app.widgets import ArrowComboBox
            self.combo = ArrowComboBox(arrow_color)
        else:
            self.combo = QComboBox()
        for index, quality in enumerate(QUALITIES.values()):
            self.combo.addItem(quality.label, quality.key)
            self.combo.setItemData(index, quality.tooltip, Qt.ItemDataRole.ToolTipRole)

        self._show(setting.current)
        self.combo.activated.connect(lambda index: setting.select(self.combo.itemData(index)))
        setting.changed.connect(self._show)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.label = QLabel("Kualitas preview")
        layout.addWidget(self.label)
        layout.addWidget(self.combo)

    def _show(self, quality):
        self.combo.setCurrentIndex(self.combo.findData(quality.key))
        self.combo.setToolTip(quality.tooltip)
