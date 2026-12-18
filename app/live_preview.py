"""
Sisi GUI preview langsung: menampilkan PreviewUpdate dari pipeline di
SplatViewer tanpa membuat jendela tersendat.

  frames            mozaik frame sebagai latar viewer (sebelum ada 3D)
  sparse/gaussians  ply dimuat di thread latar; sudut kamera pengguna
                    dipertahankan antar-update

Update yang datang saat ply sebelumnya masih dimuat tidak antre satu per
satu: hanya yang terbaru yang dimuat berikutnya.
"""

import json
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QObject, QRect, QSize, Qt
from PyQt6.QtGui import QColor, QImage, QImageReader, QPainter


MOSAIC_COLUMNS = 4
MOSAIC_ROWS = 3
MOSAIC_TILE = QSize(320, 180)
MOSAIC_GAP = 6


def frame_mosaic(folder):
    """
    QImage berisi beberapa frame yang tersebar merata, atau None bila belum
    ada frame. Boleh dipanggil dari thread selain GUI (hanya memakai QImage).
    """

    frames = sorted(Path(folder).glob("frame_*.png"))
    if not frames:
        return None

    count = min(len(frames), MOSAIC_COLUMNS * MOSAIC_ROWS)
    picks = [frames[round(i * (len(frames) - 1) / max(count - 1, 1))] for i in range(count)]

    columns = min(MOSAIC_COLUMNS, count)
    rows = (count + columns - 1) // columns
    tile_w, tile_h = MOSAIC_TILE.width(), MOSAIC_TILE.height()

    mosaic = QImage(
        columns * tile_w + (columns - 1) * MOSAIC_GAP,
        rows * tile_h + (rows - 1) * MOSAIC_GAP,
        QImage.Format.Format_RGB32,
    )
    mosaic.fill(QColor("#120f0d"))

    painter = QPainter(mosaic)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    for index, path in enumerate(picks):
        reader = QImageReader(str(path))
        size = reader.size()
        if size.isValid():
            # potong tengah agar mengisi petak tanpa distorsi
            scaled = size.scaled(MOSAIC_TILE, Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            reader.setScaledSize(scaled)
        image = reader.read()
        if image.isNull():
            continue

        x = (index % columns) * (tile_w + MOSAIC_GAP)
        y = (index // columns) * (tile_h + MOSAIC_GAP)
        source = QRect(
            (image.width() - tile_w) // 2, (image.height() - tile_h) // 2, tile_w, tile_h
        )
        painter.drawImage(QRect(x, y, tile_w, tile_h), image, source)

    painter.end()
    return mosaic


class LivePreviewController(QObject):

    def __init__(self, viewer, log=lambda text: None, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.log = log
        self._failed_kinds = set()
        self._centers = None        # camera centres of the model on screen
        self.active = False
        self._pending = None
        self._loading = False

    def start(self):
        self.active = True
        self._pending = None
        self._failed_kinds.clear()
        self._centers = None
        self.viewer.clear("Memulai proses...\nPreview langsung akan muncul di sini, dari frame video hingga Gaussian akhir.")
        self.viewer.set_live_badge("Menyiapkan")

    def stop(self):
        """Berhenti menerima update; model terakhir tetap terlihat."""
        self.active = False
        self._pending = None
        self.viewer.stop_live()
        self.viewer.set_live_badge(None)

    def handle(self, update):

        if not self.active:
            return

        if update.kind == "frames":
            if not self.viewer.has_model():
                self.viewer.show_backdrop(update.extra.get("image"), f"{update.title}\n{update.detail}")
            self.viewer.set_live_badge(f"{update.title}  ·  {update.detail}")
            return

        self._pending = update
        self._load_next()

    def _load_next(self):

        if self._loading or self._pending is None:
            return

        update, self._pending = self._pending, None
        self._loading = True

        centers = _camera_centers(update.cameras_json)
        transform = _frame_change(self._centers, centers)

        self.viewer.load_ply_live(
            update.path,
            update.cameras_json,
            lambda ok, error, update=update, centers=centers: self._loaded(ok, error, update, centers),
            transform=transform,
        )

    def _loaded(self, ok, error, update, centers):

        self._loading = False

        if ok and centers:
            self._centers = centers

        if not ok and error != "cancelled" and update.kind not in self._failed_kinds:
            # once per kind, a broken snapshot repeats every few seconds
            self._failed_kinds.add(update.kind)
            self.log(f"[WARNING] Live preview could not load {update.path}: {error}")

        if ok and self.active:
            self.viewer.set_live_badge(f"{update.title}  ·  {update.detail}")

        if self.active:
            self._load_next()


# =========================
# KERANGKA KOORDINAT
# =========================
def _camera_centers(cameras_json):
    """{nama frame: posisi kamera} dari cameras.json, atau None."""
    try:
        with open(cameras_json, encoding="utf-8") as f:
            cameras = json.load(f)
        return {c["img_name"]: np.asarray(c["position"], dtype=np.float64) for c in cameras}
    except (OSError, TypeError, ValueError, KeyError):
        return None


def _frame_change(old, new):
    """
    Transformasi similaritas (skala, rotasi, translasi) dari kerangka model
    lama ke model baru, dihitung dari posisi kamera yang sama di keduanya
    (metode Umeyama). None bila tidak berubah, "reset" bila tidak bisa
    dihitung dan sudut pandang perlu dipilih ulang.
    """

    if not old or not new:
        return None if not old else "reset"

    names = sorted(set(old) & set(new))
    if len(names) < 3:
        return "reset"

    a = np.array([old[n] for n in names])
    b = np.array([new[n] for n in names])

    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    da, db = a - mean_a, b - mean_b
    variance = (da ** 2).sum() / len(names)
    if variance < 1e-12:
        return "reset"

    u, singular, vt = np.linalg.svd(db.T @ da / len(names))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt)) or 1.0
    rotation = u @ d @ vt
    scale = float(np.trace(np.diag(singular) @ d) / variance)
    translation = mean_b - scale * rotation @ mean_a

    if not np.isfinite(scale) or scale <= 0:
        return "reset"

    if abs(scale - 1) < 1e-6 and np.allclose(rotation, np.eye(3), atol=1e-6) \
            and np.allclose(translation, 0, atol=1e-6 * max(np.sqrt(variance), 1)):
        return None

    return scale, rotation, translation
