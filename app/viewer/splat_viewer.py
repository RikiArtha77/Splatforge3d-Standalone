import copy
import math
import threading
import time
from pathlib import Path
from typing import NamedTuple

from PyQt6.QtCore import Qt, QTimer, QPointF, QRectF, pyqtSignal
from PyQt6.QtGui import (
    QColor, QFont, QFontMetrics, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRegion,
)
from PyQt6.QtWidgets import QApplication, QWidget

from app.viewer.preview_quality import preview_quality_setting


# Frame time / budget within this band is left alone, so the resolution
# does not visibly pump up and down.
BUDGET_TOO_SLOW = 0.8
BUDGET_TOO_FAST = 1.25
# Doubling the detail costs far more than a small resolution step.
BUDGET_ROOM_FOR_DETAIL = 1.6
# Resolution falls at once but rises slowly: a cheap frame (object briefly
# out of view) says little about the next one.
MAX_PIXEL_GROWTH = 1.1

CONTROLS_HINT = "Kiri: putar  ·  Kanan: geser  ·  Scroll: zoom  ·  R: reset  ·  B: latar"


class _Job(NamedTuple):
    camera: object
    width: int
    height: int
    detail: float
    moving: bool
    generation: int


class _RenderWorker:
    """Renders one job at a time so the GUI thread never waits for a frame."""

    def __init__(self, render):
        self._render = render
        self._job = None
        self._stopping = False
        self._wake = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="SplatPreview", daemon=True)
        self._thread.start()

    def submit(self, job):
        with self._wake:
            self._job = job
            self._wake.notify()

    def stop(self):
        with self._wake:
            self._stopping = True
            self._wake.notify()
        self._thread.join(timeout=3)

    def _run(self):
        while True:
            with self._wake:
                while self._job is None and not self._stopping:
                    self._wake.wait()
                if self._stopping:
                    return
                job, self._job = self._job, None
            self._render(job)


class SplatViewer(QWidget):
    """
    Interactive Gaussian Splat preview.

    Left drag: orbit   Right / middle drag: pan   Wheel: zoom
    Double click / R: reset view   B: toggle background
    """

    message_signal = pyqtSignal(str)
    _frame_ready = pyqtSignal(object, object, float)
    _frame_failed = pyqtSignal(object, str)
    _live_loaded = pyqtSignal(int, str, object)     # token, error ("" = ok), callback

    def __init__(self, parent=None):
        super().__init__(parent)

        self.renderer = None
        self.camera = None
        self.image = None
        # first line is drawn as the title, the rest as the explanation
        self.placeholder = "Belum ada hasil 3D\nJalankan proses atau buka file .ply untuk melihatnya di sini."
        self._corner_radius = 0

        # live preview while the pipeline runs
        self._backdrop = None       # QImage behind the placeholder (video frames)
        self._live_badge = None     # "LIVE" label text, None = hidden
        self._live_token = 0        # bumped to drop live loads that are no longer wanted
        self._load_lock = threading.Lock()
        self._live_loaded.connect(self._on_live_loaded)

        self._last_mouse = None
        self._interacting = False
        self._moving_pixels = 0
        self._moving_detail = 1.0

        setting = preview_quality_setting()
        self._quality = setting.current
        setting.changed.connect(self._on_quality_changed)

        self._worker = None
        self._running = None     # the job the worker has, at most one
        self._dirty = False      # the view changed while a job was running
        self._generation = 0     # frames of a previously loaded model are dropped

        self._frame_ready.connect(self._on_frame)
        self._frame_failed.connect(self._on_failed)

        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(False)

        # full resolution frame once the user stops moving
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.timeout.connect(self._settle)

    # =========================
    # PUBLIC
    # =========================
    def _ensure_renderer(self):
        if self.renderer is None:
            from app.viewer.splat_renderer import SplatRenderer
            self.renderer = SplatRenderer()
            self._worker = _RenderWorker(self._render_job)
            QApplication.instance().aboutToQuit.connect(self._worker.stop)

    def has_model(self):
        return self.camera is not None

    def clear(self, placeholder):
        """Back to the placeholder (first line = title, rest = explanation)."""
        self._live_token += 1
        self.camera = None
        self.image = None
        self._backdrop = None
        self._generation += 1
        self.placeholder = placeholder
        self.update()

    def show_backdrop(self, image, placeholder):
        """Picture (e.g. extracted video frames) behind the placeholder text."""
        self._backdrop = image
        self.placeholder = placeholder
        self.update()

    def set_live_badge(self, text):
        self._live_badge = text
        self.update()

    def stop_live(self):
        """Live loads still in flight are dropped."""
        self._live_token += 1

    def load_ply_live(self, ply_path, cameras_json, done, transform=None):
        """
        Loads a pipeline snapshot on a background thread. The camera the user
        is looking through is kept; only the very first model picks a view.
        transform = (scale, rotation, translation) when the new model's
        coordinates moved relative to the shown one, "reset" to pick a fresh
        default view. done(ok, error) is called on the GUI thread.
        """

        self._ensure_renderer()
        token = self._live_token

        def work():
            error = ""
            with self._load_lock:
                if token != self._live_token:
                    error = "cancelled"
                else:
                    try:
                        self.renderer.load(ply_path, cameras_json)
                    except Exception as e:
                        error = str(e) or type(e).__name__
            self._live_loaded.emit(token, error, (done, transform))

        threading.Thread(target=work, name="SplatLiveLoad", daemon=True).start()

    def _on_live_loaded(self, token, error, callback):

        done, transform = callback

        ok = not error and token == self._live_token
        if token != self._live_token:
            error = "cancelled"

        if ok:
            if transform == "reset":
                self.camera = None
            elif transform is not None and self.camera is not None:
                self.camera.apply_similarity(*transform)

            if self.camera is None:
                self.camera = self.renderer.default_camera()
                self._reset_motion_quality()
                self._backdrop = None
            self.request_render()

        done(ok, error)

    def load_ply(self, ply_path):

        # a live snapshot still loading must not replace this model
        self._live_token += 1

        self.placeholder = "Memuat preview 3D...\nSebentar, Gaussian sedang dimuat."
        self.image = None
        self._backdrop = None
        self._generation += 1
        self.update()
        self.repaint()

        try:
            self._ensure_renderer()
            self.renderer.cancel()
            with self._load_lock:
                self.renderer.load(ply_path)
            self.camera = self.renderer.default_camera()
            self._reset_motion_quality()

        except Exception as e:
            self.camera = None
            self.placeholder = f"Preview 3D gagal dimuat\n{e}"
            self.update()
            raise

        self.message_signal.emit(
            f"Loaded {self.renderer.count:,} gaussians "
            f"({Path(ply_path).parent.name})"
        )
        self.request_render()

    def reset_view(self):
        if self.camera:
            self.camera.reset()
            self.request_render()

    def toggle_background(self):
        if self.renderer:
            white = self.renderer.background[0] < 0.5
            self.renderer.background = [1.0, 1.0, 1.0] if white else [0.0, 0.0, 0.0]
            self.request_render()

    def request_render(self):

        if not self.camera:
            return

        # Rendering only when the worker is free keeps input from piling up
        # and means each frame starts from the newest camera.
        if self._running is not None:
            self._dirty = True
            return

        area = max(self.width() * self.height(), 1)

        if self._interacting:
            pixels, detail = self._moving_pixels, self._moving_detail
        else:
            pixels, detail = self._profile().still_pixels or area, 1.0

        scale = math.sqrt(min(pixels, area) / area)

        self._running = _Job(
            camera=copy.copy(self.camera),
            width=max(int(self.width() * scale), 16),
            height=max(int(self.height() * scale), 16),
            detail=detail,
            moving=self._interacting,
            generation=self._generation,
        )
        self._worker.submit(self._running)

    # =========================
    # RENDERING
    # =========================
    def _render_job(self, job):
        # runs on the worker thread: only signals may touch the widget

        from app.viewer.splat_renderer import RenderCancelled

        start = time.perf_counter()

        try:
            pixels = self.renderer.render(job.camera, job.width, job.height, job.detail)
        except RenderCancelled:
            pixels = None
        except Exception as e:
            self._frame_failed.emit(job, str(e))
            return

        self._frame_ready.emit(job, pixels, time.perf_counter() - start)

    def _on_frame(self, job, pixels, seconds):

        self._running = None

        if pixels is not None and job.generation == self._generation:
            if job.moving:
                self._adapt_motion_quality(seconds)

            # QImage does not own the numpy buffer, keep a reference
            self._pixels = pixels
            self.image = QImage(pixels.data, job.width, job.height, job.width * 3, QImage.Format.Format_RGB888)
            self.update()

        if self._dirty:
            self._dirty = False
            self.request_render()

    def _on_failed(self, job, message):

        self._running = None
        self._dirty = False

        if job.generation == self._generation:
            self.camera = None
            self.placeholder = f"Render gagal\n{message}"
            self.update()

    def _adapt_motion_quality(self, seconds):
        """Steers resolution first, then Gaussian detail, toward the frame budget."""

        profile = self._profile()
        headroom = profile.frame_seconds / max(seconds, 1e-3)

        area = max(self.width() * self.height(), 1)
        ceiling = max(min(area, profile.max_pixels or area), profile.min_pixels)

        if headroom < BUDGET_TOO_SLOW:
            if self._moving_pixels > profile.min_pixels:
                self._moving_pixels = max(self._moving_pixels * headroom ** 0.7, profile.min_pixels)
            else:
                self._moving_detail = max(self._moving_detail / 2, profile.min_detail)

        elif headroom > BUDGET_TOO_FAST:
            if self._moving_detail < profile.start_detail:
                if headroom > BUDGET_ROOM_FOR_DETAIL:
                    self._moving_detail = min(self._moving_detail * 2, profile.start_detail)
            elif self._moving_pixels < ceiling:
                self._moving_pixels = min(self._moving_pixels * min(headroom ** 0.7, MAX_PIXEL_GROWTH), ceiling)
            elif self._moving_detail < 1.0 and headroom > BUDGET_ROOM_FOR_DETAIL:
                self._moving_detail = min(self._moving_detail * 2, 1.0)

    def _profile(self):
        return self._quality.profile(self.renderer.device)

    def _reset_motion_quality(self):
        profile = self._profile()
        self._moving_pixels = profile.start_pixels
        self._moving_detail = profile.start_detail

    def _on_quality_changed(self, quality):

        self._quality = quality

        if not self.camera:
            return

        self._reset_motion_quality()

        if self._running is not None and not self._running.moving:
            self.renderer.cancel()
        self.request_render()

    def _settle(self):
        self._interacting = False
        self.request_render()

    def _interaction(self):
        self._interacting = True
        if self._running is not None and not self._running.moving:
            self.renderer.cancel()
        self.request_render()
        self._settle_timer.start(200)

    def set_corner_radius(self, radius):
        """Rounds the corners (the parent frame draws the matching border)."""
        self._corner_radius = radius
        self._update_mask()

    def _update_mask(self):
        if not self._corner_radius:
            self.clearMask()
            return
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), self._corner_radius, self._corner_radius)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))

    def paintEvent(self, event):

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.image is not None and self.camera is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self.rect(), self.image)
            self._draw_controls_hint(painter)
        else:
            self._draw_placeholder(painter)

        if self._live_badge:
            self._draw_live_badge(painter)

        painter.end()

    def _draw_live_badge(self, painter):

        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 0.5, 7))
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()

        label = "LIVE"
        text = self._live_badge
        height = metrics.height() + 12
        label_width = metrics.horizontalAdvance(label)

        font.setBold(False)
        detail_metrics = QFontMetrics(font)
        available = max(self.width() - 28 - label_width - 54, 60)
        text = detail_metrics.elidedText(text, Qt.TextElideMode.ElideRight, int(available))
        width = 30 + label_width + 12 + detail_metrics.horizontalAdvance(text) + 14

        pill = QRectF(14, 14, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 16, 14, 190))
        painter.drawRoundedRect(pill, height / 2, height / 2)

        painter.setBrush(QColor("#e5534b"))
        painter.drawEllipse(QPointF(pill.left() + 15, pill.center().y()), 4, 4)

        painter.setPen(QColor("#ffffff"))
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QRectF(pill.left() + 26, pill.top(), label_width + 4, height),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#d8cdbf"))
        painter.drawText(QRectF(pill.left() + 26 + label_width + 10, pill.top(), width, height),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def _draw_placeholder(self, painter):

        rect = QRectF(self.rect())
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        gradient.setColorAt(0, QColor("#2c2420"))
        gradient.setColorAt(1, QColor("#120f0d"))
        painter.fillRect(rect, gradient)

        if self._backdrop is not None and not self._backdrop.isNull():
            # fit the picture, then dim it so the text stays readable
            size = self._backdrop.size().scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding
            )
            target = QRectF(
                rect.center().x() - size.width() / 2, rect.center().y() - size.height() / 2,
                size.width(), size.height(),
            )
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, self._backdrop)
            painter.fillRect(rect, QColor(18, 14, 12, 165))

        cx, cy = rect.center().x(), rect.center().y() - 34

        # cube emblem in a soft ring
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(165, 83, 47, 45))
        painter.drawEllipse(QPointF(cx, cy), 46, 46)
        painter.setBrush(QColor(165, 83, 47, 70))
        painter.drawEllipse(QPointF(cx, cy), 33, 33)

        pen = QPen(QColor("#e9b897"), 2.2)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        k = 0.85
        hexagon = [(0, -16), (14, -8), (14, 8), (0, 16), (-14, 8), (-14, -8)]
        points = [QPointF(cx + x * k, cy + y * k) for x, y in hexagon]
        for i in range(6):
            painter.drawLine(points[i], points[(i + 1) % 6])
        middle = QPointF(cx, cy)
        painter.drawLine(points[5], middle)
        painter.drawLine(points[1], middle)
        painter.drawLine(middle, points[3])

        title, _, detail = self.placeholder.partition("\n")

        font = QFont(self.font())
        font.setPointSizeF(font.pointSizeF() + 3)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#f1e7dc"))
        painter.drawText(QRectF(rect.left() + 20, cy + 58, rect.width() - 40, 30),
                         Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, title)

        font.setBold(False)
        font.setPointSizeF(font.pointSizeF() - 3)
        painter.setFont(font)
        painter.setPen(QColor("#a39584"))
        painter.drawText(QRectF(rect.left() + 40, cy + 90, rect.width() - 80, 80),
                         Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                         detail)

    def _draw_controls_hint(self, painter):

        if self.width() < 520:
            return

        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        painter.setFont(font)

        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(CONTROLS_HINT) + 24
        height = metrics.height() + 12
        pill = QRectF(14, self.height() - height - 14, width, height)

        light = self.renderer is not None and self.renderer.background[0] > 0.5
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 170) if light else QColor(20, 16, 14, 150))
        painter.drawRoundedRect(pill, height / 2, height / 2)
        painter.setPen(QColor("#4a3f36") if light else QColor("#d8cdbf"))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, CONTROLS_HINT)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_mask()
        self._interaction()

    # =========================
    # INPUT
    # =========================
    def mousePressEvent(self, event):
        self._last_mouse = event.position()
        self.setFocus()

    def mouseReleaseEvent(self, event):
        self._last_mouse = None

    def mouseMoveEvent(self, event):

        if not self.camera or self._last_mouse is None:
            return

        position = event.position()
        delta = position - self._last_mouse
        self._last_mouse = QPointF(position)

        buttons = event.buttons()

        if buttons & Qt.MouseButton.LeftButton:
            self.camera.orbit(-delta.x() * 0.008, delta.y() * 0.008)
        elif buttons & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            self.camera.pan(delta.x() / self.height(), delta.y() / self.height())
        else:
            return

        self._interaction()

    def wheelEvent(self, event):
        if not self.camera:
            return
        steps = event.angleDelta().y() / 120
        self.camera.zoom(0.88 ** steps)
        self._interaction()

    def mouseDoubleClickEvent(self, event):
        self.reset_view()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_R:
            self.reset_view()
        elif key == Qt.Key.Key_B:
            self.toggle_background()
        else:
            super().keyPressEvent(event)
