"""
Dialog pembaruan. Pengguna selalu punya pilihan: perbarui, nanti, atau lewati
versi ini. Tidak ada yang terpasang tanpa menekan "Perbarui Sekarang".
"""

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from app import theme
from app.workers.update_worker import UpdateDownloadWorker
from core.config import UPDATE_RELEASES_PAGE
from core.version import APP_VERSION
from services.update_service import can_self_install


def format_size(size):
    megabytes = size / (1024 * 1024)
    return f"{megabytes:.1f} MB" if megabytes < 1024 else f"{megabytes / 1024:.2f} GB"


class UpdateDialog(QDialog):

    def __init__(self, info, parent=None):
        super().__init__(parent)
        self.info = info
        self.worker = None
        self.installer_path = None   # terisi jika unduhan berhasil
        self.skip_version = False    # True jika pengguna memilih "Lewati"

        self.in_app = can_self_install() and info.patch_applies_to(APP_VERSION)

        self.setWindowTitle("Pembaruan Tersedia")
        self.setMinimumWidth(500)
        self.setStyleSheet(theme.DIALOG_STYLE)

        caption = QLabel("PEMBARUAN TERSEDIA")
        caption.setObjectName("dialogCaption")

        title = QLabel(f"SplatForge3D {info.version}")
        title.setObjectName("dialogTitle")

        detail = f"Versi Anda saat ini: {APP_VERSION}"
        if info.published:
            detail += f"\nDirilis: {info.published}"
        detail += "\n" + self._size_text()

        details = QLabel(detail)
        details.setObjectName("dialogDetail")
        details.setWordWrap(True)

        notes_caption = QLabel("YANG BARU")
        notes_caption.setObjectName("dialogCaption")

        notes = QPlainTextEdit(info.notes or "Tidak ada catatan rilis.")
        notes.setReadOnly(True)
        notes.setMaximumHeight(150)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.hide()

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.hide()

        update_text = "Perbarui Sekarang" if self.in_app else "Buka Halaman Unduhan"
        self.update_button = QPushButton(update_text)
        self.update_button.setDefault(True)
        self.update_button.clicked.connect(self._start)

        self.later_button = QPushButton("Nanti")
        self.later_button.setObjectName("flat")
        self.later_button.clicked.connect(self.reject)

        self.skip_button = QPushButton("Lewati Versi Ini")
        self.skip_button.setObjectName("flat")
        self.skip_button.clicked.connect(self._skip)

        self.cancel_button = QPushButton("Batalkan Unduhan")
        self.cancel_button.clicked.connect(self._cancel)
        self.cancel_button.hide()

        buttons = QHBoxLayout()
        buttons.addWidget(self.skip_button)
        buttons.addStretch()
        buttons.addWidget(self.later_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.update_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(8)
        layout.addWidget(caption)
        layout.addWidget(title)
        layout.addWidget(details)
        layout.addSpacing(8)
        layout.addWidget(notes_caption)
        layout.addWidget(notes)
        layout.addSpacing(6)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addLayout(buttons)

    def _size_text(self):
        if self.in_app:
            return f"Ukuran unduhan: {format_size(self.info.size)}"
        return "Versi ini perlu dipasang dari installer lengkap di halaman unduhan."

    def _skip(self):
        self.skip_version = True
        self.reject()

    # =========================
    # DOWNLOAD
    # =========================
    def _start(self):
        if not self.in_app:
            QDesktopServices.openUrl(QUrl(UPDATE_RELEASES_PAGE))
            self.reject()
            return

        self.update_button.hide()
        self.later_button.hide()
        self.skip_button.hide()
        self.cancel_button.show()
        self.progress.show()
        self.progress.setValue(0)
        self.status.show()
        self.status.setText("Mengunduh...")

        self.worker = UpdateDownloadWorker(self.info)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.start()

    def _on_progress(self, received, total):
        self.progress.setValue(int(received * 100 / total))
        self.status.setText(f"Mengunduh... {format_size(received)} dari {format_size(total)}")

    def _cancel(self):
        self.cancel_button.setEnabled(False)
        self.status.setText("Membatalkan...")
        self.worker.cancel()

    def _on_finished(self, success, result):
        self.worker.wait()
        self.worker = None

        if success:
            self.installer_path = result
            self.accept()
            return

        self.progress.hide()
        self.cancel_button.hide()
        self.cancel_button.setEnabled(True)
        self.update_button.show()
        self.later_button.show()
        self.skip_button.show()
        self.update_button.setText("Coba Lagi")
        self.status.setText(result or "Unduhan dibatalkan.")

        if result:
            QMessageBox.warning(self, "Unduhan Gagal", result)

    # =========================
    # TUTUP DIALOG SAAT MENGUNDUH
    # =========================
    def reject(self):
        if self.worker:
            self._cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker:
            self._cancel()
            event.ignore()
            return
        super().closeEvent(event)
