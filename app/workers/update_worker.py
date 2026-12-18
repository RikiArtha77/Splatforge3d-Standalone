"""
Thread latar untuk jaringan update, supaya jendela tidak macet saat
memeriksa atau mengunduh.
"""

from PyQt6.QtCore import QThread, pyqtSignal

from services.update_service import (
    UpdateCancelled,
    UpdateError,
    check_for_update,
    download_update,
)


class UpdateCheckWorker(QThread):

    # (UpdateInfo atau None, pesan error atau "")
    result_signal = pyqtSignal(object, str)

    def run(self):
        try:
            self.result_signal.emit(check_for_update(), "")
        except UpdateError as e:
            self.result_signal.emit(None, str(e))


class UpdateDownloadWorker(QThread):

    # (byte selesai, total byte). Sinyal int dibatasi 32-bit, object tidak.
    progress_signal = pyqtSignal(object, object)

    # (berhasil, path installer atau pesan error; "" berarti dibatalkan)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, info):
        super().__init__()
        self.info = info
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            path = download_update(
                self.info,
                self.progress_signal.emit,
                lambda: self._cancelled,
            )
            self.finished_signal.emit(True, str(path))
        except UpdateCancelled:
            self.finished_signal.emit(False, "")
        except UpdateError as e:
            self.finished_signal.emit(False, str(e))
