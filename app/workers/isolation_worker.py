import traceback

from PyQt6.QtCore import QThread, pyqtSignal

from core.object_isolation import ObjectIsolationError, isolate_main_object


class IsolationWorker(QThread):
    """Isolates the main object of an existing result without blocking the window."""

    log_signal = pyqtSignal(str)

    # success, message, object.ply path ("" on failure)
    finished_signal = pyqtSignal(bool, str, str)

    def __init__(self, ply_path):
        super().__init__()
        self.ply_path = ply_path

    def run(self):

        try:
            result = isolate_main_object(self.ply_path, log=self.log_signal.emit)

        except ObjectIsolationError as e:
            self.finished_signal.emit(False, str(e), "")

        except Exception as e:
            self.log_signal.emit(traceback.format_exc())
            self.finished_signal.emit(False, f"Unexpected error: {e}", "")

        else:
            self.finished_signal.emit(
                True,
                f"Main object: {result.kept:,} of {result.total:,} gaussians kept.",
                str(result.path),
            )
