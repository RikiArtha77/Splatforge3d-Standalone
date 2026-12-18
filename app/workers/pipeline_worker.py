import traceback

from PyQt6.QtCore import QThread, pyqtSignal

from core.pipeline import Pipeline
from services.process import PipelineCancelled, PipelineError


class PipelineWorker(QThread):

    # =========================
    # SIGNALS
    # =========================
    log_signal = pyqtSignal(str)

    progress_signal = pyqtSignal(int)

    status_signal = pyqtSignal(str)

    # core.live_preview.PreviewUpdate
    preview_signal = pyqtSignal(object)

    # success, message, ply path ("" on failure)
    finished_signal = pyqtSignal(bool, str, str)

    # =========================
    # INIT
    # =========================
    def __init__(
        self,
        video_path,
        fps,
        iterations,
        save_iterations,
        mode,
        resume_checkpoint=None,
        isolate_object=True,
        live_preview=False,
        folder_name=None,
        plan=None
    ):
        super().__init__()

        self.mode = mode
        self.video_path = video_path
        self.fps = fps
        self.iterations = iterations
        self.save_iterations = save_iterations
        self.resume_checkpoint = resume_checkpoint
        self.isolate_object = isolate_object
        self.live_preview = live_preview
        self.folder_name = folder_name
        self.plan = plan

        self.pipeline = Pipeline()

    def cancel(self):
        self.pipeline.cancel()

    def _preview(self, update):
        # runs on this thread: the frame mosaic is decoded here, not in the GUI
        if update.kind == "frames":
            from app.live_preview import frame_mosaic
            update.extra["image"] = frame_mosaic(update.path)
            if update.extra["image"] is None:
                return
        self.preview_signal.emit(update)

    # =========================
    # RUN
    # =========================
    def run(self):

        try:
            ply_path = self.pipeline.run(
                video_path=self.video_path,
                fps=self.fps,
                iterations=self.iterations,
                save_iterations=self.save_iterations,
                resume_checkpoint=self.resume_checkpoint,
                log_callback=self.log_signal.emit,
                progress_callback=self.progress_signal.emit,
                status_callback=self.status_signal.emit,
                mode=self.mode,
                isolate_object=self.isolate_object,
                preview_callback=self._preview if self.live_preview else None,
                folder_name=self.folder_name,
                plan=self.plan
            )

        except PipelineCancelled:
            self.finished_signal.emit(False, "Pipeline cancelled.", "")

        except PipelineError as e:
            self.finished_signal.emit(False, str(e), "")

        except Exception as e:
            self.log_signal.emit(traceback.format_exc())
            self.finished_signal.emit(False, f"Unexpected error: {e}", "")

        else:
            self.finished_signal.emit(True, "Gaussian pipeline finished.", str(ply_path))
