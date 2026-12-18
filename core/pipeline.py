import shutil
from datetime import datetime

from core.compute import MODES, NORMAL
from core.live_preview import PREVIEW_DIR_NAME, PreviewUpdate, format_count
from core.object_isolation import ObjectIsolationError, isolate_main_object
from core.project import Project
from core import progress
from core.progress import stage_plan
from services.process import ProcessRunner, PipelineCancelled
from services.ffmpeg_service import FFmpegService
from services.colmap_service import ColmapService
from services.gs_service import GaussianService


class Reporter:
    """
    Forwards log / status / progress to the UI and keeps a log file.
    Each stage owns a slice of the 0-100 progress bar.
    """

    def __init__(self, log_callback, progress_callback, status_callback, preview_callback=None):
        self._log_callback = log_callback
        self._progress_callback = progress_callback
        self._status_callback = status_callback
        self._preview_callback = preview_callback
        self._log_file = None
        self._start = 0
        self._end = 100

    def open_log_file(self, path):
        self._log_file = open(path, "a", encoding="utf-8")

    def close(self):
        if self._log_file:
            self._log_file.close()
            self._log_file = None

    def log(self, text):
        if self._log_file:
            stamp = datetime.now().strftime("%H:%M:%S")
            self._log_file.write(f"[{stamp}] {text}\n")
            self._log_file.flush()
        self._log_callback(text)

    def status(self, text):
        self._status_callback(text)

    def stage(self, name, start, end=None):
        # stage(name, (start, end)) as well as stage(name, start, end)
        if end is None:
            start, end = start
        self._start, self._end = start, end
        self.log(f"===== {name} =====")
        self.status(name)
        self._progress_callback(start)

    @property
    def live_preview(self):
        return self._preview_callback is not None

    def preview(self, update):
        """Sends a PreviewUpdate to the GUI when live preview is on."""
        if self._preview_callback is not None and update is not None:
            self._preview_callback(update)

    def fraction(self, value):
        value = min(max(value, 0.0), 1.0)
        self._progress_callback(int(self._start + (self._end - self._start) * value))


class Pipeline:

    def __init__(self):
        self.runner = ProcessRunner()
        self.ffmpeg = FFmpegService(self.runner)
        self.colmap = ColmapService(self.runner)
        self.gaussian = GaussianService(self.runner)
        self.project = None

    def cancel(self):
        self.runner.cancel()

    def run(
        self,
        video_path,
        fps,
        iterations,
        save_iterations,
        resume_checkpoint,
        log_callback,
        progress_callback,
        status_callback=lambda text: None,
        mode=MODES[NORMAL],
        isolate_object=True,
        preview_callback=None,
        folder_name=None,
        plan=None
    ):
        """
        Returns the path of the result: object.ply (main object only) when
        isolate_object is set and the object could be separated, otherwise
        the trained point_cloud.ply.

        preview_callback (optional) receives PreviewUpdate objects while the
        pipeline runs: extracted frames, the growing COLMAP point cloud and
        Gaussian snapshots during training.

        folder_name (optional) names the project folder under projects/.

        plan (optional) is core.progress.stage_plan(); by default it is
        computed from mode, iterations and isolate_object.
        """

        if plan is None:
            plan = stage_plan(mode, iterations, isolate_object)

        report = Reporter(log_callback, progress_callback, status_callback, preview_callback)

        self.project = Project.create(video_path, folder_name)
        report.open_log_file(self.project.log_path)

        try:
            report.log(f"Project folder: {self.project.root}")
            report.log(f"Mode: {mode.label}")
            report.log(
                f"Training: {iterations} iterations, images up to "
                f"{mode.max_train_image_side or 'full'} px"
            )

            # =========================
            # FFMPEG
            # =========================
            report.stage("FFmpeg: extracting frames", plan[progress.FRAMES])

            num_frames = self.ffmpeg.extract_frames(
                video_path,
                self.project.input_dir,
                report,
                fps,
                mode.max_frame_size
            )

            report.preview(PreviewUpdate(
                kind="frames",
                title="Frame video",
                detail=f"{format_count(num_frames)} frame diekstrak",
                path=self.project.input_dir,
            ))

            # =========================
            # COLMAP
            # =========================
            self.colmap.run_colmap(self.project, num_frames, report, mode, plan)

            # =========================
            # GAUSSIAN
            # =========================
            report.stage("Gaussian Splatting: training", plan[progress.TRAINING])

            ply_path = self.gaussian.train(
                self.project,
                report,
                mode,
                iterations,
                save_iterations,
                resume_checkpoint
            )

            # =========================
            # MAIN OBJECT
            # =========================
            if isolate_object:
                report.stage("Isolating main object", plan[progress.OBJECT])
                ply_path = self.isolate_object(ply_path, report)

            if report.live_preview:
                # files the viewer still holds open stay behind, that is harmless
                shutil.rmtree(self.project.root / PREVIEW_DIR_NAME, ignore_errors=True)

            progress_callback(100)
            report.status("Done")
            report.log(f"Result: {ply_path}")

            return ply_path

        except PipelineCancelled:
            report.log("Pipeline cancelled by user")
            raise

        except Exception as e:
            report.log(f"[ERROR] {e}")
            raise

        finally:
            report.close()

    @staticmethod
    def isolate_object(ply_path, report):
        """object.ply next to ply_path, or ply_path itself if that fails."""

        try:
            result = isolate_main_object(ply_path, log=report.log)

        except ObjectIsolationError as e:
            report.log(f"[WARNING] Main object could not be isolated, keeping the full scene: {e}")
            return ply_path

        report.log(
            f"Main object: {result.kept:,} of {result.total:,} gaussians kept "
            f"-> {result.path}"
        )
        return result.path
