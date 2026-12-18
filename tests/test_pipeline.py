from pathlib import Path

import pytest

import core.pipeline as pipeline_module
from core import progress
from core.compute import MODES, NORMAL, SLOW
from core.live_preview import PREVIEW_DIR_NAME
from core.object_isolation import IsolationResult, ObjectIsolationError
from core.pipeline import Pipeline, Reporter
from core.project import Project, find_latest_ply, sanitize_folder_name
from services.process import PipelineCancelled, PipelineError
from tests.conftest import FakeReport


# =========================================================
# Reporter
# =========================================================

class Collector:
    """Callback GUI palsu: menyimpan setiap nilai yang dikirim."""

    def __init__(self):
        self.items = []

    def __call__(self, value):
        self.items.append(value)


@pytest.fixture
def callbacks():
    return Collector(), Collector(), Collector()


class TestReporter:

    def test_log_goes_to_callback_and_file(self, tmp_path, callbacks):
        logs, progress_values, statuses = callbacks
        reporter = Reporter(logs, progress_values, statuses)
        log_file = tmp_path / "pipeline.log"

        reporter.open_log_file(log_file)
        reporter.log("halo")
        reporter.close()
        reporter.close()   # aman dipanggil dua kali

        assert logs.items == ["halo"]
        assert log_file.read_text(encoding="utf-8").strip().endswith("] halo")

    def test_stage_accepts_tuple_or_two_numbers(self, callbacks):
        logs, progress_values, statuses = callbacks
        reporter = Reporter(logs, progress_values, statuses)

        reporter.stage("Tahap A", (10, 20))
        reporter.stage("Tahap B", 30, 50)

        assert progress_values.items == [10, 30]
        assert statuses.items == ["Tahap A", "Tahap B"]
        assert "===== Tahap B =====" in logs.items

    @pytest.mark.parametrize("value, expected", [
        (0.0, 20), (0.5, 30), (1.0, 40), (-1.0, 20), (2.0, 40),
    ])
    def test_fraction_maps_into_stage_slice(self, callbacks, value, expected):
        logs, progress_values, statuses = callbacks
        reporter = Reporter(logs, progress_values, statuses)
        reporter.stage("Tahap", 20, 40)

        reporter.fraction(value)

        assert progress_values.items[-1] == expected

    def test_preview_only_with_callback(self, callbacks):
        logs, progress_values, statuses = callbacks

        without = Reporter(logs, progress_values, statuses)
        without.preview("update")       # tidak error
        assert not without.live_preview

        previews = Collector()
        with_preview = Reporter(logs, progress_values, statuses, previews)
        with_preview.preview("update")
        with_preview.preview(None)
        assert with_preview.live_preview
        assert previews.items == ["update"]


# =========================================================
# core/progress.py
# =========================================================

class TestStagePlan:

    @pytest.mark.parametrize("mode_key", [NORMAL, SLOW])
    @pytest.mark.parametrize("iterations", [100, 3000, 30000])
    @pytest.mark.parametrize("isolate", [True, False])
    def test_plan_covers_0_to_100(self, mode_key, iterations, isolate):
        plan = progress.stage_plan(MODES[mode_key], iterations, isolate)
        ranges = list(plan.values())

        assert ranges[0][0] == 0
        assert ranges[-1][1] == 100
        for (_, end), (start, _) in zip(ranges, ranges[1:]):
            assert end == start                 # tahap bersambung
        for start, end in ranges:
            assert end - start >= 1             # minimal 1%
        assert (progress.OBJECT in plan) == isolate

    def test_training_dominates_long_runs(self):
        plan = progress.stage_plan(MODES[NORMAL], 30000)
        start, end = plan[progress.TRAINING]
        assert end - start > 50

    def test_tracker_stages(self):
        plan = progress.stage_plan(MODES[NORMAL], 5000)
        labels = [stage[0] for stage in progress.tracker_stages(plan)]
        assert labels == ["Frame", "COLMAP", "Training", "Objek"]

        plan = progress.stage_plan(MODES[NORMAL], 5000, isolate_object=False)
        assert len(progress.tracker_stages(plan)) == 3


# =========================================================
# core/project.py
# =========================================================

class TestProject:

    @pytest.mark.parametrize("raw, expected", [
        ("Arca Ganesha", "Arca_Ganesha"),
        ("  a//b??c  ", "a_b_c"),
        ("con", "con_"),
        ("", ""),
        (None, ""),
        ("x" * 100, "x" * 60),
    ])
    def test_sanitize_folder_name(self, raw, expected):
        assert sanitize_folder_name(raw) == expected

    def test_create_makes_layout(self, projects_dir):
        project = Project.create("rekaman.mp4", "Arca Uji")

        assert project.root == projects_dir / "Arca_Uji"
        assert project.input_dir.is_dir()
        assert project.distorted_sparse_dir.is_dir()
        assert project.output_dir.is_dir()

    def test_create_never_overwrites(self, projects_dir):
        first = Project.create("a.mp4", "sama")
        second = Project.create("a.mp4", "sama")

        assert second.root == projects_dir / "sama_2"
        assert first.root != second.root

    def test_create_without_name_uses_video(self, projects_dir):
        project = Project.create("C:/video/Candi Prambanan.mp4")
        assert project.root.name.startswith("Candi_Prambanan_")

    def test_find_latest_ply(self, tmp_path):
        assert find_latest_ply(tmp_path) is None

        for name in ("iteration_500", "iteration_3000", "iteration_1000", "iteration_x"):
            ply = tmp_path / "point_cloud" / name / "point_cloud.ply"
            ply.parent.mkdir(parents=True)
            ply.write_bytes(b"ply")

        assert find_latest_ply(tmp_path).parent.name == "iteration_3000"


# =========================================================
# Pipeline.run
# =========================================================

class FakeServices:
    """Mengganti FFmpeg, COLMAP dan training dengan fungsi cepat."""

    def __init__(self, pipeline, fail_at=None, error=None):
        self.order = []
        self.fail_at = fail_at
        self.error = error or PipelineError("gagal")

        pipeline.ffmpeg.extract_frames = self.extract_frames
        pipeline.colmap.run_colmap = self.run_colmap
        pipeline.gaussian.train = self.train

    def _step(self, name):
        self.order.append(name)
        if self.fail_at == name:
            raise self.error

    def extract_frames(self, video_path, output_dir, report, fps, max_frame_size):
        self._step("ffmpeg")
        return 12

    def run_colmap(self, project, num_frames, report, mode, plan):
        self._step("colmap")
        return num_frames

    def train(self, project, report, mode, iterations, save_iterations, resume_checkpoint):
        self._step("train")
        ply = project.output_dir / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
        ply.parent.mkdir(parents=True)
        ply.write_bytes(b"ply")
        return ply


@pytest.fixture
def isolation_ok(monkeypatch):
    def fake_isolate(ply_path, log):
        path = Path(ply_path).with_name("object.ply")
        path.write_bytes(b"object")
        return IsolationResult(path, kept=800, total=1000, center=None, up=None,
                               radius=1.0, used_ground_plane=True)

    monkeypatch.setattr(pipeline_module, "isolate_main_object", fake_isolate)


def run_pipeline(pipeline, callbacks, **options):
    logs, progress_values, statuses = callbacks
    arguments = dict(
        video_path="rekaman.mp4",
        fps=2,
        iterations=3000,
        save_iterations=1000,
        resume_checkpoint=None,
        log_callback=logs,
        progress_callback=progress_values,
        status_callback=statuses,
        folder_name="uji_pipeline",
    )
    arguments.update(options)
    return pipeline.run(**arguments)


class TestPipelineRun:

    def test_success_returns_object_ply(self, projects_dir, callbacks, isolation_ok):
        pipeline = Pipeline()
        services = FakeServices(pipeline)
        logs, progress_values, statuses = callbacks

        result = run_pipeline(pipeline, callbacks)

        assert result.name == "object.ply"
        assert services.order == ["ffmpeg", "colmap", "train"]
        assert progress_values.items[-1] == 100
        assert statuses.items[-1] == "Done"
        assert any("Main object: 800 of 1,000" in line for line in logs.items)

        log_text = pipeline.project.log_path.read_text(encoding="utf-8")
        assert "Result:" in log_text

    def test_without_isolation_returns_point_cloud(self, projects_dir, callbacks):
        pipeline = Pipeline()
        FakeServices(pipeline)

        result = run_pipeline(pipeline, callbacks, isolate_object=False)

        assert result.name == "point_cloud.ply"

    def test_isolation_failure_keeps_full_scene(self, projects_dir, callbacks, monkeypatch):
        def failing_isolate(ply_path, log):
            raise ObjectIsolationError("kamera terlalu sedikit")

        monkeypatch.setattr(pipeline_module, "isolate_main_object", failing_isolate)
        pipeline = Pipeline()
        FakeServices(pipeline)
        logs = callbacks[0]

        result = run_pipeline(pipeline, callbacks)

        assert result.name == "point_cloud.ply"
        assert any("[WARNING] Main object could not be isolated" in line for line in logs.items)

    def test_live_preview_sends_frames_and_cleans_up(self, projects_dir, callbacks, isolation_ok):
        pipeline = Pipeline()
        FakeServices(pipeline)
        previews = Collector()

        run_pipeline(pipeline, callbacks, preview_callback=previews)

        assert previews.items[0].kind == "frames"
        assert previews.items[0].detail == "12 frame diekstrak"
        assert not (pipeline.project.root / PREVIEW_DIR_NAME).exists()

    def test_error_is_logged_and_raised(self, projects_dir, callbacks):
        pipeline = Pipeline()
        services = FakeServices(pipeline, fail_at="colmap")
        logs = callbacks[0]

        with pytest.raises(PipelineError):
            run_pipeline(pipeline, callbacks)

        assert services.order == ["ffmpeg", "colmap"]
        assert "[ERROR] gagal" in logs.items
        assert "[ERROR] gagal" in pipeline.project.log_path.read_text(encoding="utf-8")

    def test_cancel_is_logged_and_raised(self, projects_dir, callbacks):
        pipeline = Pipeline()
        FakeServices(pipeline, fail_at="train", error=PipelineCancelled())
        logs = callbacks[0]

        with pytest.raises(PipelineCancelled):
            run_pipeline(pipeline, callbacks)

        assert "Pipeline cancelled by user" in logs.items

    def test_cancel_reaches_runner(self):
        pipeline = Pipeline()
        pipeline.cancel()
        assert pipeline.runner.cancelled


def test_isolate_object_static_helper(tmp_path, isolation_ok):
    ply = tmp_path / "point_cloud.ply"
    ply.write_bytes(b"ply")
    report = FakeReport()

    assert Pipeline.isolate_object(ply, report) == tmp_path / "object.ply"
    assert report.logged("Main object")
