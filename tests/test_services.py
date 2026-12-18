import struct
import sys

import numpy as np
import pytest

import services.colmap_service as colmap_module
import services.ffmpeg_service as ffmpeg_module
import services.gs_service as gs_module
from core.compute import MODES, NORMAL, SLOW
from core.config import MIN_FRAMES
from services.colmap_service import ColmapService
from services.ffmpeg_service import (
    FFmpegService,
    long_side_scale,
    oversample_factor,
    pick_sharpest,
    sharpness_scores,
)
from services.gs_service import GaussianService
from services.process import PipelineCancelled, PipelineError, ProcessRunner
from tests.conftest import FakeReport, FakeRunner


# =========================================================
# services/process.py
# =========================================================

class TestPipelineError:

    def test_message_without_details(self):
        assert str(PipelineError("gagal")) == "gagal"

    def test_message_with_details(self):
        error = PipelineError("gagal", ["baris 1", "baris 2"])
        assert "Last output:" in str(error)
        assert "baris 2" in str(error)
        assert error.details == ["baris 1", "baris 2"]


class TestProcessRunner:
    """Memakai interpreter Python sendiri sebagai 'alat eksternal'."""

    def test_streams_output_lines(self):
        runner = ProcessRunner()
        command = [sys.executable, "-c", "print('satu'); print(''); print('dua')"]
        assert list(runner.run(command, "python")) == ["satu", "dua"]

    def test_non_zero_exit_raises_with_tail(self):
        runner = ProcessRunner()
        command = [sys.executable, "-c", "print('pesan error'); raise SystemExit(3)"]

        with pytest.raises(PipelineError) as info:
            list(runner.run(command, "python"))

        assert "exit code 3" in str(info.value)
        assert "pesan error" in info.value.details

    def test_missing_program_raises(self, tmp_path):
        runner = ProcessRunner()
        with pytest.raises(PipelineError, match="could not be started"):
            list(runner.run([tmp_path / "tidak_ada.exe"], "tidak_ada"))

    def test_cancelled_runner_refuses_to_start(self):
        runner = ProcessRunner()
        runner.cancel()

        assert runner.cancelled
        with pytest.raises(PipelineCancelled):
            list(runner.run([sys.executable, "-c", "pass"], "python"))


# =========================================================
# services/ffmpeg_service.py
# =========================================================

class TestFFmpegHelpers:

    @pytest.mark.parametrize("fps, expected", [
        (1, 3),     # 3 fps kandidat
        (10, 3),    # 30 fps kandidat, tepat di batas
        (15, 2),    # 45 > 30, jadi 30 // 15
        (30, 1),    # tanpa seleksi
        (0, 3),
    ])
    def test_oversample_factor(self, fps, expected):
        assert oversample_factor(fps) == expected

    def test_long_side_scale_contains_size(self):
        assert "min(1600,iw)" in long_side_scale(1600)
        assert "min(1600,ih)" in long_side_scale(1600)

    def test_pick_sharpest_per_group(self):
        scores = np.array([1, 9, 2,  7, 3, 4,  5])
        assert pick_sharpest(scores, 3) == [1, 3, 6]

    def test_sharpness_scores_prefers_detail(self, tmp_path):
        flat = np.full((8, 8), 128, dtype=np.uint8)
        checker = (np.indices((8, 8)).sum(axis=0) % 2 * 255).astype(np.uint8)
        raw = tmp_path / "frames.raw"
        raw.write_bytes(flat.tobytes() + checker.tobytes())

        scores = sharpness_scores(raw, 8, 8)

        assert len(scores) == 2
        assert scores[0] == 0
        assert scores[1] > scores[0]

    def test_sharpness_scores_empty_file(self, tmp_path):
        raw = tmp_path / "kosong.raw"
        raw.write_bytes(b"")
        assert len(sharpness_scores(raw, 8, 8)) == 0


class TestFFmpegService:

    @pytest.fixture(autouse=True)
    def _ffmpeg_exe(self, monkeypatch, fake_tool):
        monkeypatch.setattr(ffmpeg_module, "FFMPEG_PATH", fake_tool)

    def test_missing_ffmpeg(self, monkeypatch, tmp_path, report):
        monkeypatch.setattr(ffmpeg_module, "FFMPEG_PATH", tmp_path / "tidak_ada.exe")
        service = FFmpegService(FakeRunner())

        with pytest.raises(PipelineError, match="FFmpeg not found"):
            service.extract_frames("v.mp4", tmp_path, report, 2, 1600)

    def test_plain_extraction(self, tmp_path, report):
        output_dir = tmp_path / "input"
        output_dir.mkdir()

        def handler(command, name):
            for i in range(1, 11):
                (output_dir / f"frame_{i:05d}.png").write_bytes(b"png")
            return ["frame=   10 fps=0.0", "selesai"]

        runner = FakeRunner(handler)
        count = FFmpegService(runner).extract_frames("v.mp4", output_dir, report, 30, 1600)

        assert count == 10
        assert "fps=30" in " ".join(runner.calls[0]["command"])
        assert report.statuses == ["Extracting frames: 10"]
        assert report.logged("Extracted 10 frames")

    def test_too_few_frames(self, tmp_path, report):
        output_dir = tmp_path / "input"
        output_dir.mkdir()

        def handler(command, name):
            (output_dir / "frame_00001.png").write_bytes(b"png")
            return []

        with pytest.raises(PipelineError, match=f"need at least {MIN_FRAMES}"):
            FFmpegService(FakeRunner(handler)).extract_frames("v.mp4", output_dir, report, 30, 1600)

    def test_sharpest_frame_selection(self, tmp_path, report):
        """fps 2 -> 3 kandidat per frame; kandidat tajam (index 1 tiap grup) harus terpilih."""
        output_dir = tmp_path / "input"
        output_dir.mkdir()
        groups, group, size = 10, 3, 8

        flat = np.full((size, size), 128, dtype=np.uint8)
        sharp = (np.indices((size, size)).sum(axis=0) % 2 * 255).astype(np.uint8)

        def handler(command, name):
            work_dir = tmp_path / ffmpeg_module.CANDIDATE_DIR_NAME
            raw = b""
            for i in range(groups * group):
                (work_dir / f"cand_{i + 1:05d}.png").write_text(f"kandidat {i}")
                raw += (sharp if i % group == 1 else flat).tobytes()
            (work_dir / "sharpness.raw").write_bytes(raw)
            return [
                f"Stream #0:1: Video: rawvideo (Y800 / 0x30303859), gray, {size}x{size}, q=2-31",
                "frame=   30 fps=0.0",
            ]

        count = FFmpegService(FakeRunner(handler)).extract_frames(
            "v.mp4", output_dir, report, 2, 1600
        )

        assert count == groups
        assert (output_dir / "frame_00001.png").read_text() == "kandidat 1"
        assert (output_dir / "frame_00010.png").read_text() == "kandidat 28"
        assert not (tmp_path / ffmpeg_module.CANDIDATE_DIR_NAME).exists()
        assert report.logged("Sharp frame selection: 10 of 30")

    def test_sharpest_falls_back_without_size(self, tmp_path, report):
        """Tanpa ukuran raw dari ffmpeg, ambil kandidat berjarak rata."""
        output_dir = tmp_path / "input"
        output_dir.mkdir()

        def handler(command, name):
            work_dir = tmp_path / ffmpeg_module.CANDIDATE_DIR_NAME
            for i in range(30):
                (work_dir / f"cand_{i + 1:05d}.png").write_text(f"kandidat {i}")
            return []

        count = FFmpegService(FakeRunner(handler)).extract_frames(
            "v.mp4", output_dir, report, 2, 1600
        )

        assert count == 10
        assert (output_dir / "frame_00002.png").read_text() == "kandidat 3"
        assert report.logged("[WARNING] Sharp frame selection skipped")

    def test_live_preview_during_extraction(self, tmp_path):
        output_dir = tmp_path / "input"
        output_dir.mkdir()
        report = FakeReport(live_preview=True)

        def handler(command, name):
            for i in range(1, 9):
                (output_dir / f"frame_{i:05d}.png").write_bytes(b"png")
            return ["frame=    8 fps=0.0"]

        FFmpegService(FakeRunner(handler)).extract_frames("v.mp4", output_dir, report, 30, 1600)

        assert [p.kind for p in report.previews] == ["frames"]


# =========================================================
# services/colmap_service.py
# =========================================================

def write_model(folder, registered):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images.bin").write_bytes(struct.pack("<Q", registered))


def colmap_handler(project, models=(("0", 10),), fail_gpu=False, undistort=True):
    """Meniru output dan file yang ditulis tiap perintah COLMAP."""

    def handler(command, name):
        uses_gpu = any(
            option.endswith(".use_gpu") and value == "1"
            for option, value in zip(command, command[1:])
        )
        if fail_gpu and uses_gpu:
            raise PipelineError("SiftGPU gagal")

        step = command[1]
        if step == "feature_extractor":
            return ["Processed file [5/10]", "Processed file [10/10]"]
        if step in ("exhaustive_matcher", "sequential_matcher"):
            return ["Processing block [1/1]", "Matching image [1/1]"]
        if step == "mapper":
            for folder, registered in models:
                write_model(project.distorted_sparse_dir / folder, registered)
            return ["Registering image #3 (3)", "Registering image #7 (num_reg_frames=8)"]
        if step == "image_undistorter" and undistort:
            project.sparse_dir.mkdir(parents=True, exist_ok=True)
            for file in ("cameras.bin", "images.bin", "points3D.bin"):
                (project.sparse_dir / file).write_bytes(b"x")
        return []

    return handler


class TestColmapService:

    @pytest.fixture(autouse=True)
    def _colmap_exe(self, monkeypatch, fake_tool):
        monkeypatch.setattr(colmap_module, "COLMAP_PATH", fake_tool)

    def test_missing_colmap(self, monkeypatch, tmp_path, project, report):
        monkeypatch.setattr(colmap_module, "COLMAP_PATH", tmp_path / "tidak_ada.exe")
        with pytest.raises(PipelineError, match="COLMAP not found"):
            ColmapService(FakeRunner()).run_colmap(project, 10, report, MODES[NORMAL])

    def test_full_run_on_gpu(self, project, report):
        runner = FakeRunner(colmap_handler(project))

        registered = ColmapService(runner).run_colmap(project, 10, report, MODES[NORMAL])

        assert registered == 10
        assert [c["name"] for c in runner.calls] == [
            "COLMAP feature_extractor",
            "COLMAP matcher",
            "COLMAP mapper",
            "COLMAP image_undistorter",
        ]
        assert runner.calls[0]["command"][-2:] == ["--FeatureExtraction.use_gpu", "1"]
        assert runner.calls[1]["command"][1] == "exhaustive_matcher"
        # model dipindahkan ke sparse/0 untuk train.py
        assert (project.sparse_dir / "0" / "cameras.bin").exists()
        assert 1.0 in report.fractions
        assert "COLMAP: registered 8/10 frames" in report.statuses

    def test_cpu_mode_limits_features(self, project, report):
        runner = FakeRunner(colmap_handler(project))
        ColmapService(runner).run_colmap(project, 10, report, MODES[SLOW])

        feature = runner.calls[0]["command"]
        assert feature[-2:] == ["--FeatureExtraction.use_gpu", "0"]
        assert "--SiftExtraction.max_num_features" in feature

    def test_gpu_failure_retries_on_cpu(self, project, report):
        runner = FakeRunner(colmap_handler(project, fail_gpu=True))
        ColmapService(runner).run_colmap(project, 10, report, MODES[NORMAL])

        features = runner.commands("feature_extractor")
        assert [c[-1] for c in features] == ["1", "0"]
        assert report.logged("failed on GPU, retrying on CPU")

    def test_many_frames_use_sequential_matcher(self, project, report):
        frames = colmap_module.EXHAUSTIVE_MATCH_LIMIT + 1
        runner = FakeRunner(colmap_handler(project, models=(("0", frames),)))
        ColmapService(runner).run_colmap(project, frames, report, MODES[NORMAL])

        assert runner.commands("matcher")[0][1] == "sequential_matcher"

    def test_picks_model_with_most_images(self, project, report):
        runner = FakeRunner(colmap_handler(project, models=(("0", 4), ("1", 9))))
        ColmapService(runner).run_colmap(project, 10, report, MODES[NORMAL])

        undistort = runner.commands("image_undistorter")[0]
        assert undistort[undistort.index("--input_path") + 1].endswith("1")

    def test_warns_when_few_frames_registered(self, project, report):
        runner = FakeRunner(colmap_handler(project, models=(("0", 4),)))
        ColmapService(runner).run_colmap(project, 10, report, MODES[NORMAL])

        assert report.logged("Less than half of the frames were registered")

    def test_reconstruction_failure(self, project, report):
        runner = FakeRunner(colmap_handler(project, models=(("0", 2),)))
        with pytest.raises(PipelineError, match="could not reconstruct"):
            ColmapService(runner).run_colmap(project, 10, report, MODES[NORMAL])

    def test_undistort_without_cameras(self, project, report):
        runner = FakeRunner(colmap_handler(project, undistort=False))
        with pytest.raises(PipelineError, match="no camera model"):
            ColmapService(runner).run_colmap(project, 10, report, MODES[NORMAL])

    def test_cancel_is_not_retried_on_cpu(self, project, report):
        def handler(command, name):
            raise PipelineCancelled()

        runner = FakeRunner(handler)
        with pytest.raises(PipelineCancelled):
            ColmapService(runner).run_colmap(project, 10, report, MODES[NORMAL])
        assert len(runner.calls) == 1


# =========================================================
# services/gs_service.py
# =========================================================

def training_handler(project, iteration=3000, save=True):

    def handler(command, name):
        if save:
            ply = project.output_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
            ply.parent.mkdir(parents=True)
            ply.write_bytes(b"ply")
        return [
            "Optimizing output",
            "Training progress:  50%|#####     | 1500/3000 [00:10<00:10, Loss=0.0123456]",
            "Training progress: 100%|##########| 3000/3000 [00:20<00:00]",
            "[PREVIEW] 1000 5000 12000 C:/tmp/preview/snap_1.ply [16/12 10:00:00]",
        ]

    return handler


class TestGaussianService:

    @pytest.fixture(autouse=True)
    def _gaussian_repo(self, monkeypatch, tmp_path):
        repo = tmp_path / "gaussian"
        repo.mkdir()
        (repo / "train.py").write_text("# palsu")
        monkeypatch.setattr(gs_module, "GAUSSIAN_PATH", repo)
        monkeypatch.setattr(gs_module, "IS_FROZEN", False)
        return repo

    def test_train_command_uses_python(self):
        command = GaussianService(FakeRunner()).train_command()
        assert command[0] == sys.executable
        assert str(command[1]).endswith("train.py")

    def test_missing_train_script(self, monkeypatch, tmp_path):
        monkeypatch.setattr(gs_module, "GAUSSIAN_PATH", tmp_path / "tidak_ada")
        with pytest.raises(PipelineError, match="Gaussian Splatting not found"):
            GaussianService(FakeRunner()).train_command()

    def test_frozen_build_needs_worker_exe(self, monkeypatch):
        monkeypatch.setattr(gs_module, "IS_FROZEN", True)
        with pytest.raises(PipelineError, match="Training worker not found"):
            GaussianService(FakeRunner()).train_command()

    def test_train_on_gpu(self, project, report):
        runner = FakeRunner(training_handler(project))

        ply = GaussianService(runner).train(project, report, MODES[NORMAL], 3000, 1000)

        assert ply.name == "point_cloud.ply"
        call = runner.calls[0]
        command = call["command"]
        save = command.index("--save_iterations")
        assert command[save + 1:save + 4] == ["1000", "2000", "3000"]
        assert command[command.index("--test_iterations") + 1] == "3000"
        assert "--data_device" not in command
        assert call["env"]["SPLATFORGE_DEVICE"] == "cuda"
        assert "Training: iteration 1500/3000  (loss 0.0123)" in report.statuses
        assert 0.5 in report.fractions
        # baris [PREVIEW] menjadi PreviewUpdate, bukan baris log
        assert report.previews[0].kind == "gaussians"
        assert not report.logged("[PREVIEW]")
        assert "--preview_dir" not in command

    def test_train_on_cpu(self, project, report):
        runner = FakeRunner(training_handler(project, iteration=1500))
        GaussianService(runner).train(project, report, MODES[SLOW], 1500, 500)

        call = runner.calls[0]
        assert call["command"][-2:] == ["--data_device", "cpu"]
        assert call["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
        assert "--max_gaussians" in call["command"]

    def test_resume_and_live_preview_options(self, project):
        report = FakeReport(live_preview=True)
        runner = FakeRunner(training_handler(project))

        GaussianService(runner).train(
            project, report, MODES[NORMAL], 3000, 1000, resume_checkpoint="chkpnt1000.pth"
        )

        command = runner.calls[0]["command"]
        assert command[command.index("--start_checkpoint") + 1] == "chkpnt1000.pth"
        assert "--preview_dir" in command
        assert report.previews[0].detail.startswith("iterasi 1.000/3.000")

    def test_no_ply_saved(self, project, report):
        runner = FakeRunner(training_handler(project, save=False))
        with pytest.raises(PipelineError, match="no point_cloud.ply"):
            GaussianService(runner).train(project, report, MODES[NORMAL], 3000, 1000)
