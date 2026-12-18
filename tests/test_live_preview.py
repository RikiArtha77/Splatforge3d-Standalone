import json
import os
import struct
import time

import numpy as np
import pytest

import core.live_preview as live_preview
from core.live_preview import (
    SparseSnapshotWatcher,
    format_count,
    preview_dir,
    snapshot_frequency,
    sparse_model_to_preview,
    training_interval,
    write_gaussian_ply,
)
from core.project import Project


needs_colmap_loader = pytest.mark.skipif(
    not (live_preview.GAUSSIAN_PATH / "scene" / "colmap_loader.py").exists(),
    reason="tools/gaussian/scene/colmap_loader.py tidak ada",
)


# =========================================================
# Penulis file biner COLMAP (format yang sama dengan colmap mapper)
# =========================================================

def write_sparse_model(folder, cameras=8, points=120, model_id=1, bad_points=0):
    """Kamera melingkari titik pusat; titik acak di sekitar pusat."""

    folder.mkdir(parents=True, exist_ok=True)
    params = [500.0, 520.0, 320.0, 240.0] if model_id == 1 else [500.0, 320.0, 240.0]

    with open(folder / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, model_id, 640, 480))
        f.write(struct.pack(f"<{len(params)}d", *params))

    with open(folder / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", cameras))
        for i in range(cameras):
            # identitas rotasi, kamera digeser sepanjang sumbu z
            f.write(struct.pack("<idddddddi", i + 1, 1, 0, 0, 0, 0, 0, 4.0 + i * 0.1, 1))
            f.write(f"frame_{i + 1:05d}.png".encode() + b"\x00")
            f.write(struct.pack("<Q", 0))

    rng = np.random.default_rng(1)
    with open(folder / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", points))
        for i in range(points):
            x, y, z = rng.normal(0, 0.5, 3)
            error = 10.0 if i < bad_points else 0.5
            f.write(struct.pack("<QdddBBBd", i + 1, x, y, z, 200, 100, 50, error))
            f.write(struct.pack("<Q", 0))


# =========================================================
# Helper kecil
# =========================================================

def test_format_count_uses_dots():
    assert format_count(1234567) == "1.234.567"
    assert format_count(12) == "12"


def test_training_interval():
    assert training_interval("cpu") == live_preview.TRAINING_INTERVAL_CPU
    assert training_interval("cuda") == live_preview.TRAINING_INTERVAL_GPU


@pytest.mark.parametrize("frames, expected", [(10, 2), (120, 10), (600, 50)])
def test_snapshot_frequency(frames, expected):
    assert snapshot_frequency(frames) == expected


def test_preview_dir_is_created(tmp_path):
    folder = preview_dir(Project(tmp_path))
    assert folder == tmp_path / live_preview.PREVIEW_DIR_NAME
    assert folder.is_dir()


def test_write_gaussian_ply_roundtrip(tmp_path):
    from plyfile import PlyData

    xyz = np.array([[0, 0, 0], [1, 2, 3]], dtype=float)
    colors = np.array([[0.5, 0.5, 0.5], [2.0, -1.0, 1.0]])   # di luar 0-1 dipotong
    path = tmp_path / "sub" / "titik.ply"

    write_gaussian_ply(path, xyz, colors, [0.01, 0.02], opacity=0.5)

    vertex = PlyData.read(str(path))["vertex"]
    assert len(vertex) == 2
    assert vertex["z"][1] == pytest.approx(3)
    assert vertex["opacity"][0] == pytest.approx(0)          # logit(0.5)
    assert vertex["f_dc_0"][0] == pytest.approx(0)           # warna 0.5 -> 0
    assert vertex["scale_0"][1] == pytest.approx(np.log(0.02), rel=1e-5)
    assert vertex["rot_0"][0] == 1
    assert not path.with_suffix(".tmp").exists()


def test_write_json_atomic(tmp_path):
    path = tmp_path / "cameras.json"
    live_preview._write_json_atomic(path, [{"id": 1}])
    assert json.loads(path.read_text()) == [{"id": 1}]


def test_write_json_atomic_when_file_is_locked(tmp_path, monkeypatch):
    path = tmp_path / "cameras.json"

    def locked(source, target):
        raise PermissionError("sedang dibaca viewer")

    monkeypatch.setattr(live_preview.os, "replace", locked)
    live_preview._write_json_atomic(path, [])

    assert not path.exists()
    assert not path.with_suffix(".tmp").exists()


# =========================================================
# COLMAP sparse -> preview
# =========================================================

@needs_colmap_loader
class TestSparsePreview:

    def test_converts_points_and_cameras(self, tmp_path):
        from plyfile import PlyData

        model = tmp_path / "model"
        write_sparse_model(model, cameras=5, points=80)

        count, cameras = sparse_model_to_preview(model, tmp_path / "s.ply", tmp_path / "c.json")

        assert count == 80
        assert len(cameras) == 5
        assert cameras[0]["img_name"] == "frame_00001.png"
        assert cameras[0]["position"] == pytest.approx([0, 0, -4.0])
        assert (cameras[0]["fx"], cameras[0]["fy"]) == (500.0, 520.0)
        assert len(PlyData.read(str(tmp_path / "s.ply"))["vertex"]) == 80
        assert len(json.loads((tmp_path / "c.json").read_text())) == 5

    def test_single_focal_camera(self, tmp_path):
        model = tmp_path / "model"
        write_sparse_model(model, model_id=0)       # SIMPLE_PINHOLE

        _, cameras = sparse_model_to_preview(model, tmp_path / "s.ply", tmp_path / "c.json")

        assert cameras[0]["fy"] == cameras[0]["fx"]

    def test_drops_bad_points_when_enough_remain(self, tmp_path):
        model = tmp_path / "model"
        write_sparse_model(model, points=100, bad_points=30)

        count, _ = sparse_model_to_preview(model, tmp_path / "s.ply", tmp_path / "c.json")

        assert count == 70

    def test_empty_snapshot_raises(self, tmp_path):
        model = tmp_path / "model"
        write_sparse_model(model, points=0)

        with pytest.raises(ValueError, match="no points"):
            sparse_model_to_preview(model, tmp_path / "s.ply", tmp_path / "c.json")


@needs_colmap_loader
class TestSnapshotWatcher:

    def make_watcher(self, tmp_path):
        return SparseSnapshotWatcher(tmp_path / "snapshots", tmp_path / "out")

    def age(self, folder, seconds=5):
        past = time.time() - seconds
        for name in live_preview.SNAPSHOT_FILES:
            os.utime(folder / name, (past, past))

    def test_newest_finished_snapshot_is_sent_once(self, tmp_path):
        watcher = self.make_watcher(tmp_path)
        for name in ("00001", "00002"):
            write_sparse_model(watcher.snapshot_dir / name)
            self.age(watcher.snapshot_dir / name)
        (watcher.snapshot_dir / "00003").mkdir()        # masih ditulis: belum lengkap

        update = watcher.poll(force=True)

        assert update.kind == "sparse"
        assert update.detail == "8 kamera · 120 titik"
        assert update.path.exists()
        assert watcher.poll(force=True) is None

    def test_throttled_and_settling(self, tmp_path):
        watcher = self.make_watcher(tmp_path)
        write_sparse_model(watcher.snapshot_dir / "00001")   # baru saja ditulis

        assert watcher.poll() is None           # belum "tenang"
        assert watcher.poll() is None           # terlalu cepat sejak scan terakhir

    def test_broken_snapshot_is_retried_later(self, tmp_path):
        watcher = self.make_watcher(tmp_path)
        folder = watcher.snapshot_dir / "00001"
        write_sparse_model(folder)
        (folder / "points3D.bin").write_bytes(b"rusak")

        assert watcher.poll(force=True) is None
        assert "00001" not in watcher._done

    def test_missing_snapshot_dir(self, tmp_path):
        watcher = self.make_watcher(tmp_path)
        watcher.snapshot_dir.rmdir()
        assert watcher.poll(force=True) is None

    def test_ring_of_output_files(self, tmp_path):
        watcher = self.make_watcher(tmp_path)
        write_sparse_model(tmp_path / "model")

        paths = [watcher.convert(tmp_path / "model").path.name for _ in range(4)]

        assert paths == ["sparse_1.ply", "sparse_2.ply", "sparse_0.ply", "sparse_1.ply"]
