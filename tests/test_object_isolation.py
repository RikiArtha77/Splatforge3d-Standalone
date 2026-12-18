"""
Tes isolasi objek dengan scene sintetis: bola merah di atas lantai abu-abu,
satu gumpalan "floater" biru yang melayang terpisah, dan 16 kamera yang
mengitari bola seperti perekam sungguhan.
"""

import json

import numpy as np
import pytest

import core.object_isolation as isolation
from core.live_preview import write_gaussian_ply
from core.object_isolation import (
    ObjectIsolationError,
    full_scene_ply_for,
    has_current_object,
    is_object_ply,
    isolate_main_object,
    load_object_info,
    object_ply_for,
)


OBJECT_CENTER = np.array([0.0, 0.0, 0.5])
OBJECT_COUNT = 4000
GROUND_COUNT = 6000
FLOATER_COUNT = 400


def look_at_camera(position, target, index):
    """Kamera gaya COLMAP: kolom rotasi = sumbu x kanan, y bawah, z depan (dunia)."""
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return {
        "id": index,
        "img_name": f"frame_{index:05d}.png",
        "width": 800,
        "height": 600,
        "position": position.tolist(),
        "rotation": np.stack([right, down, forward], axis=1).tolist(),
        "fx": 600.0,
        "fy": 600.0,
    }


def make_cameras(count=16):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return [
        look_at_camera(np.array([4 * np.cos(a), 4 * np.sin(a), 2.0]), OBJECT_CENTER, i + 1)
        for i, a in enumerate(angles)
    ]


def make_scene(output_dir, cameras=16, object_count=OBJECT_COUNT):
    """Menulis output/cameras.json dan output/point_cloud/iteration_3000/point_cloud.ply."""

    rng = np.random.default_rng(42)

    direction = rng.normal(size=(object_count, 3))
    sphere = OBJECT_CENTER + 0.4 * direction / np.linalg.norm(direction, axis=1, keepdims=True)

    radius = 3 * np.sqrt(rng.random(GROUND_COUNT))
    angle = rng.random(GROUND_COUNT) * 2 * np.pi
    ground = np.stack([
        radius * np.cos(angle),
        radius * np.sin(angle),
        rng.normal(0, 0.002, GROUND_COUNT),
    ], axis=1)

    floater = np.array([2.0, 2.0, 1.5]) + rng.normal(0, 0.05, (FLOATER_COUNT, 3))

    xyz = np.concatenate([sphere, ground, floater])
    colors = np.concatenate([
        np.tile([0.8, 0.15, 0.15], (object_count, 1)),
        np.tile([0.5, 0.5, 0.5], (GROUND_COUNT, 1)),
        np.tile([0.1, 0.2, 0.9], (FLOATER_COUNT, 1)),
    ])

    ply = output_dir / "point_cloud" / "iteration_3000" / "point_cloud.ply"
    write_gaussian_ply(ply, xyz, colors, np.full(len(xyz), 0.01), opacity=0.9)

    with open(output_dir / "cameras.json", "w", encoding="utf-8") as f:
        json.dump(make_cameras(cameras), f)

    return ply


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """Scene + hasil isolasi dibuat sekali untuk semua tes di modul ini."""
    output_dir = tmp_path_factory.mktemp("output")
    ply = make_scene(output_dir)
    logs = []
    result = isolate_main_object(ply, log=logs.append)
    return ply, result, logs


class TestIsolateMainObject:

    def test_keeps_only_the_object(self, scene):
        from plyfile import PlyData

        ply, result, _ = scene
        vertex = PlyData.read(str(result.path))["vertex"]
        xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1)

        assert result.total == OBJECT_COUNT + GROUND_COUNT + FLOATER_COUNT
        assert 0.9 * OBJECT_COUNT <= result.kept <= OBJECT_COUNT
        assert len(vertex) == result.kept
        # semua yang tersisa ada di permukaan bola
        distance = np.linalg.norm(xyz - OBJECT_CENTER, axis=1)
        assert np.all(np.abs(distance - 0.4) < 0.01)

    def test_finds_ground_plane_and_up(self, scene):
        _, result, logs = scene

        assert result.used_ground_plane
        assert result.up == pytest.approx([0, 0, 1], abs=0.02)
        assert result.center == pytest.approx(OBJECT_CENTER, abs=0.05)
        assert result.radius == pytest.approx(0.4, abs=0.05)
        assert any("Bidang alas ditemukan" in line for line in logs)

    def test_writes_object_json(self, scene):
        ply, result, _ = scene
        info = json.loads(result.path.with_name("object.json").read_text())

        assert result.path == object_ply_for(ply)
        assert info["source"] == "point_cloud.ply"
        assert info["kept"] == result.kept
        assert info["version"] == isolation.ISOLATION_VERSION

    def test_info_helpers(self, scene):
        ply, result, _ = scene

        assert has_current_object(ply)
        assert is_object_ply(result.path)
        assert not is_object_ply(ply)
        assert full_scene_ply_for(result.path) == ply
        info = load_object_info(result.path)
        assert info["radius"] == pytest.approx(result.radius)


class TestIsolationErrors:

    def test_missing_cameras_json(self, tmp_path):
        ply = make_scene(tmp_path)
        (tmp_path / "cameras.json").unlink()
        with pytest.raises(ObjectIsolationError, match="cameras.json tidak ditemukan"):
            isolate_main_object(ply)

    def test_unreadable_cameras_json(self, tmp_path):
        ply = make_scene(tmp_path)
        (tmp_path / "cameras.json").write_text("{rusak")
        with pytest.raises(ObjectIsolationError, match="tidak dapat dibaca"):
            isolate_main_object(ply)

    def test_too_few_cameras(self, tmp_path):
        ply = make_scene(tmp_path, cameras=3)
        with pytest.raises(ObjectIsolationError, match="Hanya 3 kamera"):
            isolate_main_object(ply)

    def test_too_few_gaussians(self, tmp_path):
        ply = tmp_path / "point_cloud.ply"
        write_gaussian_ply(ply, np.zeros((50, 3)), np.zeros((50, 3)), np.full(50, 0.01), 0.9)
        cameras = tmp_path / "cameras.json"
        cameras.write_text(json.dumps(make_cameras()))

        with pytest.raises(ObjectIsolationError, match="Terlalu sedikit Gaussian"):
            isolate_main_object(ply, cameras_json=cameras)


class TestInfoWithoutObject:

    def test_no_object_yet(self, tmp_path):
        ply = tmp_path / "point_cloud.ply"
        assert not has_current_object(ply)
        assert load_object_info(ply) is None
        assert full_scene_ply_for(tmp_path / "object.ply") == ply

    def test_old_or_broken_info(self, tmp_path):
        ply = tmp_path / "point_cloud.ply"
        (tmp_path / "object.ply").write_bytes(b"ply")
        info = tmp_path / "object.json"

        info.write_text(json.dumps({"center": [0, 0, 0], "up": [0, 0, 1], "radius": 1}))
        assert not has_current_object(ply)          # versi 1 = algoritma lama

        info.write_text("{rusak")
        assert load_object_info(ply) is None


class TestHelpers:

    def test_voxel_key_roundtrip(self):
        cells = np.array([[0, 0, 0], [-5, 7, 123], [1000, -1000, 3]])
        assert np.array_equal(isolation._decode(isolation._encode(cells)), cells)

    def test_dilate_adds_26_neighbours(self):
        key = isolation._encode(np.array([[0, 0, 0]]))
        assert len(isolation._dilate(key)) == 27

    def test_connected_components(self):
        cells = np.array([[0, 0, 0], [1, 1, 1], [5, 5, 5], [6, 5, 5], [20, 0, 0]])
        keys = np.sort(isolation._encode(cells))
        labels = isolation._connected_components(keys)

        decoded = isolation._decode(keys)
        label_of = {tuple(c): l for c, l in zip(decoded, labels)}
        assert label_of[(0, 0, 0)] == label_of[(1, 1, 1)]
        assert label_of[(5, 5, 5)] == label_of[(6, 5, 5)]
        assert len(set(labels)) == 3

    def test_color_model_recognises_ground_and_shadow(self):
        gray = np.tile([0.5, 0.5, 0.5], (100, 1))
        is_ground = isolation._color_model(gray)

        colors = np.array([[0.6, 0.6, 0.6], [0.8, 0.1, 0.1], [0.01, 0.0, 0.02]])
        assert is_ground(colors).tolist() == [True, False, True]

    def test_color_model_without_ground(self):
        assert not isolation._color_model(np.zeros((0, 3)))(np.ones((2, 3))).any()

    def test_no_plane_from_too_few_points(self):
        assert isolation._find_ground_plane(np.zeros((2, 3)), np.zeros((6, 3)), np.zeros((1, 3)), 0.1) is None

    def test_parallel_layers_on_flat_heights(self):
        assert isolation._parallel_layers(np.zeros(100), 0.01, 10) == []

    def test_normalize_zero_vector(self):
        assert isolation._normalize(np.zeros(3)).tolist() == [0, 0, 0]
