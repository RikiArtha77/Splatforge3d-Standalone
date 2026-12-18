"""
Preview langsung selama pipeline berjalan.

Setiap tahap memberi sesuatu untuk dilihat di preview 3D:

  FFmpeg     mozaik frame yang sudah diekstrak (dibuat oleh GUI)
  COLMAP     titik 3D sparse dari snapshot mapper, makin padat seiring
             kamera terdaftar; ditulis sebagai ply Gaussian kecil-kecil
  Training   snapshot Gaussian yang ditulis train.py (--preview_dir)

File preview ditulis bergiliran ke beberapa nama (ring) agar tidak menimpa
file yang mungkin sedang dibaca viewer; di Windows file yang sedang dibuka
tidak bisa diganti.
"""

import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from core.config import GAUSSIAN_PATH


PREVIEW_DIR_NAME = "preview"
RING_SIZE = 3

SH_C0 = 0.28209479177387814

# Titik sparse digambar sebagai Gaussian bulat sebesar ini (relatif jarak kamera)
SPARSE_POINT_SIZE = 0.004
SPARSE_OPACITY = 0.95
MAX_SPARSE_ERROR = 4.0      # piksel reprojeksi

# Jumlah snapshot mapper kira-kira selama rekonstruksi
SPARSE_SNAPSHOTS = 12
# Snapshot terbaru baru dibaca bila sudah tidak ditulis selama ini
SNAPSHOT_SETTLE_SECONDS = 0.4
SNAPSHOT_FILES = ("cameras.bin", "images.bin", "points3D.bin")

# Selang snapshot Gaussian saat training (detik)
TRAINING_INTERVAL_GPU = 4.0
TRAINING_INTERVAL_CPU = 15.0
# Gaussian terbanyak yang ditulis per snapshot training
TRAINING_MAX_GAUSSIANS = 400_000

# Fokal model kamera dengan satu parameter fokal
_SINGLE_FOCAL = {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}


@dataclass
class PreviewUpdate:
    """Dikirim dari pipeline ke GUI."""

    kind: str                       # "frames" | "sparse" | "gaussians"
    title: str                      # misalnya "COLMAP"
    detail: str                     # misalnya "23 kamera · 4.512 titik"
    path: Path = None               # folder frame atau file ply
    cameras_json: Path = None       # untuk sudut pandang awal
    extra: dict = field(default_factory=dict)


def preview_dir(project):
    folder = project.root / PREVIEW_DIR_NAME
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def training_interval(device):
    return TRAINING_INTERVAL_CPU if device == "cpu" else TRAINING_INTERVAL_GPU


def snapshot_frequency(num_frames):
    """--Mapper.snapshot_frames_freq: setiap berapa kamera terdaftar."""
    return max(2, num_frames // SPARSE_SNAPSHOTS)


def format_count(value):
    return f"{value:,}".replace(",", ".")


# =========================
# COLMAP SPARSE -> PLY
# =========================
_loader = None


def _colmap_loader():
    # Pembaca biner COLMAP milik Gaussian Splatting, file biasa di tools/
    global _loader
    if _loader is None:
        path = GAUSSIAN_PATH / "scene" / "colmap_loader.py"
        spec = importlib.util.spec_from_file_location("splatforge_colmap_loader", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _loader = module
    return _loader


class SparseSnapshotWatcher:
    """Mengubah snapshot mapper COLMAP yang baru menjadi PreviewUpdate."""

    def __init__(self, snapshot_dir, out_dir):
        self.snapshot_dir = Path(snapshot_dir)
        self.out_dir = Path(out_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._done = set()
        self._ring = 0
        self._last_scan = 0.0

    def poll(self, force=False):
        """PreviewUpdate untuk snapshot terbaru yang belum dikirim, atau None."""

        now = time.time()
        if not force and now - self._last_scan < 0.3:
            return None
        self._last_scan = now

        try:
            folders = sorted(
                (f for f in self.snapshot_dir.iterdir() if f.is_dir() and f.name not in self._done),
                key=lambda f: f.name,
            )
        except OSError:
            return None

        # dari yang terbaru: snapshot lama tidak perlu ditampilkan lagi
        for folder in reversed(folders):
            if not all((folder / name).exists() for name in SNAPSHOT_FILES):
                continue
            newest = max((folder / name).stat().st_mtime for name in SNAPSHOT_FILES)
            if now - newest < SNAPSHOT_SETTLE_SECONDS and not force:
                continue
            try:
                update = self.convert(folder)
            except Exception:
                continue    # masih ditulis, dicoba lagi berikutnya
            self._done.update(f.name for f in folders if f.name <= folder.name)
            return update

        return None

    def convert(self, model_dir):

        self._ring = (self._ring + 1) % RING_SIZE
        ply = self.out_dir / f"sparse_{self._ring}.ply"
        cameras_json = self.out_dir / f"cameras_{self._ring}.json"

        points, cameras = sparse_model_to_preview(model_dir, ply, cameras_json)
        return PreviewUpdate(
            kind="sparse",
            title="COLMAP · titik 3D",
            detail=f"{len(cameras)} kamera · {format_count(points)} titik",
            path=ply,
            cameras_json=cameras_json,
        )


def sparse_model_to_preview(model_dir, ply_path, cameras_json):
    """Menulis titik sparse sebagai ply Gaussian dan kameranya sebagai cameras.json."""

    loader = _colmap_loader()
    model_dir = Path(model_dir)

    intrinsics = loader.read_intrinsics_binary(str(model_dir / "cameras.bin"))
    extrinsics = loader.read_extrinsics_binary(str(model_dir / "images.bin"))
    xyz, rgb, errors = loader.read_points3D_binary(str(model_dir / "points3D.bin"))

    keep = errors[:, 0] < MAX_SPARSE_ERROR
    if keep.sum() >= 50:
        xyz, rgb = xyz[keep], rgb[keep]

    cameras = []
    for image in sorted(extrinsics.values(), key=lambda i: i.name):
        intrinsic = intrinsics[image.camera_id]
        rotation = loader.qvec2rotmat(image.qvec)        # world -> camera
        position = -rotation.T @ image.tvec
        fx = intrinsic.params[0]
        fy = fx if intrinsic.model in _SINGLE_FOCAL else intrinsic.params[1]
        cameras.append({
            "id": image.id,
            "img_name": image.name,
            "width": int(intrinsic.width),
            "height": int(intrinsic.height),
            "position": position.tolist(),
            "rotation": rotation.T.tolist(),            # camera -> world
            "fx": float(fx),
            "fy": float(fy),
        })

    if len(xyz) == 0:
        raise ValueError("snapshot has no points")

    positions = np.array([c["position"] for c in cameras]) if cameras else xyz[:1]
    distance = np.median(np.linalg.norm(positions - np.median(xyz, axis=0), axis=1))
    size = max(float(distance) * SPARSE_POINT_SIZE, 1e-6)

    write_gaussian_ply(ply_path, xyz, rgb / 255.0, np.full(len(xyz), size), SPARSE_OPACITY)
    _write_json_atomic(cameras_json, cameras)

    return len(xyz), cameras


def write_gaussian_ply(path, xyz, colors, sizes, opacity):
    """Gaussian bulat berwarna polos (SH derajat 0) dalam format ply 3DGS."""

    from plyfile import PlyData, PlyElement

    names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    count = len(xyz)
    data = np.zeros((count, len(names)), dtype=np.float32)
    data[:, 0:3] = xyz
    data[:, 6:9] = (np.clip(colors, 0, 1) - 0.5) / SH_C0
    data[:, 9] = np.log(opacity / (1 - opacity))
    data[:, 10:13] = np.log(np.asarray(sizes, dtype=np.float64))[:, None]
    data[:, 13] = 1.0                                   # rotasi identitas

    vertices = np.ascontiguousarray(data).view([(n, "f4") for n in names]).ravel()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(temporary))
    os.replace(temporary, path)


def _write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(value, f)
    try:
        os.replace(temporary, path)
    except PermissionError:
        # sedang dibaca viewer; versi sebelumnya masih bisa dipakai
        temporary.unlink(missing_ok=True)
