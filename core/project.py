import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.config import PROJECTS_DIR


FOLDER_NAME_MAX = 60

# Nama yang ditolak Windows sebagai nama folder.
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{n}" for p in ("COM", "LPT") for n in range(1, 10)}


def sanitize_folder_name(name):
    """
    Ubah nama dari pengguna menjadi nama folder yang aman: spasi dan karakter
    selain huruf, angka, "-" dan "_" menjadi "_". Kembalikan "" kalau
    tidak ada yang tersisa.
    """
    name = re.sub(r"\s+", "_", (name or "").strip())
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    name = re.sub(r"_{2,}", "_", name).strip("_-")[:FOLDER_NAME_MAX]

    if name.upper() in RESERVED_NAMES:
        name += "_"

    return name


def unique_project_dir(name):
    """
    PROJECTS_DIR/<name>, atau <name>_2, <name>_3, ... kalau folder itu sudah
    berisi hasil lain. Hasil lama tidak pernah ditimpa.
    """
    candidate = PROJECTS_DIR / name
    number = 2

    while candidate.exists() and any(candidate.iterdir()):
        candidate = PROJECTS_DIR / f"{name}_{number}"
        number += 1

    return candidate


@dataclass
class Project:
    """
    One run of the pipeline. Layout matches what Gaussian Splatting's
    convert.py produces, so train.py can read it with `-s <root>`:

        root/
          input/              frames extracted from the video
          distorted/
            database.db
            sparse/0/         raw COLMAP model (OPENCV camera)
          images/             undistorted frames      <- train.py
          sparse/0/           undistorted PINHOLE model <- train.py
          output/             trained gaussians (point_cloud/iteration_N)
          pipeline.log
    """

    root: Path

    @property
    def input_dir(self):
        return self.root / "input"

    @property
    def distorted_dir(self):
        return self.root / "distorted"

    @property
    def database_path(self):
        return self.distorted_dir / "database.db"

    @property
    def distorted_sparse_dir(self):
        return self.distorted_dir / "sparse"

    @property
    def images_dir(self):
        return self.root / "images"

    @property
    def sparse_dir(self):
        return self.root / "sparse"

    @property
    def output_dir(self):
        return self.root / "output"

    @property
    def log_path(self):
        return self.root / "pipeline.log"

    @classmethod
    def create(cls, video_path, folder_name=None):
        """
        folder_name: nama folder pilihan pengguna. Kosong berarti otomatis
        <nama video>_<tanggal>_<jam>.
        """

        name = sanitize_folder_name(folder_name)

        if name:
            project = cls(unique_project_dir(name))
        else:
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video_path).stem).strip("_")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            project = cls(PROJECTS_DIR / f"{stem or 'video'}_{stamp}")

        for folder in [
            project.input_dir,
            project.distorted_sparse_dir,
            project.output_dir,
        ]:
            folder.mkdir(parents=True, exist_ok=True)

        return project


def find_latest_ply(output_dir):
    """Return the point_cloud.ply of the highest saved iteration, or None."""

    best = None
    best_iteration = -1

    for ply in Path(output_dir).glob("point_cloud/iteration_*/point_cloud.ply"):
        try:
            iteration = int(ply.parent.name.split("_")[-1])
        except ValueError:
            continue

        if iteration > best_iteration:
            best, best_iteration = ply, iteration

    return best
