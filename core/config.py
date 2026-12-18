import os
import sys
from pathlib import Path


APP_NAME = "SplatForge3D"

IS_FROZEN = getattr(sys, "frozen", False)


def base_path():

    # Read-only resources (tools/, bundled scripts)
    if IS_FROZEN:
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def workspace_path():

    # Writable location for projects. An installed app usually lives in
    # Program Files (read-only), so the frozen build writes to Documents.
    override = os.environ.get("SPLATFORGE_WORKSPACE")
    if override:
        return Path(override)

    if IS_FROZEN:
        return Path.home() / "Documents" / APP_NAME

    return Path(__file__).resolve().parent.parent / "workspace"


BASE_DIR = base_path()

TOOLS_DIR = BASE_DIR / "tools"
WORKSPACE_DIR = workspace_path()
PROJECTS_DIR = WORKSPACE_DIR / "projects"

# =========================
# UPDATE
# =========================
# Repo GitHub tempat file rilis diunggah. Repo ini HARUS publik, karena
# aplikasi pengguna mengunduh tanpa login.
UPDATE_REPO = "RikiArtha77/SplatForge3D-New"

# GitHub otomatis mengarahkan "latest/download" ke rilis terbaru.
UPDATE_MANIFEST_URL = f"https://github.com/{UPDATE_REPO}/releases/latest/download/update.json"
UPDATE_DOWNLOAD_URL = f"https://github.com/{UPDATE_REPO}/releases/download/v{{version}}/{{file}}"
UPDATE_RELEASES_PAGE = f"https://github.com/{UPDATE_REPO}/releases/latest"

# Penanda "aplikasi sedang berjalan". Installer update menunggu sampai
# penanda ini hilang sebelum menimpa file. Harus sama dengan installer/common.iss.
APP_MUTEX = "SplatForge3DRunning"

FFMPEG_PATH = TOOLS_DIR / "ffmpeg" / "ffmpeg.exe"
FFPROBE_PATH = TOOLS_DIR / "ffmpeg" / "ffprobe.exe"
COLMAP_PATH = TOOLS_DIR / "colmap" / "colmap.exe"
GAUSSIAN_PATH = TOOLS_DIR / "gaussian"

# Frozen build ships a console helper exe that runs Gaussian train.py
# with the bundled torch (sys.executable is the GUI exe there).
WORKER_EXE_NAME = "SplatForge3DWorker.exe"

# Below this, COLMAP rarely produces a usable reconstruction.
MIN_FRAMES = 8


PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
