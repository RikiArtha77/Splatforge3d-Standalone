"""
Logika update tanpa UI: cek versi, unduh, verifikasi, jalankan installer.

Alur singkat:
  1. Unduh update.json dari rilis GitHub terbaru.
  2. Bandingkan versinya dengan APP_VERSION.
  3. Jika pengguna setuju, unduh installer update dan cocokkan SHA-256-nya.
  4. Jalankan installer lalu tutup aplikasi; installer menimpa file yang
     berubah dan membuka aplikasi lagi.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from core import config
from core.version import APP_VERSION


NETWORK_TIMEOUT = 15
MANIFEST_MAX_BYTES = 1024 * 1024
CHUNK_SIZE = 256 * 1024

# Isi update.json dipakai membentuk URL dan nama file, jadi formatnya dibatasi.
VERSION_PATTERN = re.compile(r"^\d+(\.\d+){1,3}$")
INSTALLER_NAME_PATTERN = re.compile(r"^[\w.\-]+\.exe$")


class UpdateError(Exception):
    """Pesan error yang aman ditampilkan ke pengguna."""


class UpdateCancelled(Exception):
    """Pengguna membatalkan unduhan."""


@dataclass(frozen=True)
class UpdateInfo:
    version: str
    notes: str
    published: str
    base_version: str | None   # versi minimum yang bisa memakai installer update
    file: str | None           # nama installer update, None jika rilis penuh
    size: int
    sha256: str

    def patch_applies_to(self, version):
        return bool(self.file and self.base_version) and not is_newer(self.base_version, version)


def parse_version(version):
    parts = [int(part) for part in version.split(".")]
    return tuple(parts + [0] * (4 - len(parts)))


def is_newer(candidate, current):
    return parse_version(candidate) > parse_version(current)


def _open(url):
    request = urllib.request.Request(
        url, headers={"User-Agent": f"{config.APP_NAME}-Updater/{APP_VERSION}"}
    )
    return urllib.request.urlopen(request, timeout=NETWORK_TIMEOUT)


def _parse_manifest(raw):
    try:
        data = json.loads(raw)
        version = str(data["version"])
        file = data.get("file") or None
        base_version = data.get("base_version") or None
        size = int(data.get("size") or 0)
        sha256 = str(data.get("sha256") or "").lower()
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise UpdateError("Informasi update di server tidak valid.") from e

    valid = (
        VERSION_PATTERN.match(version)
        and (base_version is None or VERSION_PATTERN.match(str(base_version)))
        and (file is None or (INSTALLER_NAME_PATTERN.match(file) and size > 0 and len(sha256) == 64))
    )
    if not valid:
        raise UpdateError("Informasi update di server tidak valid.")

    return UpdateInfo(
        version=version,
        notes=str(data.get("notes") or ""),
        published=str(data.get("published") or ""),
        base_version=base_version,
        file=file,
        size=size,
        sha256=sha256,
    )


def check_for_update():
    """Kembalikan UpdateInfo jika ada versi lebih baru, None jika sudah terbaru."""
    try:
        with _open(config.UPDATE_MANIFEST_URL) as response:
            raw = response.read(MANIFEST_MAX_BYTES + 1)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise UpdateError("Belum ada rilis yang dipublikasikan.") from e
        raise UpdateError(f"Server update merespons dengan kode {e.code}.") from e
    except OSError as e:
        raise UpdateError("Tidak dapat terhubung ke server update. Periksa koneksi internet Anda.") from e

    if len(raw) > MANIFEST_MAX_BYTES:
        raise UpdateError("Informasi update di server tidak valid.")

    info = _parse_manifest(raw)
    return info if is_newer(info.version, APP_VERSION) else None


# =========================
# DOWNLOAD
# =========================
def _download_dir():
    # LocalAppData hanya bisa ditulis oleh pengguna ini, jadi installer yang
    # sudah diverifikasi tidak bisa ditukar proses milik pengguna lain.
    root = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(root) / config.APP_NAME / "updates"


def clear_downloads():
    shutil.rmtree(_download_dir(), ignore_errors=True)


def download_update(info, on_progress, is_cancelled):
    """
    Unduh installer update dan verifikasi. Kembalikan path-nya.
    on_progress(bytes_selesai, total); is_cancelled() -> bool.
    """
    clear_downloads()
    folder = _download_dir()
    folder.mkdir(parents=True, exist_ok=True)

    target = folder / info.file
    url = config.UPDATE_DOWNLOAD_URL.format(version=info.version, file=info.file)
    digest = hashlib.sha256()
    received = 0

    try:
        with _open(url) as response, open(target, "wb") as output:
            while True:
                if is_cancelled():
                    raise UpdateCancelled()
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                on_progress(received, info.size)
    except UpdateCancelled:
        clear_downloads()
        raise
    except urllib.error.HTTPError as e:
        clear_downloads()
        raise UpdateError(f"Unduhan gagal (kode {e.code}).") from e
    except OSError as e:
        clear_downloads()
        raise UpdateError(f"Unduhan gagal: {e}") from e

    if received != info.size or digest.hexdigest() != info.sha256:
        clear_downloads()
        raise UpdateError("File yang diunduh rusak (checksum tidak cocok). Silakan coba lagi.")

    return target


# =========================
# INSTALL
# =========================
def install_dir():
    return Path(sys.executable).parent


def can_self_install():
    """Hanya aplikasi hasil installer yang bisa memasang update sendiri."""
    return config.IS_FROZEN and any(install_dir().glob("unins*.exe"))


def _needs_admin():
    try:
        with tempfile.TemporaryFile(dir=install_dir()):
            return False
    except OSError:
        return True


def launch_installer(installer):
    """Jalankan installer tanpa menunggu; pemanggil harus segera menutup aplikasi."""
    arguments = [
        str(installer),
        "/SILENT",
        "/NORESTART",
        f"/DIR={install_dir()}",
        "/ALLUSERS" if _needs_admin() else "/CURRENTUSER",
    ]

    subprocess.Popen(
        arguments,
        close_fds=True,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
    )
