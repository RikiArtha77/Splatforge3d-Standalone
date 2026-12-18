import hashlib
import io
import json
import urllib.error

import pytest

import core.config as config
import services.update_service as update
from services.update_service import UpdateCancelled, UpdateError, UpdateInfo


INSTALLER = b"isi installer palsu" * 1000
INSTALLER_SHA = hashlib.sha256(INSTALLER).hexdigest()


def manifest(**changes):
    data = {
        "version": "1.2.0",
        "notes": "Perbaikan",
        "published": "2026-12-01",
        "base_version": "1.0.0",
        "file": "SplatForge3D-Update.exe",
        "size": len(INSTALLER),
        "sha256": INSTALLER_SHA.upper(),
    }
    data.update(changes)
    return json.dumps(data).encode()


def http_error(code):
    return urllib.error.HTTPError("https://contoh", code, "error", {}, None)


@pytest.fixture(autouse=True)
def current_version(monkeypatch):
    monkeypatch.setattr(update, "APP_VERSION", "1.1.0")


@pytest.fixture
def server(monkeypatch):
    """Ganti _open: kembalikan isi/exception yang diatur tes, catat URL-nya."""

    class Server:
        body = b""
        error = None
        urls = []

    def fake_open(url):
        Server.urls.append(url)
        if Server.error:
            raise Server.error
        return io.BytesIO(Server.body)

    monkeypatch.setattr(update, "_open", fake_open)
    return Server


@pytest.fixture
def download_root(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    return tmp_path / config.APP_NAME / "updates"


class TestVersions:

    @pytest.mark.parametrize("candidate, current, newer", [
        ("1.2.0", "1.1.0", True),
        ("1.10", "1.9.9", True),
        ("1.1", "1.1.0", False),
        ("1.0.9", "1.1.0", False),
    ])
    def test_is_newer(self, candidate, current, newer):
        assert update.is_newer(candidate, current) is newer

    def test_parse_version_pads_to_four(self):
        assert update.parse_version("1.2") == (1, 2, 0, 0)

    def test_patch_applies_to(self):
        info = update._parse_manifest(manifest())
        assert info.patch_applies_to("1.1.0")
        assert not info.patch_applies_to("0.9.0")

        full = update._parse_manifest(manifest(file=None, base_version=None))
        assert not full.patch_applies_to("1.1.0")


class TestCheckForUpdate:

    def test_newer_version(self, server):
        server.body = manifest()

        info = update.check_for_update()

        assert info.version == "1.2.0"
        assert info.sha256 == INSTALLER_SHA      # dinormalkan ke huruf kecil
        assert server.urls == [config.UPDATE_MANIFEST_URL]

    def test_already_latest(self, server):
        server.body = manifest(version="1.1.0")
        assert update.check_for_update() is None

    @pytest.mark.parametrize("body", [
        b"bukan json",
        b"[]",
        manifest(version="v1.2"),
        manifest(base_version="satu"),
        manifest(file="../jahat.exe"),
        manifest(size=0),
        manifest(sha256="pendek"),
    ])
    def test_invalid_manifest(self, server, body):
        server.body = body
        with pytest.raises(UpdateError, match="tidak valid"):
            update.check_for_update()

    def test_manifest_too_large(self, server, monkeypatch):
        monkeypatch.setattr(update, "MANIFEST_MAX_BYTES", 10)
        server.body = manifest()
        with pytest.raises(UpdateError, match="tidak valid"):
            update.check_for_update()

    @pytest.mark.parametrize("error, message", [
        (http_error(404), "Belum ada rilis"),
        (http_error(500), "kode 500"),
        (urllib.error.URLError("offline"), "Periksa koneksi internet"),
    ])
    def test_network_errors(self, server, error, message):
        server.error = error
        with pytest.raises(UpdateError, match=message):
            update.check_for_update()


class TestDownload:

    @pytest.fixture
    def info(self):
        return update._parse_manifest(manifest())

    def test_download_and_verify(self, server, download_root, info, monkeypatch):
        monkeypatch.setattr(update, "CHUNK_SIZE", 4096)
        server.body = INSTALLER
        progress = []

        path = update.download_update(info, lambda done, total: progress.append(done), lambda: False)

        assert path == download_root / "SplatForge3D-Update.exe"
        assert path.read_bytes() == INSTALLER
        assert progress[-1] == len(INSTALLER)
        assert len(progress) > 1
        assert server.urls[0].endswith("/v1.2.0/SplatForge3D-Update.exe")

    def test_checksum_mismatch(self, server, download_root, info):
        server.body = INSTALLER[:-1] + b"X"
        with pytest.raises(UpdateError, match="checksum"):
            update.download_update(info, lambda *a: None, lambda: False)
        assert not download_root.exists()

    def test_cancelled(self, server, download_root, info):
        server.body = INSTALLER
        with pytest.raises(UpdateCancelled):
            update.download_update(info, lambda *a: None, lambda: True)
        assert not download_root.exists()

    @pytest.mark.parametrize("error, message", [
        (http_error(403), "kode 403"),
        (urllib.error.URLError("putus"), "Unduhan gagal"),
    ])
    def test_network_errors(self, server, download_root, info, error, message):
        server.error = error
        with pytest.raises(UpdateError, match=message):
            update.download_update(info, lambda *a: None, lambda: False)


class TestInstall:

    def test_cannot_self_install_from_source(self, monkeypatch):
        monkeypatch.setattr(config, "IS_FROZEN", False)
        assert not update.can_self_install()

    def test_self_install_needs_uninstaller(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "IS_FROZEN", True)
        monkeypatch.setattr(update, "install_dir", lambda: tmp_path)
        assert not update.can_self_install()

        (tmp_path / "unins000.exe").write_bytes(b"")
        assert update.can_self_install()

    @pytest.mark.parametrize("writable, scope", [(True, "/CURRENTUSER"), (False, "/ALLUSERS")])
    def test_launch_installer(self, monkeypatch, tmp_path, writable, scope):
        folder = tmp_path if writable else tmp_path / "tidak_ada"
        monkeypatch.setattr(update, "install_dir", lambda: folder)
        launched = []
        monkeypatch.setattr(update.subprocess, "Popen", lambda args, **kw: launched.append(args))

        update.launch_installer(tmp_path / "setup.exe")

        [arguments] = launched
        assert arguments[1:3] == ["/SILENT", "/NORESTART"]
        assert arguments[3] == f"/DIR={folder}"
        assert arguments[4] == scope

    def test_install_dir_is_exe_folder(self):
        import sys
        from pathlib import Path
        assert update.install_dir() == Path(sys.executable).parent


def test_update_info_is_frozen():
    info = UpdateInfo("1.0", "", "", None, None, 0, "")
    with pytest.raises(AttributeError):
        info.version = "2.0"
