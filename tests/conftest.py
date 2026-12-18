"""
Alat bantu bersama untuk semua tes.

FakeRunner menggantikan ProcessRunner: tidak ada FFmpeg, COLMAP atau
train.py yang benar-benar dijalankan. Setiap tes memberi `handler` yang
mengembalikan baris output palsu (dan boleh membuat file, seolah-olah
alat aslinya yang menulis).
"""

import pytest

import core.project
from core.project import Project


class FakeRunner:

    def __init__(self, handler=None):
        self.handler = handler or (lambda command, name: [])
        self.calls = []

    def run(self, command, name, cwd=None, env=None):
        command = [str(part) for part in command]
        self.calls.append({"command": command, "name": name, "cwd": cwd, "env": env})
        yield from self.handler(command, name)

    def commands(self, name_part):
        return [c["command"] for c in self.calls if name_part in c["name"]]


class FakeReport:
    """Mencatat semua yang biasanya dikirim Reporter ke GUI."""

    def __init__(self, live_preview=False):
        self.live_preview = live_preview
        self.logs = []
        self.statuses = []
        self.stages = []
        self.fractions = []
        self.previews = []

    def log(self, text):
        self.logs.append(text)

    def status(self, text):
        self.statuses.append(text)

    def stage(self, name, start, end=None):
        self.stages.append(name)

    def fraction(self, value):
        self.fractions.append(value)

    def preview(self, update):
        if update is not None:
            self.previews.append(update)

    def logged(self, part):
        return any(part in line for line in self.logs)


@pytest.fixture
def projects_dir(tmp_path, monkeypatch):
    """Arahkan folder projects/ ke folder sementara agar workspace asli bersih."""
    folder = tmp_path / "projects"
    folder.mkdir()
    monkeypatch.setattr(core.project, "PROJECTS_DIR", folder)
    return folder


@pytest.fixture
def project(projects_dir):
    return Project.create("video_uji.mp4", "proyek_uji")


@pytest.fixture
def report():
    return FakeReport()


@pytest.fixture
def fake_tool(tmp_path):
    """File kosong yang dipakai sebagai pengganti ffmpeg.exe / colmap.exe."""
    path = tmp_path / "tool.exe"
    path.write_bytes(b"")
    return path
