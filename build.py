"""
Membuat rilis untuk pengguna. Semua file yang perlu diunggah masuk ke release/.

  python build.py --notes "..."           Rilis PENUH: installer lengkap.
                                          Sekaligus menyimpan installer/baseline.json
                                          sebagai acuan update berikutnya.

  python build.py --patch --notes "..."   Rilis UPDATE: installer kecil yang hanya
                                          berisi file yang berubah sejak baseline.

Nomor versi diambil dari core/version.py.
Jalankan dari venv developer:  venv\\Scripts\\python build.py
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from core.version import APP_VERSION

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "dist" / "SplatForge3D"
PATCH_DIR = ROOT / "dist" / "patch"
RELEASE_DIR = ROOT / "release"
BASELINE_PATH = ROOT / "installer" / "baseline.json"
REMOVED_LIST_PATH = ROOT / "installer" / "patch_removed.generated.iss"

ISCC_CANDIDATES = [
    shutil.which("iscc"),
    os.path.expandvars(r"%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"),
    os.path.expandvars(r"%ProgramFiles%\Inno Setup 6\ISCC.exe"),
    os.path.expandvars(r"%LocalAppData%\Programs\Inno Setup 6\ISCC.exe"),
]


def run(command):
    print(">", " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], cwd=ROOT, check=True)


def version_tuple(version):
    return tuple(int(part) for part in version.split("."))


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_app():

    print("Cleaning old build...")

    for folder in ["build", "dist"]:
        shutil.rmtree(ROOT / folder, ignore_errors=True)

    print("Building app with PyInstaller...")

    run([sys.executable, "-m", "PyInstaller", "main.spec", "--noconfirm", "--clean"])

    for exe in ["SplatForge3D.exe", "SplatForge3DWorker.exe"]:
        if not (APP_DIR / exe).exists():
            sys.exit(f"Build failed: {exe} missing")

    print(f"App folder ready: {APP_DIR}")


def find_iscc():
    return next((c for c in ISCC_CANDIDATES if c and Path(c).exists()), None)


def require_iscc():
    iscc = find_iscc()
    if iscc is None:
        sys.exit("Inno Setup not found. Install it with: winget install JRSoftware.InnoSetup")
    return iscc


def app_manifest():
    """Sidik jari (SHA-256) tiap file di folder aplikasi."""
    return {
        path.relative_to(APP_DIR).as_posix(): sha256_of(path)
        for path in sorted(APP_DIR.rglob("*"))
        if path.is_file()
    }


def reset_release_dir():
    shutil.rmtree(RELEASE_DIR, ignore_errors=True)
    RELEASE_DIR.mkdir()


def write_update_json(notes, base_version, installer=None):
    """update.json adalah file yang dibaca aplikasi untuk mengetahui rilis terbaru."""
    data = {
        "version": APP_VERSION,
        "published": date.today().isoformat(),
        "notes": notes,
        "base_version": base_version,
        "file": installer.name if installer else None,
        "size": installer.stat().st_size if installer else 0,
        "sha256": sha256_of(installer) if installer else "",
    }

    with open(RELEASE_DIR / "update.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def print_next_steps():
    print(f"\nDONE. Files to upload are in {RELEASE_DIR}:")
    for path in sorted(RELEASE_DIR.iterdir()):
        print(f"  {path.name}  ({path.stat().st_size / (1024 * 1024):.1f} MB)")
    print(f"\nCreate a GitHub release with tag v{APP_VERSION} and upload ALL of the files above.")


# =========================
# RILIS PENUH
# =========================
def build_full(notes):

    build_app()

    iscc = find_iscc()
    if iscc is None:
        print(
            "\nInno Setup not found, skipping installer.\n"
            "Install it (winget install JRSoftware.InnoSetup) and run build.py again."
        )
        return

    print("Building installer with Inno Setup...")

    reset_release_dir()
    run([iscc, f"/DAppVersion={APP_VERSION}", f"/O{RELEASE_DIR}", ROOT / "installer" / "SplatForge3D.iss"])

    print("Saving baseline manifest...")

    with open(BASELINE_PATH, "w", encoding="utf-8") as f:
        json.dump({"version": APP_VERSION, "files": app_manifest()}, f, indent=0)

    write_update_json(notes, base_version=APP_VERSION)
    print_next_steps()


# =========================
# RILIS UPDATE
# =========================
def build_patch(notes):

    iscc = require_iscc()

    if not BASELINE_PATH.exists():
        sys.exit("installer/baseline.json not found. Build a full release first: python build.py")

    with open(BASELINE_PATH, encoding="utf-8") as f:
        baseline = json.load(f)

    if version_tuple(APP_VERSION) <= version_tuple(baseline["version"]):
        sys.exit(f"Raise APP_VERSION in core/version.py above {baseline['version']} first.")

    build_app()

    current = app_manifest()
    changed = [path for path, digest in current.items() if baseline["files"].get(path) != digest]
    removed = [path for path in baseline["files"] if path not in current]

    if not changed and not removed:
        sys.exit("Nothing changed since the baseline, no update to build.")

    print(f"{len(changed)} changed file(s), {len(removed)} removed file(s) since {baseline['version']}:")
    for path in changed:
        print(f"  {path}")

    shutil.rmtree(PATCH_DIR, ignore_errors=True)
    for path in changed:
        target = PATCH_DIR / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(APP_DIR / path, target)

    with open(REMOVED_LIST_PATH, "w", encoding="utf-8") as f:
        for path in removed:
            f.write(f'Type: files; Name: "{{app}}\\{path.replace("/", chr(92))}"\n')

    reset_release_dir()
    output_name = f"SplatForge3D-Update-{APP_VERSION}"
    run([
        iscc,
        f"/DAppVersion={APP_VERSION}",
        f"/DPatchDir={PATCH_DIR}",
        f"/DOutputName={output_name}",
        f"/O{RELEASE_DIR}",
        ROOT / "installer" / "SplatForge3D-Patch.iss",
    ])

    write_update_json(notes, base_version=baseline["version"], installer=RELEASE_DIR / f"{output_name}.exe")
    print_next_steps()


def main():

    parser = argparse.ArgumentParser(description="Build a SplatForge3D release.")
    parser.add_argument("--patch", action="store_true", help="build a small update instead of a full installer")
    parser.add_argument("--notes", default="", help="release notes shown to users")
    args = parser.parse_args()

    print(f"Version {APP_VERSION}")

    if args.patch:
        build_patch(args.notes)
    else:
        build_full(args.notes)


if __name__ == "__main__":
    main()
