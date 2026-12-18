import shutil
from core.config import FRAMES_DIR, SPARSE_DIR, DENSE_DIR, OUTPUT_DIR


def clean_workspace():
    folders = [FRAMES_DIR, SPARSE_DIR, DENSE_DIR, OUTPUT_DIR]

    for folder in folders:
        if folder.exists():
            shutil.rmtree(folder)

        folder.mkdir(parents=True, exist_ok=True)