"""
Entry point of SplatForge3DWorker.exe (frozen build only).

The installed app has no Python interpreter, so GaussianService launches
this exe instead of `python train.py`. It runs the bundled
tools/gaussian/train.py with the torch + CUDA rasterizer packed by
PyInstaller. Arguments are passed straight through to train.py.
"""

import argparse  # noqa: F401
import json  # noqa: F401
import os
import random  # noqa: F401
import runpy
import socket  # noqa: F401
import sys
import uuid  # noqa: F401

# Imported here so PyInstaller bundles what train.py needs; train.py
# itself is loaded from tools/gaussian at runtime and not analysed.
import cv2  # noqa: F401
import numpy  # noqa: F401
import torch  # noqa: F401
import plyfile  # noqa: F401
import tqdm  # noqa: F401
import PIL.Image  # noqa: F401

# CUDA-only packages. They still get bundled, PyInstaller does not evaluate
# the condition, but the slow (CPU) mode must never load them.
if os.environ.get("SPLATFORGE_DEVICE") != "cpu":
    import simple_knn._C  # noqa: F401
    import diff_gaussian_rasterization  # noqa: F401
    import fused_ssim  # noqa: F401

from core.config import GAUSSIAN_PATH


def main():

    train_script = GAUSSIAN_PATH / "train.py"

    sys.path.insert(0, str(GAUSSIAN_PATH))
    os.chdir(GAUSSIAN_PATH)

    sys.argv = [str(train_script)] + sys.argv[1:]

    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
