"""
Device that training runs on, chosen by SplatForge through SPLATFORGE_DEVICE:
"cuda" (normal mode, default) or "cpu" (slow mode).
"""

import os

DEVICE = os.environ.get("SPLATFORGE_DEVICE", "cuda")
USE_CPU = DEVICE == "cpu"
