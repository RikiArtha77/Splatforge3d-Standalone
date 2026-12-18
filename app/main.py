import os
import sys

# Windowed (no console) builds have no stdout/stderr; libraries that
# print or warn would crash on None.
for _name in ("stdout", "stderr"):
    if getattr(sys, _name) is None:
        setattr(sys, _name, open(os.devnull, "w"))

import ctypes

from PyQt6.QtWidgets import QApplication
from app import theme
from app.window import MainWindow
from core.config import APP_MUTEX


def main():

    # Selama mutex ini ada, installer update menunggu aplikasi tertutup.
    # Windows melepasnya otomatis saat proses berakhir.
    ctypes.windll.kernel32.CreateMutexW(None, False, APP_MUTEX)

    app = QApplication(sys.argv)
    app.setApplicationName("SplatForge3D")
    theme.apply_app_font(app)

    window = MainWindow()
    window.show()

    # "Open with": a .ply opens in the preview, a video is preselected
    if len(sys.argv) > 1:
        window.open_path(sys.argv[1])

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
