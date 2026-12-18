MIN_FPS = 1
MAX_FPS = 30


def validate_fps(fps):
    if fps < MIN_FPS or fps > MAX_FPS:
        raise ValueError(f"FPS harus antara {MIN_FPS} sampai {MAX_FPS}")

    return True
