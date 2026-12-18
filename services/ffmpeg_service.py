import re
import shutil
import time

import numpy as np

from core.config import FFMPEG_PATH, MIN_FRAMES
from core.live_preview import PreviewUpdate
from services.process import PipelineError


# Sharp frame selection: the video is sampled OVERSAMPLE times denser than
# the requested fps and only the sharpest frame of every group is kept.
# Blurry frames (hand shake, fast pans) hurt COLMAP's matching and leave the
# Gaussians soft, so this is one of the cheapest quality wins there is.
OVERSAMPLE = 3
MAX_CANDIDATE_FPS = 30
# long side of the grayscale copy used to measure sharpness
ANALYSIS_SIZE = 640

CANDIDATE_DIR_NAME = "frame_candidates"
RAW_SIZE_PATTERN = re.compile(r"Video: rawvideo.*?, (\d+)x(\d+)")


def oversample_factor(fps):
    """How many candidates per kept frame (1 = no selection)."""
    if fps * OVERSAMPLE <= MAX_CANDIDATE_FPS:
        return OVERSAMPLE
    return max(1, MAX_CANDIDATE_FPS // max(int(fps), 1))


def long_side_scale(size):
    return (
        f"scale='if(gte(iw,ih),min({size},iw),-2)'"
        f":'if(gte(iw,ih),-2,min({size},ih))'"
    )


def sharpness_scores(raw_path, width, height):
    """Variance of the Laplacian of every frame in a raw gray8 file."""

    frame_bytes = width * height
    count = raw_path.stat().st_size // frame_bytes
    if count == 0:
        return np.zeros(0)

    frames = np.memmap(raw_path, dtype=np.uint8, mode="r", shape=(count, height, width))
    scores = np.empty(count)

    try:
        for i in range(count):
            f = frames[i].astype(np.float32)
            lap = (
                4.0 * f[1:-1, 1:-1]
                - f[:-2, 1:-1] - f[2:, 1:-1]
                - f[1:-1, :-2] - f[1:-1, 2:]
            )
            scores[i] = lap.var()
    finally:
        # release the mapping so Windows lets us delete the file
        frames._mmap.close()
        del frames

    return scores


def pick_sharpest(scores, group):
    """Index of the sharpest candidate in each run of `group` candidates."""
    return [
        start + int(np.argmax(scores[start:start + group]))
        for start in range(0, len(scores), group)
    ]


class FFmpegService:

    def __init__(self, runner):
        self.runner = runner

    def extract_frames(self, video_path, output_dir, report, fps, max_frame_size):

        if not FFMPEG_PATH.exists():
            raise PipelineError(f"FFmpeg not found: {FFMPEG_PATH}")

        # Keep the long side <= max_frame_size: COLMAP gets much slower on
        # 4K frames and train.py rescales anything above 1.6K anyway.
        scale = long_side_scale(max_frame_size)
        group = oversample_factor(fps)

        if group > 1:
            self._extract_sharpest(video_path, output_dir, report, fps, group, scale)
        else:
            self._extract(video_path, output_dir, report, fps, scale)

        frames = sorted(output_dir.glob("frame_*.png"))

        if len(frames) < MIN_FRAMES:
            raise PipelineError(
                f"Only {len(frames)} frames were extracted (need at least "
                f"{MIN_FRAMES}). Use a longer video or a higher FPS value."
            )

        report.log(f"Extracted {len(frames)} frames")

        return len(frames)

    # =========================
    # PLAIN
    # =========================
    def _extract(self, video_path, output_dir, report, fps, scale):

        command = [
            FFMPEG_PATH,
            "-hide_banner",
            "-y",
            "-i", video_path,
            "-vf", f"fps={fps},{scale}",
            output_dir / "frame_%05d.png",
        ]

        self._run(command, "FFmpeg", output_dir, report)

    # =========================
    # SHARPEST OF EACH GROUP
    # =========================
    def _extract_sharpest(self, video_path, output_dir, report, fps, group, scale):
        """
        One decode, two outputs: full-size candidate PNGs and a small gray
        copy of the same frames for scoring. The sharpest candidate of every
        group is moved into output_dir, the rest is deleted.
        """

        work_dir = output_dir.parent / CANDIDATE_DIR_NAME
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True)
        raw_path = work_dir / "sharpness.raw"

        graph = (
            f"[0:v]fps={fps * group},split=2[full][small];"
            f"[full]{scale}[frames];"
            f"[small]{long_side_scale(ANALYSIS_SIZE)},format=gray[gray]"
        )

        command = [
            FFMPEG_PATH,
            "-hide_banner",
            "-y",
            "-i", video_path,
            "-filter_complex", graph,
            "-map", "[frames]", work_dir / "cand_%05d.png",
            "-map", "[gray]", "-f", "rawvideo", raw_path,
        ]

        try:
            size = self._run(command, "FFmpeg", work_dir, report, watch_size=True)

            candidates = sorted(work_dir.glob("cand_*.png"))
            scores = sharpness_scores(raw_path, *size) if size else np.zeros(0)

            if len(scores) != len(candidates) or len(candidates) == 0:
                # should not happen; fall back to evenly spaced frames
                report.log(
                    f"[WARNING] Sharp frame selection skipped "
                    f"({len(candidates)} frames, {len(scores)} scores)"
                )
                selected = list(range(0, len(candidates), group))
            else:
                selected = pick_sharpest(scores, group)
                report.log(
                    f"Sharp frame selection: {len(selected)} of {len(candidates)} "
                    f"candidates kept (median sharpness {np.median(scores[selected]):.0f} "
                    f"vs {np.median(scores):.0f} for all)"
                )

            for number, index in enumerate(selected, start=1):
                shutil.move(str(candidates[index]), str(output_dir / f"frame_{number:05d}.png"))

        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    # =========================
    # HELPERS
    # =========================
    def _run(self, command, name, preview_dir, report, watch_size=False):
        """Runs ffmpeg with progress/preview; returns the raw output size if asked."""

        last_preview = 0.0
        size = None

        for line in self.runner.run(command, name):
            match = re.match(r"frame=\s*(\d+)", line)
            if match:
                report.status(f"Extracting frames: {match.group(1)}")

                # the frame mosaic grows while ffmpeg works
                if report.live_preview and not watch_size and time.time() - last_preview > 1.5:
                    last_preview = time.time()
                    report.preview(PreviewUpdate(
                        kind="frames",
                        title="Mengekstrak frame",
                        detail=f"{match.group(1)} frame",
                        path=preview_dir,
                    ))
                continue

            if watch_size:
                found = RAW_SIZE_PATTERN.search(line)
                if found:
                    size = int(found.group(1)), int(found.group(2))

            report.log(line)

        return size
