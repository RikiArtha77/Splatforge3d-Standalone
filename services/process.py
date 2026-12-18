import os
import subprocess
import threading
from collections import deque


class PipelineError(Exception):

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = list(details or [])

    def __str__(self):
        text = super().__str__()
        if self.details:
            text += "\n\nLast output:\n" + "\n".join(self.details)
        return text


class PipelineCancelled(Exception):
    pass


class ProcessRunner:
    """
    Runs external tools one at a time, streams their output line by line,
    raises PipelineError on a non-zero exit code and can be cancelled
    from another thread.
    """

    def __init__(self):
        self._process = None
        self._cancelled = False
        self._lock = threading.Lock()

    @property
    def cancelled(self):
        return self._cancelled

    def check_cancelled(self):
        if self._cancelled:
            raise PipelineCancelled()

    def cancel(self):

        with self._lock:
            self._cancelled = True
            process = self._process

        if process and process.poll() is None:
            process.kill()

    def run(self, command, name, cwd=None, env=None):

        self.check_cancelled()

        # Without this every console tool flashes a terminal window
        # when launched from the windowed (no console) build.
        # Below-normal priority: FFmpeg, COLMAP and training still use every
        # idle core, but Windows serves the app window, the browser etc.
        # first, so the computer stays usable while a video is processed.
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS

        try:
            process = subprocess.Popen(
                [str(part) for part in command],
                cwd=str(cwd) if cwd else None,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as e:
            raise PipelineError(f"{name} could not be started: {e}")

        with self._lock:
            self._process = process

        tail = deque(maxlen=25)

        try:
            # text mode splits on "\r" too, so tqdm / ffmpeg progress
            # updates arrive as separate lines
            for line in process.stdout:
                line = line.rstrip()
                if not line:
                    continue
                tail.append(line)
                yield line

            return_code = process.wait()

        finally:
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            with self._lock:
                self._process = None

        self.check_cancelled()

        if return_code != 0:
            raise PipelineError(
                f"{name} failed (exit code {return_code}).",
                tail
            )
