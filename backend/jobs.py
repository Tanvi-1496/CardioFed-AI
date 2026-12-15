"""Start training runs in a separate process, one at a time."""

import subprocess
import sys
import threading

from cardiofed import paths, tracking
from cardiofed.config import RunConfig
from cardiofed.runner import new_run_id


class TrainingJobs:
    def __init__(self):
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None

    @property
    def busy(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, config: RunConfig) -> str:
        with self._lock:
            if self.busy:
                raise RuntimeError("a training run is already in progress")
            run_id = new_run_id(config)
            command = [sys.executable, "-m", "cardiofed", "train", "--run-id", run_id]
            for key, value in config.to_dict().items():
                if value is not None:
                    command += [f"--{key.replace('_', '-')}", str(value)]
            process = subprocess.Popen(
                command,
                cwd=paths.ROOT,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._process = process
        threading.Thread(target=self._watch, args=(process, run_id), daemon=True).start()
        return run_id

    @staticmethod
    def _watch(process: subprocess.Popen, run_id: str) -> None:
        """Mark the run as failed if its process dies without recording a result."""
        if process.wait() != 0:
            tracking.fail_run(run_id, f"the training process exited with code {process.returncode}")

    def stop(self) -> None:
        if self.busy:
            self._process.terminate()
