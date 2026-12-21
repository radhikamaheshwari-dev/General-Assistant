"""Run code that a model wrote, in a separate, restricted process (R12).

run_code() puts the uploaded file and the code in a fresh temporary folder, starts agent/sandbox_runner.py as its own process
(empty environment, one thread, a time limit), and returns what the code printed. The folder is deleted afterwards.
See sandbox_runner.py for what the code may and may not do.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

RUNNER = Path(__file__).with_name("sandbox_runner.py")
MAX_OUTPUT = 4000                     # characters of output given back to the model


def run_code(code: str, data: bytes, data_name: str, timeout: int = 20, memory_mb: int = 2048) -> str:
    """Returns the printed output. Raises ValueError with a plain message if the code is refused, fails or takes too long."""
    suffix = Path(data_name).suffix.lower()
    with tempfile.TemporaryDirectory(prefix="sandbox_") as folder:
        (Path(folder) / f"data{suffix}").write_bytes(data)       # the code never sees the user's file name or any path
        (Path(folder) / "code.py").write_text(code)
        env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            done = subprocess.run([sys.executable, "-I", str(RUNNER), folder, f"data{suffix}", str(timeout), str(memory_mb)],
                                  cwd=folder, env=env, capture_output=True, text=True, timeout=timeout + 5)
        except subprocess.TimeoutExpired:
            raise ValueError(f"The code took longer than {timeout} seconds and was stopped. Use a simpler calculation.")
    if done.returncode != 0:
        error = done.stderr.strip().splitlines()[-1:] or [f"the process stopped (exit code {done.returncode})"]
        if done.returncode < 0 or not done.stderr.strip():       # killed by a signal: the CPU limit
            error = [f"The code was stopped (more than {timeout} seconds of computing, or too much memory)."]
        raise ValueError(error[0][:1500])
    out = done.stdout
    if not out.strip():
        return "The code ran but printed nothing. Use print(...) to show the result."
    return out if len(out) <= MAX_OUTPUT else out[:MAX_OUTPUT] + f"\n... (output cut after {MAX_OUTPUT} characters: print less, for example only the summary)"