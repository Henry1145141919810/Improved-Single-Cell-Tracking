"""Entry point: python win_entry.py <variant> [<variant> ...]

run_experiments.py has no __main__ guard, and multiprocessing on Windows starts workers with spawn, which re-imports
the main module. This file is the guarded main module; it runs run_experiments.py under another module name, so the
workers import only this file and run nothing.

Environment variables: TRACK_FRAMES, TRACK_RAW_FRAMES, RUNS_DIR, N_FRAMES, START_FRAME, FRAME_WORKERS, SR_WORKERS.
"""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python win_entry.py <variant> [<variant> ...]   e.g. python win_entry.py v7")
    root = Path(__file__).resolve().parent
    sys.argv = [str(root / "run_experiments.py")] + sys.argv[1:]
    runpy.run_path(str(root / "run_experiments.py"), run_name="run_experiments_entry")
