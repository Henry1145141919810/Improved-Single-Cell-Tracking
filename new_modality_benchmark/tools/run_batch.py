"""A6 batch driver: one tracker process per sequence, in parallel, each with its own RUNS_DIR, a time limit and a
timing log. Usage (from code): run_batch(seq_dirs, cfg_dir, out_root, workers, timeout_s)."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
PY = next((p for p in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python") if p.exists()),
          Path(sys.executable))


def run_one(seq_dir, cfg_dir, out_root, timeout_s, save_online=True):
    seq_dir, cfg_dir, out_root = Path(seq_dir).resolve(), Path(cfg_dir).resolve(), Path(out_root).resolve()
    run_dir = out_root / seq_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("FRAME_CACHE_DIR", "LOAD_ONLINE", "N_FRAMES", "START_FRAME",
                                                            "TRACE", "SAVE_PRESTITCH", "SAVE_PRE_EP", "ONLINE_ONLY")}
    env.update(PYTHONDONTWRITEBYTECODE="1", FAST2="1", TRACK_FRAMES=str(seq_dir), TRACK_RAW_FRAMES=str(seq_dir),
               DETECTOR_CONFIG=str(cfg_dir / "detector.json"), PORT_SPEC=str(cfg_dir / "port_spec.json"),
               RUNS_DIR=str(run_dir), SAVE_ONLINE="1" if save_online else "0")
    t0 = time.time()
    log = run_dir / "run.log"
    with open(log, "w", encoding="utf-8") as fh:
        try:
            p = subprocess.run([str(PY), "win_entry.py", "port"], cwd=str(CODE), env=env, stdout=fh,
                               stderr=subprocess.STDOUT, timeout=timeout_s)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    dt = time.time() - t0
    ok = code == 0 and (run_dir / "port" / "all_track_points.csv").exists()
    rec = {"seq": seq_dir.name, "exit": code, "ok": ok, "seconds": round(dt, 1)}
    if not ok:
        rec["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-1500:]
    return rec


def run_batch(seq_dirs, cfg_dir, out_root, workers=8, timeout_s=1800):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(lambda d: run_one(d, cfg_dir, out_root, timeout_s), seq_dirs))
    summary = {"cfg_dir": str(cfg_dir), "wall_seconds": round(time.time() - t0, 1),
               "cpu_seconds_sum": round(sum(r["seconds"] for r in recs), 1), "n": len(recs),
               "failed": [r["seq"] for r in recs if not r["ok"]], "runs": recs}
    (out_root / "batch_timing.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":
    cfg, out = sys.argv[1], sys.argv[2]
    seqs = sys.argv[3:]
    s = run_batch(seqs, cfg, out)
    print(json.dumps({k: v for k, v in s.items() if k != "runs"}, indent=1))
