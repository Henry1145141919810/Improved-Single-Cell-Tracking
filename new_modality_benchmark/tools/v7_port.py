"""V7 (r5_final_strong) on the new-modality benchmark: config writer and batch runner for code_v7/.

Configs reuse P3-lite unchanged (same rescaled fields and factors as the V5 run); only the base variant and the
V7-specific overrides differ. The V5 tools and records are not touched.

Usage:
  v7_port.py make <label> <scales.json> <k> <ghost 0/1>          -> configs/nudt_v7/<label>/
  v7_port.py run  <label> <tuning|test|codes,...> <run_label> [workers]  -> runs/nudt_v7/<run_label>/ + eval.json
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import p3lite as P

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code_v7"
PY = next((p for p in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python") if p.exists()),
          Path(sys.executable))
CFG_ROOT = ROOT / "configs" / "nudt_v7"
RUN_ROOT = ROOT / "runs" / "nudt_v7"
BASE = "r5_final_strong"
# The reported V7 result ran the Tier-2A dim bridge only; the residual dim-track stage (Tier-2B) was not part of it.
V7_OVERRIDES = {"offline_dim_cfg": {"track_residual": False}}
NUDT_RULES = dict(det_overrides={"enable_tiny_boundary_ellipse_filter": False}, min_area=2)


def make(label, scales, k, ghost, rules=None, frozen_scale=None, root=CFG_ROOT):
    det_json, spec = P.build(scales, k, ghost, **(NUDT_RULES if rules is None else rules))
    spec["base"] = BASE
    spec.update(json.loads(json.dumps(V7_OVERRIDES)))
    if frozen_scale is not None:
        spec["frozen_scale"] = {"L": float(frozen_scale["L"]), "v0": float(frozen_scale["v0"])}
    spec["provenance"]["v7"] = {"base": BASE, "overrides": V7_OVERRIDES,
                                "env": {"RECORD_SHAPE": "1", "PATCH_SCALE_FREE": "1",
                                        "SCENE_SCALE_JSON": "scene_scale_v7.json (L = frozen_scale.L)"}}
    d = Path(root) / label
    d.mkdir(parents=True, exist_ok=True)
    (d / "detector.json").write_text(json.dumps(det_json, indent=1), encoding="utf-8")
    (d / "port_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    (d / "scene_scale_v7.json").write_text(json.dumps({"L": spec["frozen_scale"]["L"], "v0": spec["frozen_scale"]["v0"]},
                                                      indent=1), encoding="utf-8")
    return d


def v7_env(cfg_dir, seq_dir, run_dir, extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("FRAME_CACHE_DIR", "LOAD_ONLINE", "N_FRAMES", "START_FRAME",
                                                            "TRACE", "SAVE_PRESTITCH", "SAVE_PRE_EP", "ONLINE_ONLY",
                                                            "GHOST_ORIENT", "BK_NOSPEED", "BK_NOOP", "LV_NOOVR")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", FAST2="1", RECORD_SHAPE="1", PATCH_SCALE_FREE="1",
               SCENE_SCALE_JSON=str(Path(cfg_dir) / "scene_scale_v7.json"), TRACK_FRAMES=str(seq_dir),
               TRACK_RAW_FRAMES=str(seq_dir), DETECTOR_CONFIG=str(Path(cfg_dir) / "detector.json"),
               PORT_SPEC=str(Path(cfg_dir) / "port_spec.json"), RUNS_DIR=str(run_dir), SAVE_ONLINE="1")
    env.update(extra or {})
    return env


def run_one(seq_dir, cfg_dir, out_root, timeout_s):
    seq_dir, cfg_dir, out_root = Path(seq_dir).resolve(), Path(cfg_dir).resolve(), Path(out_root).resolve()
    run_dir = out_root / seq_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = run_dir / "run.log"
    with open(log, "w", encoding="utf-8") as fh:
        try:
            p = subprocess.run([str(PY), "win_entry.py", "port"], cwd=str(CODE), env=v7_env(cfg_dir, seq_dir, run_dir),
                               stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    ok = code == 0 and (run_dir / "port" / "all_track_points.csv").exists()
    rec = {"seq": seq_dir.name, "exit": code, "ok": ok, "seconds": round(time.time() - t0, 1)}
    if not ok:
        rec["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-1500:]
    return rec


def run_batch(seq_dirs, cfg_dir, out_root, workers=10, timeout_s=1800):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(lambda d: run_one(d, cfg_dir, out_root, timeout_s), seq_dirs))
    summary = {"cfg_dir": str(cfg_dir), "code": str(CODE), "wall_seconds": round(time.time() - t0, 1),
               "cpu_seconds_sum": round(sum(r["seconds"] for r in recs), 1), "n": len(recs),
               "failed": [r["seq"] for r in recs if not r["ok"]], "runs": recs}
    (out_root / "batch_timing.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def run(label, which, run_label, workers=10):
    import evaluate as EV
    cfg = CFG_ROOT / label
    tuning = json.loads((ROOT / "results" / "nudt_train_stats.json").read_text())["tuning_sequences"]
    seqs = tuning if which == "tuning" else (EV.NS.TEST_ALL if which == "test" else [int(x) for x in which.split(",")])
    dirs = [ROOT / "data" / "adapted" / "nudt" / f"n{s}" for s in seqs]
    out = RUN_ROOT / run_label
    b = run_batch(dirs, cfg, out, workers=workers)
    print("batch:", json.dumps({k: v for k, v in b.items() if k != "runs"}))
    for r in b["runs"]:
        if not r["ok"]:
            print("FAILED", r["seq"], r["exit"], r.get("log_tail", "")[-800:])
    if b["failed"]:
        sys.exit(1)
    res = {"cfg": str(cfg), "batch": {k: v for k, v in b.items() if k != "runs"},
           "scale": EV.pooled_scale(out, [d.name for d in dirs]),
           "eval": EV.nudt_eval(out, seqs, cfg / "detector.json")}
    (out / "eval.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("eval:", json.dumps({k: v for k, v in res["eval"].items() if k != "per_sequence"}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "make":
        label, src, k, ghost = sys.argv[2:6]
        sc = json.loads(Path(src).read_text())
        sc = {kk: sc[kk] for kk in ("A0", "L", "B0", "v0", "v0_p95")}
        print(make(label, sc, float(k), ghost == "1"))
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 10)
    else:
        raise SystemExit(__doc__)
