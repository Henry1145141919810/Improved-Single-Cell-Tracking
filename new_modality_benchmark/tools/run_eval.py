"""Run a config on a sequence set and evaluate. Usage: run_eval.py <nudt|isbi> <cfg_label> <set: tuning|test|codes,...> <run_label> [workers]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_batch as RB
import evaluate as EV
ROOT = Path(__file__).resolve().parents[1]
ds, cfg_label, which, run_label = sys.argv[1:5]
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 10
cfg = ROOT / "configs" / ds / cfg_label
if ds == "nudt":
    tuning = json.loads((ROOT / "results" / "nudt_train_stats.json").read_text())["tuning_sequences"]
    seqs = tuning if which == "tuning" else (EV.NS.TEST_ALL if which == "test" else [int(x) for x in which.split(",")])
    dirs = [ROOT / "data" / "adapted" / "nudt" / f"n{s}" for s in seqs]
else:
    codes = ["ves7tr", "rec7tr", "mic7tr"] if which == "tuning" else (
        [f"{a}{b}" for a in ("ves", "rec", "mic") for b in (1, 2, 4, 7)] if which == "test" else which.split(","))
    sub = "isbi_train" if which == "tuning" else "isbi"
    dirs = [ROOT / "data" / "adapted" / sub / c for c in codes]
out = ROOT / "runs" / ds / run_label
b = RB.run_batch(dirs, cfg, out, workers=workers, timeout_s=1800)
print("batch:", json.dumps({k: v for k, v in b.items() if k != "runs"}))
for r in b["runs"]:
    if not r["ok"]:
        print("FAILED", r["seq"], r["exit"], r.get("log_tail", "")[-800:])
if b["failed"]:
    sys.exit(1)
codes = [d.name for d in dirs]
res = {"cfg": str(cfg), "batch": {k: v for k, v in b.items() if k != "runs"}, "scale": EV.pooled_scale(out, codes)}
if ds == "nudt":
    res["eval"] = EV.nudt_eval(out, seqs, cfg / "detector.json")
    summ = {k: res["eval"][k] for k in res["eval"] if k not in ("per_sequence",)}
else:
    res["eval"] = EV.isbi_eval(out, codes)
    summ = {"mean": res["eval"]["mean"], "coverage_2px_mean": res["eval"].get("coverage_2px_mean"),
            "median_offset_dx_dy": res["eval"].get("median_offset_dx_dy"),
            "per_sequence": {c: {k: res["eval"]["per_sequence"][c][k] for k in ("alpha", "beta", "JSC", "JSC_theta", "TP", "FN", "FP", "coverage_2px")} for c in codes}}
(out / "eval.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
print("scale:", json.dumps(res["scale"]))
print("eval:", json.dumps(summ, indent=1, default=float))
