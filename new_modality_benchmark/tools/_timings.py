import json, glob
from pathlib import Path
tot = 0
for f in sorted(glob.glob("runs/*/*/batch_timing.json")):
    d = json.load(open(f)); tot += d["cpu_seconds_sum"]
    print(Path(f).parent.as_posix(), "n", d["n"], "wall", d["wall_seconds"], "cpu", d["cpu_seconds_sum"], "failed", d["failed"])
print("total tracker cpu s", round(tot, 1))
