import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VARIANT = os.environ.get("VARIANT", "rs69_fix_stitch")
CTX = {}


def load_ctx():
    if CTX:
        return CTX
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    src = (ROOT / "run_experiments.py").read_text(encoding="utf-8")
    head = src.split("\nfor name in wanted:", 1)[0]
    ns = {"__file__": str(ROOT / "run_experiments.py"), "__name__": "re_head"}
    argv = sys.argv
    sys.argv = ["run_experiments.py", VARIANT]
    exec(compile(head, "run_experiments_head", "exec"), ns)
    sys.argv = argv
    import tracker_core as TC
    from recursive_split import RecursiveSplitConfig
    cfg = ns["VARIANTS"][VARIANT]["cfg"]
    CTX.update(TC=TC, cfg=cfg, det=ns["det"], roi=ns["roi"], wall=ns["wall"], paths=ns["paths"],
               rs=RecursiveSplitConfig(**cfg.recursive_split))
    return CTX


def work(f):
    import cv2
    c = load_ctx()
    raw = cv2.imread(str(c["paths"][f]), cv2.IMREAD_GRAYSCALE)
    enh = cv2.multiply(raw, c["cfg"].contrast_factor)
    _, cands, _, _ = c["TC"]._frame_cands(raw, enh, f, c["det"], c["rs"], c["cfg"], c["roi"], c["wall"])
    rows = []
    for i, b in enumerate(cands):
        rows.append((f, i, b.x, b.y, b.area, b.brightness, b.orientation_x, b.orientation_y, b.aspect_ratio,
                     getattr(b, "source", "")))
    return rows


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    n = len(load_ctx()["paths"])
    rows = []
    with Pool(8) as pool:
        for r in pool.imap(work, range(n), chunksize=4):
            rows.extend(r)
    pd.DataFrame(rows, columns=["frame", "cid", "bx", "by", "barea", "bbright", "ox", "oy", "bar", "source"]).to_csv(
        out / "cands.csv.gz", index=False)
    print(n, len(rows))


if __name__ == "__main__":
    main()
