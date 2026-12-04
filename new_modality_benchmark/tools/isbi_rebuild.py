"""I1: rebuild the 12 ISBI 2012 low-density 2D sequences from the deepBlink figshare npz files by exact label matching.

Each npz holds x_{train,valid,test} (N,512,512) uint8 and y_* object arrays of (n,2) float64 (row, col) spot lists.
The y arrays are pickled; they are read with an unpickler that allows only numpy's array-reconstruction globals.
A frame is matched to a challenge GT frame when every deepBlink spot has a GT spot within 1e-3 px (x = col, y = row) and
the GT frame has at most MAX_DROPPED more spots (deepBlink's labels omit 1-2 GT spots in some frames); the match must be
unique. Gates: every one of the 12 x 100 low-density GT frames is matched exactly once, and every
low-density row of the deepBlink CSV (which names the x_test frames) agrees with the match.
"""
import csv
import io
import json
import pickle
import re
import struct
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "data" / "dl_figshare"
GT = ROOT / "data" / "isbi_gt"
OUT = ROOT / "data" / "isbi_raw"
SCEN = {"vesicle": "VESICLE", "receptor": "RECEPTOR", "microtubule": "MICROTUBULE"}
SNRS = (1, 2, 4, 7)
MAX_DROPPED = 3


class WhitelistUnpickler(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, mod, name):
        if (mod, name) not in self.OK:
            raise pickle.UnpicklingError(f"blocked global {mod}.{name}")
        if name == "_reconstruct":
            import numpy._core.multiarray as m
            return m._reconstruct
        return getattr(np, name)


def npy_header(b):
    if b[:6] != b"\x93NUMPY":
        raise ValueError("not an npy member")
    major = b[6]
    if major == 1:
        hl, off = struct.unpack("<H", b[8:10])[0], 10
    else:
        hl, off = struct.unpack("<I", b[8:12])[0], 12
    return b[off:off + hl].decode("latin1"), off + hl


def read_member(z, name):
    b = z.read(name)
    hdr, off = npy_header(b)
    if "'|O'" in hdr:
        return WhitelistUnpickler(io.BytesIO(b[off:])).load()
    return np.load(io.BytesIO(b), allow_pickle=False)


def load_gt(path):
    txt = path.read_text(encoding="utf-8")
    out = {}
    for t, x, y in re.findall(r'<detection t="(\d+)" x="([^"]+)" y="([^"]+)"', txt):
        out.setdefault(int(t), []).append((float(x), float(y)))
    return {k: np.asarray(v) for k, v in out.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, problems = {}, []
    for low, up in SCEN.items():
        gts = {s: load_gt(GT / f"{up} snr {s} density low.xml") for s in SNRS}
        by_count = {}
        for s, frames in gts.items():
            for t, pts in frames.items():
                by_count.setdefault(len(pts), []).append((s, t))
        trees = {(s, t): cKDTree(pts) for s, frames in gts.items() for t, pts in frames.items()}
        matched = {}
        test_match = {}
        dropped_hist = {}
        with zipfile.ZipFile(FIG / f"{low}.npz") as z:
            for split in ("train", "valid", "test"):
                x = read_member(z, f"x_{split}.npy")
                y = read_member(z, f"y_{split}.npy")
                assert x.dtype == np.uint8 and x.shape[1:] == (512, 512) and len(x) == len(y), (x.shape, x.dtype, len(y))
                for i, yy in enumerate(y):
                    yy = np.asarray(yy, dtype=np.float64)
                    xy = yy[:, ::-1] if len(yy) else yy.reshape(0, 2)
                    hits, short = [], {}
                    for extra in range(0, MAX_DROPPED + 1):
                        for key in by_count.get(len(xy) + extra, []):
                            d, _ = trees[key].query(xy)
                            if len(xy) and d.max() < 1e-3:
                                hits.append(key); short[key] = extra
                    for key in hits:
                        dropped_hist[short[key]] = dropped_hist.get(short[key], 0) + 1
                    if len(hits) > 1:
                        problems.append(f"{up} {split}[{i}] matches several GT frames {hits}")
                    if split == "test":
                        test_match[i] = hits[0] if len(hits) == 1 else None
                    if len(hits) == 1:
                        key = hits[0]
                        if key in matched:
                            problems.append(f"{up} GT snr{key[0]} t{key[1]} matched twice")
                        matched[key] = (split, i)
                        s, t = key
                        d = OUT / f"{up} snr {s} density low"
                        d.mkdir(exist_ok=True)
                        ok, enc = cv2.imencode(".png", x[i])
                        (d / f"t{t:03d}.png").write_bytes(enc.tobytes())
        for s in SNRS:
            for t in range(100):
                if (s, t) not in matched:
                    problems.append(f"{up} snr{s} t{t} not matched")
        rows = list(csv.DictReader(open(FIG / f"{low}.csv", encoding="utf-8")))
        named_low = 0
        for r in rows:
            i = int(r[""])
            m = re.search(r" snr (\d+) density (\w+) t(\d+) ", r["fname"])
            snr, dens, t = int(m.group(1)), m.group(2), int(m.group(3))
            if dens == "low":
                named_low += 1
                if test_match.get(i) != (snr, t):
                    problems.append(f"{up} CSV row {i} names snr{snr} t{t}, match says {test_match.get(i)}")
            elif test_match.get(i) is not None:
                problems.append(f"{up} CSV row {i} is density {dens} but matched low {test_match.get(i)}")
        manifest[up] = {"matched": len(matched), "gt_points_missing_in_deepblink_hist": dropped_hist, "named_low_rows": named_low, "csv_rows": len(rows),
                        "where": {f"snr{s}_t{t:03d}": list(v) for (s, t), v in sorted(matched.items())}}
        print(up, "matched", len(matched), "of 400; CSV low rows checked", named_low, flush=True)
    (OUT / "rebuild_manifest.json").write_text(json.dumps({"problems": problems, **manifest}, indent=1), encoding="utf-8")
    print("problems:", len(problems))
    for p in problems[:30]:
        print(" ", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
