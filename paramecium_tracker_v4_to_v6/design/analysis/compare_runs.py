import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-9


def same_table(a: pd.DataFrame, b: pd.DataFrame):
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False, f"shape/columns {a.shape} vs {b.shape}"
    ok, why = same_rows(a, b)
    if ok:
        return True, "equal row by row " + why
    cols = list(a.columns)
    ok, why_sorted = same_rows(a.sort_values(cols, kind="mergesort").reset_index(drop=True),
                               b.sort_values(cols, kind="mergesort").reset_index(drop=True))
    return (True, "equal after sort " + why_sorted) if ok else (False, why)


def same_rows(a: pd.DataFrame, b: pd.DataFrame):
    cols = list(a.columns)
    worst = 0.0
    for c in cols:
        if a[c].dtype.kind in "fi" and b[c].dtype.kind in "fi":
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                return False, f"NaN pattern differs in {c}"
            d = np.nanmax(np.abs(x - y)) if np.isfinite(x).any() else 0.0
            worst = max(worst, float(d))
            if d > TOL:
                return False, f"{c} differs by {d:.3g}"
        else:
            sa, sb = a[c].astype(object).fillna("<NA>").astype(str), b[c].astype(object).fillna("<NA>").astype(str)
            if not (sa == sb).all():
                return False, f"{c}: {(sa != sb).sum()} rows differ"
    return True, f"(max float diff {worst:.1e})"


def main():
    run = Path(sys.argv[1])
    base = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "baseline" / "rs69_fix_stitch"
    bad = 0
    for f in sorted(p.name for p in base.iterdir()):
        if not (run / f).exists():
            print(f"{f:34s} missing in run")
            continue
        if (base / f).read_bytes() == (run / f).read_bytes():
            print(f"{f:34s} identical bytes")
            continue
        if not f.endswith((".csv", ".csv.gz")):
            print(f"{f:34s} differs (not a table: run metadata, not compared)")
            continue
        ok, why = same_table(pd.read_csv(base / f), pd.read_csv(run / f))
        bad += not ok
        print(f"{f:34s} {'OK  ' if ok else 'DIFF'} {why}")
    extra = sorted(p.name for p in run.iterdir() if not (base / p.name).exists())
    print("only in run:", ", ".join(extra))
    print("RESULT:", "all shared files equal" if bad == 0 else f"{bad} files differ")


if __name__ == "__main__":
    main()
