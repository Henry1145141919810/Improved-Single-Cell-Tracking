"""Score window runs against their base with the round-3 keep rule.
Keep a switch only if, on BOTH windows: own-speed anomalies at links do not rise, tracks covering >= 60% of frames
drop by at most 1, and online tracking time rises by at most 30%.
Usage: window_compare.py <runs_root> <variant>=<base> [<variant>=<base> ...]   (run folders are <root>/<W>_<name>)"""
import glob
import sys
from pathlib import Path

import pandas as pd

COLS = ["tracks", "tracks_ge_60pct", "tracks_ge_80pct", "tracks_ge_90pct", "real_points", "jumps_gt_25px_per_frame",
        "jumps_at_link", "jumps_own_speed", "jumps_own_speed_at_link", "interior_starts", "interior_ends",
        "reverse_found_points", "reverse_joins", "stitch_links", "tracking_seconds"]


def row(root, name):
    f = glob.glob(str(Path(root) / name / "comparison.csv"))
    if not f:
        return None
    t = pd.read_csv(f[0])
    if len(t) != 1:
        sys.exit(f"{f[0]}: expected one row, found {len(t)} (give every window run its own folder)")
    return t.iloc[0]


def main():
    root = sys.argv[1]
    verdicts = []
    for pair in sys.argv[2:]:
        var, base = pair.split("=")
        ok_all, untimed, lines = True, False, []
        for w in ("W1", "W2"):
            a, b = row(root, f"{w}_{var}"), row(root, f"{w}_{base}")
            if a is None or b is None:
                ok_all = False
                lines.append(f"  {w}: missing run")
                continue
            d_link = a.jumps_own_speed_at_link - b.jumps_own_speed_at_link
            d_ge60 = a.tracks_ge_60pct - b.tracks_ge_60pct
            # tracking_seconds is 0 for a run replayed with LOAD_ONLINE: the time rule cannot be checked from it
            timed = bool(a.tracking_seconds) and bool(b.tracking_seconds)
            t_ratio = a.tracking_seconds / b.tracking_seconds if timed else float("nan")
            ok = d_link <= 0 and d_ge60 >= -1 and (not timed or t_ratio <= 1.3)
            ok_all &= ok
            untimed |= not timed
            diffs = ", ".join(f"{c} {b[c]:g}->{a[c]:g}" for c in COLS if c in a and c in b and a[c] != b[c])
            t_txt = f"x{t_ratio:.2f}" if timed else "n/a (a run was replayed; compare with its source run)"
            lines.append(f"  {w}: {'PASS' if ok else 'FAIL'} (own-speed at link {d_link:+g}, ge60 {d_ge60:+g}, "
                         f"online time {t_txt}) | {diffs}")
        verdict = ("KEEP (time not checked)" if untimed else "KEEP") if ok_all else "DROP"
        verdicts.append((var, verdict))
        print(f"{var} vs {base}: {verdict}")
        print("\n".join(lines))
    print("\nsummary:", ", ".join(f"{v}={k}" for v, k in verdicts))


if __name__ == "__main__":
    main()
