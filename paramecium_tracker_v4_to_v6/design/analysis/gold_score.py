"""Score runs against the human gold set (design/gold, built by build_gold.py).

Link claims: each side's points are looked up in the run (same frame, within 1.5 px); the side's track is the
majority track of the points found, ties going to the point nearest the junction. same + one track = right,
same + two tracks = missed join (break), diff + one track = wrong identity, diff + two tracks = right,
any side not found = n/a.
Ghost stretches: share of the stretch's labelled online points still in the output (same frame, within 1.5 px;
>= 50 % = kept); real worm -> kept is right, noise -> removed is right.
Usage: gold_score.py <name>=<run_dir_or_points_file> [...] [--detail out.csv]
  (use <name>::<path> when the name or path contains "=")"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REAL = "local_detection"
TOL = 1.5


def load(p):
    p = Path(p)
    if p.is_dir():
        p = next(q for q in (p / "all_track_points.csv", p / "all_track_points.csv.gz") if q.exists())
    d = pd.read_csv(p)
    return d[d.point_type == REAL]


def index(d):
    return {int(f): (g[["x", "y"]].to_numpy(float), g.track_id.to_numpy(int), g)
            for f, g in d.groupby("frame")}


def lookup(idx, spec):
    """Track of each point of spec in the run (None where no real point lies within TOL)."""
    out = []
    for item in spec.split(";"):
        f, x, y = item.split(":")
        q = idx.get(int(f))
        if q is None:
            out.append(None)
            continue
        d = np.hypot(q[0][:, 0] - float(x), q[0][:, 1] - float(y))
        k = int(np.argmin(d))
        out.append(int(q[1][k]) if d[k] <= TOL else None)
    return out


def side_track(idx, spec, junction="last"):
    """Majority track of the side's points; a tie goes to the point nearest the junction ('last' for the side that
    ends at the junction, 'first' for the side that starts there)."""
    found = lookup(idx, spec)
    hits = [t for t in found if t is not None]
    if not hits:
        return None
    count = Counter(hits)
    top = max(count.values())
    best = [t for t, n in count.items() if n == top]
    if len(best) == 1:
        return best[0]
    order = found[::-1] if junction == "last" else found
    return next(t for t in order if t in best)


def score_links(gold, idx):
    out = []
    for g in gold.itertuples():
        ta, tb = side_track(idx, g.a_points, "last"), side_track(idx, g.b_points, "first")
        if ta is None or tb is None:
            res = "n/a"
        elif g.label == "same":
            res = "right" if ta == tb else "missed"
        elif g.label == "diff":
            res = "wrong" if ta == tb else "right"
        else:
            res = "unsure"
        out.append(dict(gold_id=g.gold_id, label=g.label, result=res, a_track=ta, b_track=tb))
    return pd.DataFrame(out)


def score_ghosts(gold, idx):
    out = []
    for g in gold.itertuples():
        found = lookup(idx, g.points) if isinstance(g.points, str) and g.points else []
        share = sum(t is not None for t in found) / len(found) if found else np.nan
        res = "n/a" if np.isnan(share) else ("right" if (share >= 0.5) == (g.label == "real") else "wrong")
        out.append(dict(gold_id=g.gold_id, label=g.label, kept_share=round(share, 2), result=res))
    return pd.DataFrame(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    detail = sys.argv[sys.argv.index("--detail") + 1] if "--detail" in sys.argv else None
    if detail:
        args.remove(detail)
    links = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    ghosts = pd.read_csv(ROOT / "design/gold/gold_ghosts.csv", encoding="utf-8-sig")
    rows, det = [], []
    for spec in args:
        name, path = spec.split("::", 1) if "::" in spec else spec.split("=", 1)
        idx = index(load(path))
        L, G = score_links(links, idx), score_ghosts(ghosts, idx)
        L["run"] = G["run"] = name
        det += [L.assign(type="link"), G.assign(type="ghost")]
        r = {"run": name}
        for lab in ("same", "diff"):
            s = L[L.label == lab].result.value_counts()
            r[f"{lab}_right"], r[f"{lab}_bad"], r[f"{lab}_na"] = int(s.get("right", 0)), int(s.get("missed", 0) + s.get("wrong", 0)), int(s.get("n/a", 0))
        r["links_right"] = r["same_right"] + r["diff_right"]
        r["links_scored"] = r["links_right"] + r["same_bad"] + r["diff_bad"]
        s = G.result.value_counts()
        r["ghost_right"], r["ghost_wrong"], r["ghost_na"] = int(s.get("right", 0)), int(s.get("wrong", 0)), int(s.get("n/a", 0))
        rows.append(r)
    t = pd.DataFrame(rows).set_index("run")
    print(t.T.to_string())
    if detail:
        pd.concat(det).to_csv(detail, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
