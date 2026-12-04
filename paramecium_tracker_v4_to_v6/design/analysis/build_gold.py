"""Collect every human label so far into a fixed gold set (design/gold/) that any run can be scored against.

gold_links.csv: one row per labelled identity claim "the worm at points A is / is not the worm at points B".
  A and B are up to 3 real points each (frame:x:y;...), taken only from the frames the reviewer saw next to the
  junction (within 4 frames), so the claim can be looked up in any version even when track numbers change.
  Sources: review_T1 links (30), review_R3 part A links (29), review_R3 part B clips.
gold_ghosts.csv: labelled stretches of one online track (review_T1, 32) plus a noise blob from review_R3 part B,
  each stored as its online points (frame:x:y;...).
Usage: build_gold.py <po30_run_dir>   (the v2_po30 run whose points part B was drawn from)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "design" / "gold"
REAL = "local_detection"


def real(path):
    p = pd.read_csv(path)
    return p[p.point_type == REAL].sort_values("frame")


def pts(df):
    return ";".join(f"{int(r.frame)}:{r.x:.3f}:{r.y:.3f}" for r in df.itertuples())


WINDOW = 4   # the review strips showed the junction frame and 2 / 4 frames on its side; points beyond were not judged


def frag_end(P, frag, upto, col="original_track_id"):
    a = P[(P[col] == frag) & (P.frame <= upto)].sort_values("frame")
    if a.empty:
        return a
    return a[a.frame >= a.frame.iloc[-1] - WINDOW].tail(3)


def frag_start(P, frag, after, col="original_track_id"):
    b = P[(P[col] == frag) & (P.frame >= after)].sort_values("frame")
    if b.empty:
        return b
    return b[b.frame <= b.frame.iloc[0] + WINDOW].head(3)


def link_rows(P, links, sheet, key, source, lookup):
    rows = []
    for r in sheet.itertuples(index=False):
        iid, src_end, tgt_start, label, note = r[0], int(r[1]), int(r[2]), r[5], r[6]
        s, t = lookup(iid, src_end, tgt_start, float(r[4]), links)
        a, b = frag_end(P, s, src_end), frag_start(P, t, tgt_start)
        if len(a) == 0 or len(b) == 0:
            raise SystemExit(f"{source} {iid}: fragment points not found")
        rows.append(dict(gold_id=f"{source}_{iid}", source=source, kind="stitch_link",
                         label={"是": "same", "否": "diff"}.get(label, "unsure"),
                         category=key.get(iid, ""), a_points=pts(a), b_points=pts(b),
                         a_frame=int(a.frame.iloc[-1]), b_frame=int(b.frame.iloc[0]),
                         note=note if isinstance(note, str) else ""))
    return rows


def main():
    po30 = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # review_T1: links of rs69_fix_stitch (fragments = original_track_id of the baseline output)
    rs69 = real(ROOT / "baseline/rs69_fix_stitch/all_track_points.csv")
    rs69_links = pd.read_csv(ROOT / "baseline/rs69_fix_stitch/stitch_links.csv")
    t1 = pd.read_csv(ROOT / "design/review_T1/links_标注表.csv", encoding="utf-8-sig", dtype={5: str, 6: str})
    t1_key = json.loads((ROOT / "design/review_T1/_key/answer_key.json").read_text(encoding="utf-8"))["links"]

    def by_frames(iid, src_end, tgt_start, dist, links):
        m = links[(links.source_end_frame == src_end) & (links.target_start_frame == tgt_start)]
        m = m[(m.distance - dist).abs() < 0.06]
        if len(m) != 1:
            raise SystemExit(f"T1 {iid}: {len(m)} links match frames {src_end}->{tgt_start} at {dist} px")
        return int(m.source_track_id.iloc[0]), int(m.target_track_id.iloc[0])
    rows += link_rows(rs69, rs69_links, t1, t1_key, "T1", by_frames)

    # review_R3 part A: S/C links of the interp mainline, R links of t2_final (track ids from the answer key)
    r3_key = json.loads((ROOT / "design/review_R3/_key/answer_key.json").read_text(encoding="utf-8"))
    main = real(ROOT / "design/local_runs/round3/v2_clean_mainline/all_track_points.csv.gz")
    t2f = real(ROOT / "design/local_runs/round3/t2_final_record/all_track_points.csv.gz")
    a = pd.read_csv(ROOT / "design/review_R3/A_links_标注表.csv", encoding="utf-8-sig", dtype={5: str, 6: str})
    cat = {k: v["category"] for k, v in r3_key["links"].items()}

    def from_key(iid, src_end, tgt_start, dist, links):
        k = r3_key["links"][iid]
        return k["source_track_id"], k["target_track_id"]
    for c, P in (("S", main), ("C", main), ("R", t2f)):
        rows += link_rows(P, None, a[a["编号"].map(cat) == c], cat, "R3A", from_key)

    # review_R3 part B: claims read off the clips. X = the long track the clip was built around.
    po = real(po30 / "all_track_points.csv")
    b_claims = [
        # (id, run, label, A fragment/track, A up to frame, B fragment/track, B from frame, column, note)
        ("B01", main, "same", 40, 816, 40, 818, "track_id", "mainline long track 40, no jump on either side"),
        ("B02", main, "same", 913, 1084, 913, 1171, "track_id", "mainline 913 right; v2_po30 179/292 jump"),
        ("B03", main, "diff", 970, 599, 970, 612, "original_track_id", "mainline 46 jumps (online swap in fragment 970)"),
        ("B05", main, "diff", 1044, 1597, 1044, 1599, "original_track_id", "mainline 51 jumps (online swap in fragment 1044)"),
        ("B07", main, "same", 145, 589, 145, 597, "track_id", "mainline long track 145, no jump on either side"),
        ("B09a", main, "same", 36, 461, 36, 464, "track_id", "mainline 36 right"),
        ("B09b", main, "same", 14, 464, 916, 474, "track_id", "mainline 14 lost after collision; it continues as 916 (v2_po30 915)"),
        ("B11", main, "same", 134, 1409, 134, 1411, "track_id", "mainline long track 134 right"),
        ("B13", main, "diff", 377, 1676, 756, 1686, "original_track_id", "mainline 377: stitch 377->756 reverses direction"),
        ("B14", main, "same", 41, 612, 41, 614, "track_id", "mainline 41 right; v2_po30 38 jumps"),
        ("B04", po, "diff", 26, 745, 26, 755, "track_id", "v2_po30 26 jumps (points from v2_po30)"),
        ("B08", po, "same", 47, 1030, 47, 1031, "track_id", "v2_po30 47 right (points from v2_po30)"),
        ("B10", po, "diff", 57, 1602, 57, 1661, "track_id", "v2_po30 57 jumps at its seam (points from v2_po30)"),
        ("B12", po, "same", 47, 398, 47, 405, "track_id", "v2_po30 47 right (points from v2_po30)"),
    ]
    for iid, P, label, fa, ua, fb, ub, col, note in b_claims:
        A, B = frag_end(P, fa, ua, col), frag_start(P, fb, ub, col)
        if len(A) == 0 or len(B) == 0:
            raise SystemExit(f"R3B {iid}: points not found")
        rows.append(dict(gold_id=f"R3B_{iid}", source="R3B", kind="track_claim", label=label, category="",
                         a_points=pts(A), b_points=pts(B), a_frame=int(A.frame.iloc[-1]), b_frame=int(B.frame.iloc[0]),
                         note=note))
    pd.DataFrame(rows).to_csv(OUT / "gold_links.csv", index=False, encoding="utf-8-sig")

    # ghosts: review_T1 online stretches (stored as the labelled online points, so any run can be scored by position);
    # part B noise blob (both versions followed it)
    online = pd.read_csv(ROOT / "baseline/rs69_fix_stitch/online_points.csv.gz")
    online = online[online.point_type == REAL]
    g = pd.read_csv(ROOT / "design/review_T1/ghosts_标注表.csv", encoding="utf-8-sig")
    g.columns = ["id", "online_track_id", "f0", "f1", "label"]
    gk = json.loads((ROOT / "design/review_T1/_key/answer_key.json").read_text(encoding="utf-8"))["ghosts"]
    grows = []
    for r in g.itertuples():
        o = online[(online.track_id == int(r.online_track_id)) & online.frame.between(r.f0, r.f1)].sort_values("frame")
        grows.append(dict(gold_id=f"T1_{r.id}", source="T1", label={"真虫": "real", "乱跳": "noise", "不动": "noise"}[r.label],
                          detail=r.label, category=gk[r.id], online_track_id=int(r.online_track_id), f0=int(r.f0), f1=int(r.f1),
                          points=pts(o)))
    blob = online[online.frame.between(578, 598) & (np.hypot(online.x - 1540.0, online.y - 319.0) <= 5.0)].sort_values("frame")
    grows.append(dict(gold_id="R3B_B06", source="R3B", label="noise", detail="不动", category="", online_track_id=None,
                      f0=578, f1=598, points=pts(blob)))
    pd.DataFrame(grows).to_csv(OUT / "gold_ghosts.csv", index=False, encoding="utf-8-sig")
    lab = pd.DataFrame(rows).label.value_counts().to_dict()
    print(len(rows), "link claims", lab, ";", len(grows), "ghost stretches")


if __name__ == "__main__":
    main()
