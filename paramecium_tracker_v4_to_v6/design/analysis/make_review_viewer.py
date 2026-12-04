"""Data for the interactive review viewer (design/analysis/review_viewer.html): every frame of every review item as a
brightened crop, all tracked worms per frame, detections that are on no track, and the track events (new / missing /
back / ends / enters / leaves view). Blind parts keep their blindness: part A shows the pre-stitch pieces (the same for
every version), part B shows LEFT / RIGHT exactly as in the answer key.
Usage: make_review_viewer.py <review_dir> <old_run> <new_run> <t1_final_run> <frame_cache_dir> [<before_after_dir>]
  writes <review_dir>/viewer/ (and <before_after_dir>/viewer/ with the OLD / NEW before-after clips)."""
import json
import pickle
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_index import frame_index  # noqa: E402
from gold_score import index, score_links  # noqa: E402

REAL = "local_detection"
T, W, H = 2067, 5845, 647
FRAMES = frame_index(ROOT / "data" / "frames" / "chunk_only")
VIEWER_HTML = Path(__file__).resolve().parent / "review_viewer.html"


def read(run, name):
    for p in (Path(run) / name, Path(run) / (name + ".gz")):
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(Path(run) / name)


def real(df):
    return df[df.point_type == REAL][["frame", "track_id", "x", "y"]].copy()


class PointSet:
    """Real points of one version, indexed by frame and by track."""

    def __init__(self, df):
        self.by_frame = {int(f): g for f, g in df.groupby("frame")}
        self.frames_of = {int(t): np.sort(g.frame.to_numpy(int)) for t, g in df.groupby("track_id")}

    def at(self, f):
        return self.by_frame.get(int(f))


class Detections:
    """Detector blobs of each frame from the tracker's frame cache (before overlap splitting), with their pixel masks."""

    def __init__(self, cache_dir):
        self.dir = Path(cache_dir) if cache_dir else None
        self.memo = {}

    def at(self, f):
        if self.dir is None:
            return []
        if f not in self.memo:
            p = self.dir / f"160_degrees_WithSC{f}.jpg.pkl"
            blobs = []
            if p.exists():
                with p.open("rb") as fh:
                    for c in pickle.load(fh)[0]:
                        m = np.pad(np.asarray(c.mask, np.uint8).reshape(np.asarray(c.mask).shape or (1, 1)), 2)
                        m = cv2.dilate(m, np.ones((5, 5), np.uint8))   # grow the blob by 2 px on every side
                        blobs.append((float(c.x), float(c.y), int(c.x0) - 2, int(c.y0) - 2, m))
            self.memo[f] = blobs
        return self.memo[f]


def covered(blob, rows):
    """True when a tracked point lies on the blob (its mask grown by 2 px) or within 6 px of its centre."""
    x, y, x0, y0, m = blob
    for r in rows:
        if np.hypot(r[1] - x, r[2] - y) <= 6.0:
            return True
        i, j = int(round(r[2])) - y0, int(round(r[1])) - x0
        if 0 <= i < m.shape[0] and 0 <= j < m.shape[1] and m[i, j]:
            return True
    return False


def region(cx, cy, half):
    size = int(2 * half)
    x0 = int(max(0, min(W - size, round(cx - half))))
    y0 = int(max(0, min(H - size, round(cy - half)))) if size <= H else 0
    return x0, y0, size


def write_frames(out_dir, frames, x0, y0, size):
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        img = cv2.imread(str(FRAMES[f]), cv2.IMREAD_GRAYSCALE)
        tile = np.zeros((size, size), np.uint8)
        crop = img[y0:y0 + size, x0:x0 + size]
        tile[:crop.shape[0], :crop.shape[1]] = cv2.convertScaleAbs(crop, alpha=4.0)
        ok, buf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 88])   # imwrite fails on non-ASCII paths
        if not ok:
            raise RuntimeError(f"could not encode frame {f}")
        (out_dir / f"{f}.jpg").write_bytes(buf.tobytes())


def panel_data(ps, dets, frames, x0, y0, size, title, roles):
    """Per-frame tracks and untracked detections in the window, and the track events of the clip."""
    inside = lambda x, y: (x0 <= x <= x0 + size) and (y0 <= y <= y0 + size)
    tracks, untracked, seen = {}, {}, set()
    pos = {}                                                    # (track, frame) -> inside window?
    for f in frames:
        g = ps.at(f)
        rows = []
        if g is not None:
            for t, x, y in zip(g.track_id.to_numpy(int), g.x.to_numpy(float), g.y.to_numpy(float)):
                pos[(t, f)] = inside(x, y)
                if pos[(t, f)]:
                    rows.append([int(t), round(x, 1), round(y, 1)])
                    seen.add(int(t))
        tracks[f] = rows
        near = []                                              # tracked points of this frame near the window
        if g is not None:
            near = [[int(t), x, y] for t, x, y in zip(g.track_id.to_numpy(int), g.x.to_numpy(float), g.y.to_numpy(float))
                    if x0 - 30 <= x <= x0 + size + 30 and y0 - 30 <= y <= y0 + size + 30]
        untracked[f] = [[round(b[0], 1), round(b[1], 1)] for b in dets.at(f) if inside(b[0], b[1]) and not covered(b, near)]
    events = []
    fset = set(frames)
    for t in sorted(seen):
        fr = ps.frames_of[t]
        have = set(fr.tolist())
        first, last = int(fr[0]), int(fr[-1])
        for f in frames:
            here, before = f in have, (f - 1) in have
            in_now, in_before = pos.get((t, f), False), pos.get((t, f - 1), False)
            if here and f == first and in_now:
                events.append([f, "new", t, "new track appears"])
            elif here and not before and f > first and in_now:
                gap = f - int(fr[fr < f][-1]) - 1
                events.append([f, "back", t, f"detected again after {gap} missing frame(s)"])
            if not here and before and f <= last and in_before:
                events.append([f, "missing", t, "not detected from this frame"])
            if not here and before and f - 1 == last and in_before:
                events.append([f, "ends", t, f"track ends (last seen #{f - 1})"])
            if here and before and in_now and not in_before and (f - 1) in fset:
                events.append([f, "enters", t, "moves into view"])
            if here and before and in_before and not in_now:
                events.append([f, "leaves", t, "moves out of view"])
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    return {"title": title, "roles": roles, "tracks": {str(f): v for f, v in tracks.items()},
            "untracked": {str(f): v for f, v in untracked.items()}, "events": events}


def item(iid, kind, frames, x0, y0, size, panels, img_dir, extra=None):
    return {"id": iid, "kind": kind, "frames": list(map(int, frames)), "crop": {"x0": x0, "y0": y0, "size": size},
            "img": f"frames/{iid}/", "panels": panels, **(extra or {})}


def focus_tracks(P, f_from, f_to, cx, cy):
    g = P[P.frame.between(f_from - 3, f_to + 3) & (np.hypot(P.x - cx, P.y - cy) < 45)]
    return list(g.track_id.value_counts().index[:4].astype(int))


def build_review(rdir, old, new, t1f, dets):
    key = json.loads((rdir / "_key" / "answer_key.json").read_text(encoding="utf-8"))
    vdir = rdir / "viewer"
    pre = {"old": real(read(old, "prestitch_points.csv")), "t1": real(read(t1f, "prestitch_points.csv"))}
    pre_ps = {k: PointSet(v) for k, v in pre.items()}
    links = {"old": read(old, "stitch_links.csv"), "new": read(new, "stitch_links.csv"), "t1": read(t1f, "stitch_links.csv")}
    items = []
    for iid, k in key["links"].items():
        src = "t1" if k["category"] == "T" else "old"
        lk = links["t1" if k["category"] == "T" else "new" if k["category"] == "N" else "old"]
        r = lk[(lk.source_track_id == k["source_track_id"]) & (lk.target_track_id == k["target_track_id"])].iloc[0]
        P = pre[src]
        a = P[P.track_id == int(r.source_track_id)].sort_values("frame")
        b = P[P.track_id == int(r.target_track_id)].sort_values("frame")
        end_f = int(a.frame[a.frame <= r.source_end_frame].max())
        start_f = int(b.frame[b.frame >= r.target_start_frame].min())
        ea, sb = a[a.frame == end_f].iloc[0], b[b.frame == start_f].iloc[0]
        cx, cy = (ea.x + sb.x) / 2, (ea.y + sb.y) / 2
        half = max(120, 0.5 * np.hypot(sb.x - ea.x, sb.y - ea.y) + 80)
        x0, y0, size = region(cx, cy, half)
        frames = [f for f in range(end_f - 10, start_f + 11) if 0 <= f < T]
        write_frames(vdir / "frames" / iid, frames, x0, y0, size)
        roles = {str(int(r.source_track_id)): "red", str(int(r.target_track_id)): "green"}
        p = panel_data(pre_ps[src], dets, frames, x0, y0, size, "", roles)
        items.append(item(iid, "A", frames, x0, y0, size, [p], vdir, {
            "marks": {"red_end": end_f, "green_start": start_f, "red_xy": [round(ea.x, 1), round(ea.y, 1)],
                      "green_xy": [round(sb.x, 1), round(sb.y, 1)]}}))
        print(iid, len(frames), "frames", flush=True)
    X, Y = real(read(old, "all_track_points.csv")), real(read(new, "all_track_points.csv"))
    ps = {"old": PointSet(X), "new": PointSet(Y)}
    for iid, b in key["compare"].items():
        A = X if b["long_track_in"] == "old" else Y
        pos = A[(A.track_id == b["x_track"]) & A.frame.between(b["f_from"] - 2, b["f_to"] + 2)]
        cx, cy = float(pos.x.mean()), float(pos.y.mean())
        f0, f1 = b["frames"]
        both = pd.concat([P[P.frame.between(f0, f1) & (np.hypot(P.x - cx, P.y - cy) < 200)] for P in (X, Y)])
        ext = max(np.ptp(both.x), np.ptp(both.y)) if len(both) else 0
        x0, y0, size = region(cx, cy, min(300, max(150, 0.5 * ext + 60)))
        frames = [f for f in range(f0, f1 + 1) if 0 <= f < T]
        write_frames(vdir / "frames" / iid, frames, x0, y0, size)
        sides = ("old", "new") if b["left"] == "old" else ("new", "old")
        panels = []
        for side, title in zip(sides, ("LEFT", "RIGHT")):
            P = X if side == "old" else Y
            roles = {str(t): f"focus{i}" for i, t in enumerate(focus_tracks(P, b["f_from"], b["f_to"], cx, cy))}
            panels.append(panel_data(ps[side], dets, frames, x0, y0, size, title, roles))
        items.append(item(iid, "B", frames, x0, y0, size, panels, vdir))
        print(iid, len(frames), "frames", flush=True)
    return vdir, items


def build_before_after(cdir, old, new, dets):
    vdir = cdir / "viewer"
    gold = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    X, Y = real(read(old, "all_track_points.csv")), real(read(new, "all_track_points.csv"))
    X["point_type"] = Y["point_type"] = REAL
    so, sn = score_links(gold, index(X)), score_links(gold, index(Y))
    m = gold.merge(so, on=["gold_id", "label"]).merge(sn, on=["gold_id", "label"], suffixes=("_old", "_new"))
    m = m[(m.result_old.isin(["wrong", "missed"])) | (m.result_new.isin(["wrong", "missed"]))]
    ps = {"old": PointSet(X), "new": PointSet(Y)}
    items = []
    for k, g in enumerate(m.itertuples(index=False), 1):
        cid = f"C{k:02d}"
        pts = [tuple(map(float, s.split(":"))) for s in (g.a_points + ";" + g.b_points).split(";")]
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = max(120, 0.5 * max(np.ptp(xs), np.ptp(ys)) + 60)
        x0, y0, size = region(cx, cy, half)
        frames = [f for f in range(int(g.a_frame) - 12, int(g.b_frame) + 13) if 0 <= f < T]
        write_frames(vdir / "frames" / cid, frames, x0, y0, size)
        panels = []
        for side, title, ta, tb in (("old", "OLD t2_final", g.a_track_old, g.b_track_old), ("new", "NEW", g.a_track_new, g.b_track_new)):
            roles = {}
            for t, role in ((ta, "red"), (tb, "green")):
                if pd.notna(t):
                    roles.setdefault(str(int(t)), role)
            panels.append(panel_data(ps[side], dets, frames, x0, y0, size, title, roles))
        verdict = f"{g.gold_id}: human said {'same worm' if g.label == 'same' else 'different worms'}; old = {g.result_old}, new = {g.result_new}"
        items.append(item(cid, "C", frames, x0, y0, size, panels, vdir, {
            "note": verdict, "marks": {"red_end": int(g.a_frame), "green_start": int(g.b_frame)}}))
        print(cid, len(frames), "frames", flush=True)
    return vdir, items


def write_viewer(vdir, items, title, blind):
    vdir.mkdir(parents=True, exist_ok=True)
    data = {"title": title, "blind": blind, "items": items, "image_size": [W, H]}
    (vdir / "data.js").write_text("window.REVIEW = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n",
                                  encoding="utf-8")
    shutil.copyfile(VIEWER_HTML, vdir / "viewer.html")


def main():
    rdir, old, new, t1f, cache = (Path(a) for a in sys.argv[1:6])
    cdir = Path(sys.argv[6]) if len(sys.argv) > 6 else None
    dets = Detections(cache)
    vdir, items = build_review(rdir, old, new, t1f, dets)
    write_viewer(vdir, items, "Round-4 review (A: joins, B: side by side)", True)
    if cdir:
        cv, citems = build_before_after(cdir, old, new, dets)
        write_viewer(cv, citems, "Round-4 before / after (not blind)", False)


if __name__ == "__main__":
    main()
