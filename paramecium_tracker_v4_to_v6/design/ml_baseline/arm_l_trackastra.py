"""Arm L: Trackastra general_2d (greedy_nodiv) linking t2_final's own points (plan section 2), plus the dt=1 reference.

python arm_l_trackastra.py run | dt1ref
"""
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, T, W, machine_idle, our_points, read_gray, write_record  # noqa: E402

CFG = json.loads((Path(__file__).resolve().parent / "config_frozen.json").read_text(encoding="utf-8"))["arm_l"]
S8 = np.ones((3, 3), bool)
YY, XX = np.mgrid[-20:21, -20:21]


def build_mask(raw, xy, area):
    fg = raw >= 4
    lab, _ = ndi.label(fg, structure=S8)
    px = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
    py = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
    comp = lab[py, px]
    m = np.zeros((H, W), np.uint16)
    objs = ndi.find_objects(lab)
    cap2 = CFG["masks"]["cap_px"] ** 2
    for c in np.unique(comp[comp > 0]):
        idx = np.where(comp == c)[0]
        sl = objs[c - 1]
        ys, xs = np.nonzero(lab[sl] == c)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        d2 = (xs[:, None] - xy[idx, 0][None]) ** 2 + (ys[:, None] - xy[idx, 1][None]) ** 2
        own = np.argmin(d2, 1)
        keep = d2[np.arange(len(own)), own] <= cap2
        m[ys[keep], xs[keep]] = idx[own[keep]] + 1
    for i in np.where(comp == 0)[0]:
        r = np.sqrt(area[i] / np.pi)
        sel = (YY ** 2 + XX ** 2) <= r * r
        Y = np.round(xy[i, 1] + YY[sel]).astype(int)
        X = np.round(xy[i, 0] + XX[sel]).astype(int)
        ok = (Y >= 0) & (Y < H) & (X >= 0) & (X < W)
        Y, X = Y[ok], X[ok]
        free = m[Y, X] == 0
        m[Y[free], X[free]] = i + 1
    m[py, px] = np.arange(1, len(xy) + 1)
    return m, fg[py, px].mean(), int((comp == 0).sum())


def cmd_run():
    from trackastra.data.wrfeat import WRFeatures, build_windows
    from trackastra.model import Trackastra
    from trackastra.model.predict import predict_windows

    pts = our_points()
    groups = {f: g for f, g in pts.groupby("frame")}
    feats = {"C1": [], "C2": []}
    hits, cerr, nofg = [], [], 0
    tm = {"masks_s": 0.0, "features_s": {"C1": 0.0, "C2": 0.0}}
    idle = machine_idle()
    for f in range(T):
        t0 = time.perf_counter()
        raw = read_gray(f)
        g = groups[f]
        xy = g[["x", "y"]].to_numpy()
        m, hit, nf_ = build_mask(raw, xy, g.local_detection_area.to_numpy())
        hits.append(hit)
        nofg += nf_
        k = len(g)
        px = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
        py = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
        assert (m[py, px] == np.arange(1, k + 1)).all(), f"own-pixel label mismatch in frame {f}"
        tm["masks_s"] += time.perf_counter() - t0
        for c in ("C1", "C2"):
            t1 = time.perf_counter()
            img = raw.astype(np.float32) / CFG[c]["img_div"]
            fe = WRFeatures.from_mask_img(mask=m[None], img=img[None], t_start=f)
            assert sorted(fe.labels.tolist()) == list(range(1, k + 1)), f"labels lost in frame {f}"
            if c == "C1":
                lab_ = fe.labels - 1
                cerr.append(np.hypot(fe.coords[:, 1] - xy[lab_, 0], fe.coords[:, 0] - xy[lab_, 1]))
            feats[c].append(fe)
            tm["features_s"][c] += time.perf_counter() - t1
    hit_rate = float(np.mean(hits))
    assert hit_rate >= 0.95, f"point-on-foreground hit rate {hit_rate:.3f} < 0.95 (frame order?)"
    ce = np.concatenate(cerr)
    mask_log = [f"points {len(pts)}; points on background (disk fallback) {nofg}; hit rate mean {hit_rate:.4f} min {min(hits):.4f}",
                f"centroid-vs-point error median {np.median(ce):.2f} q99 {np.quantile(ce, .99):.2f} max {ce.max():.2f} px"
                + (" (SOFT CHECK FAILED: >10 px)" if ce.max() > 10 else "")]
    print("\n".join(mask_log), flush=True)

    model = Trackastra.from_pretrained("general_2d", device="cuda")
    nop = lambda it, **k: it  # noqa: E731
    ref_links = dt1_label_links(pts)
    for c in ("C1", "C2"):
        t0 = time.perf_counter()
        win = build_windows(feats[c], window_size=model.transformer.config["window"], progbar_class=nop, as_torch=True)
        pred = predict_windows(windows=win, features=feats[c], model=model.transformer, edge_threshold=0.05,
                               spatial_dim=2, batch_size=4, progbar_class=nop)
        t1 = time.perf_counter()
        G = model._track_from_predictions(pred, mode="greedy_nodiv")
        t2 = time.perf_counter()
        dts = {int(G.nodes[v]["time"]) - int(G.nodes[u]["time"]) for u, v in G.edges}
        assert dts <= {1}, f"edges with dt {dts}"
        assert max(dict(G.in_degree()).values()) <= 1 and max(dict(G.out_degree()).values()) <= 1
        tid = {}
        for kk, comp in enumerate(nx.weakly_connected_components(G)):
            for nd in comp:
                tid[(int(G.nodes[nd]["time"]), int(G.nodes[nd]["label"]))] = kk
        nxt = len(set(tid.values()))
        ids = []
        for f, rank in zip(pts.frame, pts.groupby("frame").cumcount() + 1):
            v = tid.get((int(f), int(rank)))
            if v is None:
                v, nxt = nxt, nxt + 1
            ids.append(v)
        out = pd.DataFrame({"frame": pts.frame, "track_id": ids, "x": pts.x, "y": pts.y, "point_type": "local_detection"})
        assert len(out) == len(pts) and not out.duplicated(["frame", "x", "y"]).any()
        arm_links = dt1_label_links(out.assign(local_detection_area=0))
        shared = len(arm_links & ref_links)
        agree = shared / len(ref_links)
        n_tracks = out.track_id.nunique()
        trip = []
        if agree < CFG["tripwires"]["min_dt1_agreement"]:
            trip.append(f"TRIPWIRE dt1 agreement {agree:.4f} < {CFG['tripwires']['min_dt1_agreement']}")
        if n_tracks > CFG["tripwires"]["max_tracks_all"]:
            trip.append(f"TRIPWIRE tracks {n_tracks} > {CFG['tripwires']['max_tracks_all']}")
        w = np.array([v for _, v in pred["weights"]])
        log = mask_log + [f"{c}: candidate weights {len(w)}, share >= 0.5 {np.mean(w >= 0.5):.4f}; solution nodes {G.number_of_nodes()} "
                          f"edges {G.number_of_edges()}; tracks {n_tracks}; dt1 links shared with t2_final {shared}/{len(ref_links)} ({agree:.4f})"] + trip
        timings = {"masks_s_shared": round(tm["masks_s"], 1), "features_s": round(tm["features_s"][c], 1),
                   "windows_predict_s": round(t1 - t0, 1), "graph_greedy_s": round(t2 - t1, 1), "machine_at_start": idle}
        write_record(f"armL_{c}", out, {"arm_l": CFG, "config": c}, timings, log)
        print("\n".join(log[2:]), json.dumps(timings), flush=True)


def dt1_label_links(d):
    """dt=1 links as ((frame, rank), (frame+1, rank)) with rank = within-frame row order of t2_final's points."""
    d = d.copy()
    d["rank"] = d.groupby("frame").cumcount() + 1
    s = d.sort_values(["track_id", "frame"])
    nf = s.groupby("track_id").frame.shift(-1)
    nr = s.groupby("track_id")["rank"].shift(-1)
    ok = (nf - s.frame) == 1
    return set(zip(s.frame[ok], s["rank"][ok], nr[ok].astype(int)))


def cmd_dt1ref():
    pts = our_points()
    s = pts.sort_values(["track_id", "frame"]).copy()
    gap = s.groupby("track_id").frame.diff().fillna(1) > 1
    seg = gap.groupby(s.track_id).cumsum()
    s["track_id"] = s.track_id.astype(np.int64) * 10000 + seg.astype(np.int64)
    out = s[["frame", "track_id", "x", "y"]].assign(point_type="local_detection").sort_index()
    write_record("dt1_reference", out, {"rule": "t2_final tracks cut at every frame gap > 1"}, {}, [f"tracks {out.track_id.nunique()}"])
    print("dt1 reference tracks", out.track_id.nunique())


if __name__ == "__main__":
    {"run": cmd_run, "dt1ref": cmd_dt1ref}[sys.argv[1]]()
