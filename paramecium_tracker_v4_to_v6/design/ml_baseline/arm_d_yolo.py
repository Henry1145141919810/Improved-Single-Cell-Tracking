"""Arm D: YOLO26s fine-tuned on pseudo-label tiles + Ultralytics ByteTrack (plan section 2).

python arm_d_yolo.py tiles | train | detect | gate | track | control
Run from the ml_env venv with YOLO_CONFIG_DIR / YOLO_OFFLINE set (ml_env/env.sh).
"""
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENV, FRAMES, H, LUT, REC, ROI_MASK, ROOT, T, W, WORK, machine_idle, our_points, read_gray, write_record  # noqa: E402

CFG = json.loads((Path(__file__).resolve().parent / "config_frozen.json").read_text(encoding="utf-8"))["arm_d"]
YW = WORK / "yolo"
TILES = YW / "tiles"
TRAIN_REC = "armD_train"
WEIGHTS = ENV / "weights/yolo26s.pt"


def parse_pts(s):
    out = []
    for item in str(s).split(";"):
        f, x, y = item.split(":")
        out.append((int(f), float(x), float(y)))
    return out


def gold_boxes():
    """(f_lo, f_hi, x_lo, x_hi) exclusion boxes: every gold item, frame span +-10, x span +-12 (gap included)."""
    links = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    ghosts = pd.read_csv(ROOT / "design/gold/gold_ghosts.csv", encoding="utf-8-sig")
    fm, xm = CFG["gold_exclusion"]["frame_margin"], CFG["gold_exclusion"]["x_margin"]
    boxes = []
    for r in links.itertuples():
        p = parse_pts(r.a_points) + parse_pts(r.b_points)
        boxes.append((min(q[0] for q in p) - fm, max(q[0] for q in p) + fm, min(q[1] for q in p) - xm, max(q[1] for q in p) + xm))
    for r in ghosts.itertuples():
        p = parse_pts(r.points)
        f0 = min(min(q[0] for q in p), int(r.f0))
        f1 = max(max(q[0] for q in p), int(r.f1))
        boxes.append((f0 - fm, f1 + fm, min(q[1] for q in p) - xm, max(q[1] for q in p) + xm))
    return np.array(boxes, float)


def cmd_tiles():
    tw, b = CFG["tile_width"], CFG["box_px"]
    starts = np.round(np.linspace(0, W - tw, CFG["tiles_per_frame"])).astype(int)
    pts = our_points()
    byf = {f: g[["x", "y"]].to_numpy() for f, g in pts.groupby("frame")}
    gb = gold_boxes()
    if TILES.exists():
        shutil.rmtree(TILES)
    rows, t0 = [], time.perf_counter()
    splits = {"train": range(*CFG["train_frames"]), "val": range(*CFG["val_frames"])}
    for split, frames in splits.items():
        (TILES / "images" / split).mkdir(parents=True)
        (TILES / "labels" / split).mkdir(parents=True)
        for f in frames:
            g = LUT[read_gray(f)]
            xy = byf.get(f, np.zeros((0, 2)))
            for s in starts:
                if split == "train":
                    hit = (gb[:, 0] <= f) & (f <= gb[:, 1]) & (gb[:, 2] < s + tw) & (gb[:, 3] > s)
                    if hit.any():
                        rows.append(dict(split=split, frame=f, x0=s, kept=False, reason="gold", boxes=0))
                        continue
                x1 = np.clip(xy[:, 0] - b / 2, s, s + tw)
                x2 = np.clip(xy[:, 0] + b / 2, s, s + tw)
                y1 = np.clip(xy[:, 1] - b / 2, 0, H)
                y2 = np.clip(xy[:, 1] + b / 2, 0, H)
                keep = (x2 - x1) * (y2 - y1) >= CFG["min_box_fraction_inside"] * b * b
                lines = [f"0 {((a + c) / 2 - s) / tw:.6f} {((e + d) / 2) / H:.6f} {(c - a) / tw:.6f} {(d - e) / H:.6f}"
                         for a, e, c, d in zip(x1[keep], y1[keep], x2[keep], y2[keep])]
                name = f"f{f:04d}_x{s:04d}"
                ok = cv2.imwrite(str(TILES / "images" / split / f"{name}.png"), g[:, s:s + tw])
                assert ok, name
                (TILES / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
                rows.append(dict(split=split, frame=f, x0=s, kept=True, reason="", boxes=len(lines)))
    (TILES / "data.yaml").write_text(f"path: {TILES.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: cell\n")
    man = pd.DataFrame(rows)
    REC.joinpath(TRAIN_REC).mkdir(parents=True, exist_ok=True)
    man.to_csv(REC / TRAIN_REC / "tile_manifest.csv", index=False)
    s = man.groupby(["split", "kept"]).agg(tiles=("frame", "size"), boxes=("boxes", "sum"))
    print(s.to_string(), f"\n{time.perf_counter() - t0:.1f}s")


def cmd_train():
    import torch
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    tc = CFG["train"]
    m = YOLO(str(WEIGHTS))
    log, ts = [], {}

    def ep_start(tr):
        ts["s"] = time.perf_counter()

    def ep_end(tr):
        dt = time.perf_counter() - ts["s"]
        n = len(tr.train_loader.dataset)
        line = f"epoch {tr.epoch}: train {dt:.1f}s = {n / dt:.0f} img/s (n={n})"
        log.append(line)
        print(line, flush=True)

    def fit_end(tr):
        mt = tr.metrics
        line = (f"epoch {tr.epoch}: P {mt.get('metrics/precision(B)', 0):.3f} R {mt.get('metrics/recall(B)', 0):.3f} "
                f"mAP50 {mt.get('metrics/mAP50(B)', 0):.3f} mAP50-95 {mt.get('metrics/mAP50-95(B)', 0):.3f}")
        log.append(line)
        print(line, flush=True)

    m.add_callback("on_train_epoch_start", ep_start)
    m.add_callback("on_train_epoch_end", ep_end)
    m.add_callback("on_fit_epoch_end", fit_end)
    idle = machine_idle()
    t0 = time.perf_counter()
    m.train(data=str(TILES / "data.yaml"), project=str(YW / "runs"), name="train", exist_ok=False, device=0, plots=False,
            verbose=False, **tc)
    wall = time.perf_counter() - t0
    run = YW / "runs" / "train"
    rec = REC / TRAIN_REC
    rec.mkdir(parents=True, exist_ok=True)
    for src in ("args.yaml", "results.csv", "weights/last.pt"):
        shutil.copy2(run / src, rec / Path(src).name)
    speeds = [float(x.split("= ")[1].split(" ")[0]) for x in log if "img/s" in x]
    timings = {"train_wall_s": round(wall, 1), "img_per_s_epochs_ge1_mean": round(float(np.mean(speeds[1:])), 1) if len(speeds) > 1 else None,
               "gpu_max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "machine_at_start": idle}
    (rec / "train_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    (rec / "train_timings.json").write_text(json.dumps(timings, indent=1), encoding="utf-8")
    print(json.dumps(timings, indent=1))


def cmd_detect():
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    dc = CFG["detect"]
    m = YOLO(str(REC / TRAIN_REC / "last.pt"))
    idle = machine_idle()
    fr, xyxy, conf = [], [], []
    t0 = time.perf_counter()
    bs = dc["batch_frames"]
    for f0 in range(0, T, bs):
        fs = list(range(f0, min(T, f0 + bs)))
        ims = [np.ascontiguousarray(np.repeat(LUT[read_gray(f)][:, :, None], 3, axis=2)) for f in fs]
        res = m.predict(ims, imgsz=dc["imgsz"], conf=dc["conf"], max_det=dc["max_det"], nms=False, quantize=16,
                        batch=len(ims), verbose=False)
        for f, r in zip(fs, res):
            b = r.boxes
            n = len(b)
            fr.append(np.full(n, f, np.int32))
            xyxy.append(b.xyxy.cpu().numpy().astype(np.float32))
            conf.append(b.conf.cpu().numpy().astype(np.float32))
    wall = time.perf_counter() - t0
    rec = REC / TRAIN_REC
    np.savez_compressed(rec / "raw_dets.npz", frame=np.concatenate(fr), xyxy=np.concatenate(xyxy), conf=np.concatenate(conf))
    t = {"detect_wall_s": round(wall, 1), "ms_per_frame": round(1000 * wall / T, 1), "machine_at_start": idle}
    (rec / "detect_timings.json").write_text(json.dumps(t, indent=1), encoding="utf-8")
    print(json.dumps(t, indent=1), sum(len(c) for c in conf), "boxes")


def load_dets(merge_dups=True):
    z = np.load(REC / TRAIN_REC / "raw_dets.npz")
    d = pd.DataFrame(z["xyxy"], columns=["x1", "y1", "x2", "y2"])
    d["frame"], d["conf"] = z["frame"], z["conf"]
    n0 = len(d)
    if merge_dups:
        d = d.sort_values("conf", ascending=False).drop_duplicates(["frame", "x1", "y1", "x2", "y2"]).sort_index()
    d.attrs["exact_duplicates_merged"] = n0 - len(d)
    hi = d[d.conf >= CFG["count_conf"]]
    side = float(np.median(np.concatenate([(hi.x2 - hi.x1).to_numpy(), (hi.y2 - hi.y1).to_numpy()])))
    cx, cy = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
    e = CFG["edge_px"]
    cx = np.where(d.x1 <= e, d.x2 - side / 2, np.where(d.x2 >= W - e, d.x1 + side / 2, cx))
    cy = np.where(d.y1 <= e, d.y2 - side / 2, np.where(d.y2 >= H - e, d.y1 + side / 2, cy))
    d["cx"], d["cy"] = cx, cy
    roi = cv2.imread(str(ROI_MASK), cv2.IMREAD_GRAYSCALE) > 0
    xi = np.clip(np.round(d.cx).astype(int), 0, W - 1)
    yi = np.clip(np.round(d.cy).astype(int), 0, H - 1)
    d["in_roi"] = roi[yi, xi]
    return d, side


def hungarian(ours, dets, tol):
    if not len(dets) or not len(ours):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    D = np.hypot(ours[:, None, 0] - dets[None, :, 0], ours[:, None, 1] - dets[None, :, 1])
    i, j = linear_sum_assignment(np.where(D <= tol, D, 1e6))
    ok = D[i, j] <= tol
    return i[ok], j[ok], D[i[ok], j[ok]]


def cmd_gate():
    g = CFG["gate_G1"]
    d, side = load_dets()
    d = d[d.in_roi & (d.conf >= CFG["count_conf"])]
    pts = our_points()
    frames = range(*g["frames"])
    tp = n_ours = n_det = pair_n = pair_both = 0
    errs = []
    for f in frames:
        ours = pts.loc[pts.frame == f, ["x", "y"]].to_numpy()
        dd = d.loc[d.frame == f, ["cx", "cy"]].to_numpy()
        i, j, dist = hungarian(ours, dd, g["tol_px"])
        tp += len(i)
        n_ours += len(ours)
        n_det += len(dd)
        errs += dist.tolist()
        mi = set(i.tolist())
        for a, b in cKDTree(ours).query_pairs(8):
            pair_n += 1
            pair_both += (a in mi) and (b in mi)
    nf = len(frames)
    res = {"frames": [frames.start, frames.stop - 1], "recall": round(tp / n_ours, 3), "precision": round(tp / n_det, 3),
           "dets_per_frame": round(n_det / nf, 1), "ours_per_frame": round(n_ours / nf, 1),
           "median_centre_err_px": round(float(np.median(errs)), 2), "close_pairs_both_found": f"{pair_both}/{pair_n}",
           "median_box_side_px": round(side, 1)}
    res["exact_duplicate_boxes_merged_all_frames"] = int(load_dets()[0].attrs["exact_duplicates_merged"])
    res["PASS"] = bool(res["recall"] >= g["min_recall"] and g["dets_per_frame"][0] <= res["dets_per_frame"] <= g["dets_per_frame"][1])
    (REC / TRAIN_REC / "gate_G1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def tracker_cfgs():
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml
    t1 = dict(YAML.load(check_yaml("bytetrack.yaml")))
    t2 = dict(t1, **CFG["T2_overrides"])
    return {"T1": t1, "T2": t2}


def run_bytetrack(cfg, frames_boxes, centres, check_dups=True):
    """frames_boxes[f] = (n,6) x1 y1 x2 y2 conf cls; centres[f] = (n,2) exported point per box."""
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    trk = BYTETracker(SimpleNamespace(**cfg))
    out = []
    for f in range(T):
        data = frames_boxes.get(f, np.zeros((0, 6), np.float32))
        tr = trk.update(Boxes(data, (H, W)), None)
        if len(tr):
            idx = tr[:, -1].astype(int)
            c = centres[f][idx]
            out.append(pd.DataFrame({"frame": f, "track_id": tr[:, 4].astype(np.int64), "x": c[:, 0], "y": c[:, 1]}))
    o = pd.concat(out, ignore_index=True)
    o["point_type"] = "local_detection"
    if check_dups:
        assert not o.duplicated(["frame", "x", "y"]).any(), "a detection was exported twice"
    return o


def cmd_track_nomerge():
    """Sensitivity record for the post-freeze duplicate merge: T2 on the detections without merging exact duplicates."""
    d, side = load_dets(merge_dups=False)
    d = d[d.in_roi]
    fb, ce = {}, {}
    for f, g in d.groupby("frame"):
        fb[f] = np.column_stack([g[["x1", "y1", "x2", "y2", "conf"]].to_numpy(np.float32), np.zeros(len(g), np.float32)])
        ce[f] = g[["cx", "cy"]].to_numpy()
    o = run_bytetrack(tracker_cfgs()["T2"], fb, ce, check_dups=False)
    dup = int(o.duplicated(["frame", "x", "y"]).sum())
    write_record("sensitivity/armD_T2_nomerge", o, {"tracker": "T2", "detections": "raw_dets.npz in ROI, exact duplicates NOT merged"},
                 {}, [f"output points {len(o)}; points exported twice {dup}"])
    print(len(o), "points", o.track_id.nunique(), "tracks", dup, "exported twice")


def cmd_track():
    d, side = load_dets()
    ndup = int(d.attrs["exact_duplicates_merged"])
    d = d[d.in_roi]
    d.attrs["exact_duplicates_merged"] = ndup
    fb, ce = {}, {}
    for f, g in d.groupby("frame"):
        fb[f] = np.column_stack([g[["x1", "y1", "x2", "y2", "conf"]].to_numpy(np.float32), np.zeros(len(g), np.float32)])
        ce[f] = g[["cx", "cy"]].to_numpy()
    n_hi = int((d.conf >= CFG["count_conf"]).sum())
    for name, cfg in tracker_cfgs().items():
        t0 = time.perf_counter()
        o = run_bytetrack(cfg, fb, ce)
        wall = time.perf_counter() - t0
        write_record(f"armD_{name}", o, {"tracker": cfg, "detections": "raw_dets.npz in ROI, all conf >= detect conf",
                                         "exact_duplicate_boxes_merged": int(d.attrs.get("exact_duplicates_merged", -1)),
                                         "export": "raw detection centre (edge rule), not the Kalman box", "median_box_side": side},
                     {"track_wall_s": round(wall, 1), "machine": machine_idle()},
                     [f"output points {len(o)}; in-ROI detections conf>={CFG['count_conf']}: {n_hi}; "
                      f"share output {len(o) / n_hi:.3f}"])
        print(name, len(o), "points", o.track_id.nunique(), "tracks", f"{wall:.1f}s")


def cmd_control():
    _, side = load_dets()
    b = round(side)
    pts = our_points()
    fb, ce = {}, {}
    for f, g in pts.groupby("frame"):
        xy = g[["x", "y"]].to_numpy(np.float32)
        n = len(xy)
        fb[f] = np.column_stack([xy - b / 2, xy + b / 2, np.full(n, CFG["control_conf"], np.float32), np.zeros(n, np.float32)]).astype(np.float32)
        ce[f] = g[["x", "y"]].to_numpy()
    for name, cfg in tracker_cfgs().items():
        t0 = time.perf_counter()
        o = run_bytetrack(cfg, fb, ce)
        wall = time.perf_counter() - t0
        write_record(f"btours_{name}", o, {"tracker": cfg, "input": "t2_final local_detection points as square boxes",
                                           "box_side_px": b, "conf": CFG["control_conf"]},
                     {"track_wall_s": round(wall, 1)},
                     [f"output points {len(o)} of {len(pts)} ({len(o) / len(pts):.3f})"])
        print(name, len(o), "of", len(pts), "points", o.track_id.nunique(), "tracks", f"{wall:.1f}s")


if __name__ == "__main__":
    {"tiles": cmd_tiles, "train": cmd_train, "detect": cmd_detect, "gate": cmd_gate,
     "track": cmd_track, "control": cmd_control, "track_nomerge": cmd_track_nomerge}[sys.argv[1]]()
