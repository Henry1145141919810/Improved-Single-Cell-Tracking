"""生成 rs69_fix_stitch 两套 0.5 倍速本地复核视频并同步到桌面：
1) 旧十个断点修复前后对比（左：原图 x6.5；中：修复前 rs68_cand_stitch；右：修复后 rs69_fix_stitch）——直观复核 195@#469、369@#959、693@#1714、790@#1832 等修复效果；
2) rs69_fix_stitch 新抽十个非墙边随机断点（左：原图 x6.5；中：主线 rs56_mainline；右：rs69_fix_stitch）及自审图。"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("RS69_SNAPSHOT", Path(__file__).resolve().parents[1]))
N_HOME = ROOT.parent / "20261126n_主_幽灵争抢归属"
RAW_DIR = Path(os.environ.get("TRACK_RAW_FRAMES", ROOT / "data" / "raw_frames" / "160_degrees_WithSC"))
ROI_DIR = N_HOME / "data" / "frames" / "chunk_only" / "_roi_cropped"

DEST_69 = ROOT / "全长" / "rs69_fix_stitch"
DEST_69_RAW = ROOT / "全长" / "rs69_fix"
DEST_68 = ROOT / "全长" / "rs68_cand_stitch"
DEST_56 = N_HOME / "全长" / "rs56_mainline"

DESK_OUT = Path(os.environ.get("BREAK_VIDEO_OUT", ROOT / "runs" / "break_videos_rs69"))
OLD_CMP_DIR = DESK_OUT / "01_上次十个断点_修复前后对比"
NEW_SMP_DIR = DESK_OUT / "02_rs69新抽十个随机断点"
OLD_CMP_DIR.mkdir(parents=True, exist_ok=True)
NEW_SMP_DIR.mkdir(parents=True, exist_ok=True)


def render_clip(vpath, all_writer, f_start, f_end, bf, ex, ey, tgt_tid_right, by_f_mid, by_f_right,
                read_raw, W, H, hdr_prefix, mid_label, right_label):
    PW, PH = 480, 420
    CW, CH = 120, 105
    VW, VH = PW * 3, PH + 64
    FPS = 7.5
    cx = min(max(int(round(ex)), CW), W - CW)
    cy = min(max(int(round(ey)), CH), H - CH)
    x0, y0 = cx - CW, cy - CH

    w_one = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VW, VH))
    assert w_one.isOpened()

    sample_f_offsets = [-7, -3, -1, 0, 3, 7, 12]
    sample_tiles = []

    for f in range(f_start, f_end + 1):
        raw_im = read_raw(f)
        sub = raw_im[y0:y0 + 2 * CH, x0:x0 + 2 * CW].astype(np.float32)
        bg = float(np.median(sub))
        disp = np.clip((sub - bg) * 6.5 + 10.0, 0, 255).astype(np.uint8)
        base_bgr = cv2.cvtColor(cv2.resize(disp, (PW, PH), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

        p_raw = base_bgr.copy()
        p_mid = base_bgr.copy()
        p_rgt = base_bgr.copy()

        gm = by_f_mid.get(f)
        if gm is not None:
            inm = gm[(gm.x >= x0) & (gm.x < x0 + 2 * CW) & (gm.y >= y0) & (gm.y < y0 + 2 * CH)]
            for r in inm.itertuples():
                px, py = int(round((r.x - x0) * 2)), int(round((r.y - y0) * 2))
                cv2.circle(p_mid, (px, py), 10, (130, 235, 130), 1, cv2.LINE_AA)
                cv2.putText(p_mid, str(int(r.track_id)), (min(PW - 38, px + 10), max(16, py - 6)), 0, 0.45, (150, 255, 150), 1, cv2.LINE_AA)

        if f >= bf:
            lx, ly = int(round((ex - x0) * 2)), int(round((ey - y0) * 2))
            cv2.drawMarker(p_rgt, (lx, ly), (255, 150, 70), cv2.MARKER_TILTED_CROSS, 12, 1, cv2.LINE_AA)
        gr = by_f_right.get(f)
        if gr is not None:
            inr = gr[(gr.x >= x0) & (gr.x < x0 + 2 * CW) & (gr.y >= y0) & (gr.y < y0 + 2 * CH)]
            for r in inr.itertuples():
                px, py = int(round((r.x - x0) * 2)), int(round((r.y - y0) * 2))
                is_tgt = (tgt_tid_right is not None) and (int(r.track_id) == int(tgt_tid_right))
                col = (40, 225, 255) if is_tgt else (130, 235, 130)
                cv2.circle(p_rgt, (px, py), 12 if is_tgt else 9, col, 2 if is_tgt else 1, cv2.LINE_AA)
                cv2.putText(p_rgt, str(int(r.track_id)), (min(PW - 40, px + 11), max(16, py - 6)), 0, 0.48 if is_tgt else 0.44, col, 1, cv2.LINE_AA)

        canvas = np.zeros((VH, VW, 3), dtype=np.uint8)
        canvas[36:36 + PH] = np.hstack([p_raw, p_mid, p_rgt])
        cv2.line(canvas, (PW, 36), (PW, 36 + PH), (70, 70, 70), 1)
        cv2.line(canvas, (2 * PW, 36), (2 * PW, 36 + PH), (70, 70, 70), 1)

        hdr = f"{hdr_prefix}   Frame #{f} (ref #{bf}, {f - bf:+d})"
        cv2.putText(canvas, hdr, (10, 24), 0, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
        for pi, title in enumerate(["Left: Pre-cleanup Raw (x6.5 contrast)", mid_label, right_label]):
            cv2.putText(canvas, title, (pi * PW + 8, VH - 8), 0, 0.45, (210, 210, 210), 1, cv2.LINE_AA)

        w_one.write(canvas)
        if all_writer is not None:
            all_writer.write(canvas)

        if (f - bf) in sample_f_offsets:
            tile = cv2.resize(p_rgt, (220, 192), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"#{f}", (4, 15), 0, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
            sample_tiles.append(tile)

    w_one.release()
    cap = cv2.VideoCapture(str(vpath))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_r, _ = cap.read()
    cap.release()
    assert ok_r and nf == (f_end - f_start + 1), f"Failed video check: {vpath}"
    return sample_tiles


def main():
    crop = json.loads((ROI_DIR / "roi_crop.json").read_text(encoding="utf-8"))
    y0c, y1c, x0c, x1c = crop["source_bounds_yx"]
    wall = cv2.imdecode(np.fromfile(str(ROI_DIR / "wall_mask.png"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    H, W = wall_dt.shape[:2]

    p69 = pd.read_csv(DEST_69 / "all_track_points.csv").sort_values(["track_id", "frame"])
    p68 = pd.read_csv(DEST_68 / "all_track_points.csv").sort_values(["track_id", "frame"])
    p56 = pd.read_csv(DEST_56 / "all_track_points.csv").sort_values(["track_id", "frame"])
    os_log = pd.read_csv(DEST_69_RAW / "overlap_split_log.csv")

    by_f69 = {int(f): g for f, g in p69.groupby("frame")}
    by_f68 = {int(f): g for f, g in p68.groupby("frame")}
    by_f56 = {int(f): g for f, g in p56.groupby("frame")}

    raw_cache: dict[int, np.ndarray] = {}
    def read_raw(f: int) -> np.ndarray:
        if f not in raw_cache:
            if len(raw_cache) >= 64:
                raw_cache.pop(next(iter(raw_cache)))
            im = cv2.imdecode(np.fromfile(str(RAW_DIR / f"160_degrees_WithSC{f}.jpg"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            raw_cache[f] = im[y0c:y1c, x0c:x1c]
        return raw_cache[f]

    # 1) 渲染上次十个断点的修复前后对比视频
    old_df = pd.read_csv(os.environ["RS68_SAMPLE_LIST"])
    VW, VH = 480 * 3, 420 + 64
    old_all = cv2.VideoWriter(str(OLD_CMP_DIR / "上次十个断点_修复前后合集_0.5倍速.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 7.5, (VW, VH))
    old_sheets = []
    for _, row in old_df.iterrows():
        idx = int(row["例"])
        bf = int(row["断点帧"])
        ex, ey = float(row["断前x"]), float(row["断前y"])
        f_start, f_end = int(row["开始帧"]), int(row["结束帧"])
        m69 = p69[(p69.frame == bf - 1) & (np.hypot(p69.x - ex, p69.y - ey) <= 8.0)]
        t69 = int(m69.iloc[0].track_id) if len(m69) else None
        len69 = len(p69[p69.track_id == t69]) if t69 is not None else 0
        vname = f"{idx:02d}_原帧{bf}_旧轨{int(row['拼接后轨号'])}_新轨{t69}.mp4"
        tiles = render_clip(
            OLD_CMP_DIR / vname, old_all, f_start, f_end, bf, ex, ey, t69,
            by_f68, by_f69, read_raw, W, H,
            f"OldCase #{idx:02d} | rs68 broke #{bf} -> rs69 T{t69}(len={len69})",
            "Mid: rs68_cand_stitch (Before fix)",
            "Right: rs69_fix_stitch (After fix, Yellow=target)",
        )
        if tiles:
            old_sheets.append(np.hstack(tiles))
    old_all.release()
    if len(old_sheets) >= 10:
        cv2.imencode(".png", np.vstack(old_sheets[:5]))[1].tofile(str(OLD_CMP_DIR / "旧十例修复后自审_01.png"))
        cv2.imencode(".png", np.vstack(old_sheets[5:10]))[1].tofile(str(OLD_CMP_DIR / "旧十例修复后自审_02.png"))

    # 2) 从 rs69_fix_stitch 重新随机抽 10 个非墙边内部终点（种子 2026112702，避免与上次完全重样）
    os_by_online: dict[int, list[int]] = {}
    for r in os_log[os_log.action == "split"].itertuples(index=False):
        f = int(r.frame)
        for s in str(r.tracks).split(";"):
            if s.strip().lstrip("-").isdigit():
                os_by_online.setdefault(int(s), []).append(f)

    cands_contact, cands_plain = [], []
    for tid, g in p69.groupby("track_id"):
        if len(g) < 10:
            continue
        last = g.iloc[-1]
        ef = int(last.frame)
        if ef >= 2045 or ef < 15:
            continue
        ex, ey = float(last.x), float(last.y)
        xi, yi = min(W - 1, max(0, int(round(ex)))), min(H - 1, max(0, int(round(ey))))
        wdist = float(wall_dt[yi, xi])
        if wdist <= 10.0:
            continue
        on_ids = set(g.tail(15).online_track_id.astype(int).unique())
        recent_splits = [sf for oid in on_ids for sf in os_by_online.get(oid, []) if ef - 20 <= sf <= ef]
        last_split = max(recent_splits) if recent_splits else np.nan
        item = dict(
            tid=int(tid), break_f=ef + 1, last_f=ef, ex=ex, ey=ey,
            n_pts=len(g), wdist=round(wdist, 1), last_split=last_split,
            group="相遇后" if recent_splits else "普通",
        )
        (cands_contact if recent_splits else cands_plain).append(item)

    print(f"rs69 non-wall interior endpoints: contact={len(cands_contact)}, plain={len(cands_plain)} (total={len(cands_contact)+len(cands_plain)})")
    rng = np.random.default_rng(202611272)
    n_c = min(5, len(cands_contact))
    n_p = min(10 - n_c, len(cands_plain))
    picks = [cands_contact[i] for i in sorted(rng.choice(len(cands_contact), size=n_c, replace=False))] + \
            [cands_plain[i] for i in sorted(rng.choice(len(cands_plain), size=n_p, replace=False))]

    new_all = cv2.VideoWriter(str(NEW_SMP_DIR / "rs69_新抽十个断点合集_0.5倍速.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 7.5, (VW, VH))
    manifest_rows, new_sheets = [], []
    for idx, it in enumerate(picks, 1):
        bf, tid = it["break_f"], it["tid"]
        f_start, f_end = max(0, bf - 15), min(2066, bf + 20)
        vname = f"{idx:02d}_帧{bf}_轨{tid}.mp4"
        sp_txt = f"LastSplit #{int(it['last_split'])}" if pd.notna(it["last_split"]) else "Plain"
        tiles = render_clip(
            NEW_SMP_DIR / vname, new_all, f_start, f_end, bf, it["ex"], it["ey"], tid,
            by_f56, by_f69, read_raw, W, H,
            f"NewSample {idx:02d}/10 | ID={tid} (len={it['n_pts']}) | Wall={it['wdist']}px [{sp_txt}]",
            "Mid: rs56_mainline (current mainline)",
            "Right: rs69_fix_stitch (Yellow=target, Blue x=last pos)",
        )
        if tiles:
            new_sheets.append(np.hstack(tiles))
        manifest_rows.append({
            "例": idx, "断点帧": bf, "拼接后轨号": tid, "轨迹总点数": it["n_pts"],
            "开始帧": f_start, "结束帧": f_end, "断前x": round(it["ex"], 1), "断前y": round(it["ey"], 1),
            "视频": vname, "分组": it["group"], "最后切分帧": it["last_split"], "末点墙距px": it["wdist"],
        })
    new_all.release()
    df_m = pd.DataFrame(manifest_rows)
    df_m.to_csv(NEW_SMP_DIR / "新抽样清单.csv", index=False, encoding="utf-8-sig")
    if len(new_sheets) >= 10:
        cv2.imencode(".png", np.vstack(new_sheets[:5]))[1].tofile(str(NEW_SMP_DIR / "新十例自审_01.png"))
        cv2.imencode(".png", np.vstack(new_sheets[5:10]))[1].tofile(str(NEW_SMP_DIR / "新十例自审_02.png"))
    print(df_m.to_string(index=False))


if __name__ == "__main__":
    main()
