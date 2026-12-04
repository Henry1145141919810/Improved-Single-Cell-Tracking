"""从 rs68_cand_stitch 全长结果中按分层随机规则抽取 10 个非墙边终点（5 个相遇后 + 5 个普通），
生成 0.5 倍速（7.5 fps）三栏对比视频（左：clean up 前原图；中：rs56_mainline；右：rs68_cand_stitch）及合集与自审图。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPS = ROOT.parent
N_HOME = SNAPS / "20261126n_主_幽灵争抢归属"
RAW_DIR = Path(os.environ.get("TRACK_RAW_FRAMES", ROOT / "data" / "raw_frames" / "160_degrees_WithSC"))
ROI_DIR = N_HOME / "data" / "frames" / "chunk_only" / "_roi_cropped"

DEST_68 = ROOT / "全长" / "rs68_cand_stitch"
DEST_68_RAW = ROOT / "全长" / "rs68_cand"
DEST_56 = N_HOME / "全长" / "rs56_mainline"
OUT_DIR = DEST_68 / "拼接后十个非墙边终点"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    crop = json.loads((ROI_DIR / "roi_crop.json").read_text(encoding="utf-8"))
    y0c, y1c, x0c, x1c = crop["source_bounds_yx"]
    wall = cv2.imdecode(np.fromfile(str(ROI_DIR / "wall_mask.png"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    H, W = wall_dt.shape[:2]

    p68 = pd.read_csv(DEST_68 / "all_track_points.csv").sort_values(["track_id", "frame"])
    p56 = pd.read_csv(DEST_56 / "all_track_points.csv").sort_values(["track_id", "frame"])
    os_log = pd.read_csv(DEST_68_RAW / "overlap_split_log.csv")

    # 建立在线轨号参与切分的帧集合
    os_by_online: dict[int, list[int]] = {}
    for r in os_log[os_log.action == "split"].itertuples(index=False):
        f = int(r.frame)
        for s in str(r.tracks).split(";"):
            if s.strip().lstrip("-").isdigit():
                os_by_online.setdefault(int(s), []).append(f)

    # 收集所有非墙边内部终点（排除片尾 >=2045，实测点数 >= 10，末点离墙 > 10 px）
    cands_contact, cands_plain = [], []
    for tid, g in p68.groupby("track_id"):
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
            tid=int(tid),
            break_f=ef + 1,
            last_f=ef,
            ex=ex,
            ey=ey,
            n_pts=len(g),
            wdist=round(wdist, 1),
            last_split=last_split,
            group="相遇后" if recent_splits else "普通",
        )
        (cands_contact if recent_splits else cands_plain).append(item)

    print(f"Total non-wall interior endpoints: contact={len(cands_contact)}, plain={len(cands_plain)}")
    rng = np.random.default_rng(20261127)
    n_c = min(5, len(cands_contact))
    n_p = min(10 - n_c, len(cands_plain))
    pick_c = [cands_contact[i] for i in sorted(rng.choice(len(cands_contact), size=n_c, replace=False))]
    pick_p = [cands_plain[i] for i in sorted(rng.choice(len(cands_plain), size=n_p, replace=False))]
    picks = pick_c + pick_p

    raw_cache: dict[int, np.ndarray] = {}

    def read_raw(f: int) -> np.ndarray:
        if f not in raw_cache:
            if len(raw_cache) >= 48:
                raw_cache.pop(next(iter(raw_cache)))
            im = cv2.imdecode(np.fromfile(str(RAW_DIR / f"160_degrees_WithSC{f}.jpg"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            raw_cache[f] = im[y0c:y1c, x0c:x1c]
        return raw_cache[f]

    # 按帧索引加速
    by_f68 = {int(f): g for f, g in p68.groupby("frame")}
    by_f56 = {int(f): g for f, g in p56.groupby("frame")}

    PW, PH = 480, 420      # 单栏尺寸（裁剪窗口 240x210 放大 2x）
    CW, CH = 120, 105      # 半宽半高 -> 240x210 原图视野
    VW, VH = PW * 3, PH + 64
    FPS = 7.5

    all_writer = cv2.VideoWriter(str(OUT_DIR / "rs68_拼接后十个断点_0.5倍速.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VW, VH))
    assert all_writer.isOpened()

    manifest_rows = []
    sheet_rows = []

    for idx, it in enumerate(picks, 1):
        bf = it["break_f"]
        tid = it["tid"]
        f_start = max(0, bf - 15)
        f_end = min(2066, bf + 20)
        cx = min(max(int(round(it["ex"])), CW), W - CW)
        cy = min(max(int(round(it["ey"])), CH), H - CH)
        x0, y0 = cx - CW, cy - CH

        vname = f"{idx:02d}_帧{bf}_轨{tid}.mp4"
        vpath = OUT_DIR / vname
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
            p_old = base_bgr.copy()
            p_new = base_bgr.copy()

            # 旧主线 rs56_mainline
            g56 = by_f56.get(f)
            if g56 is not None:
                in56 = g56[(g56.x >= x0) & (g56.x < x0 + 2 * CW) & (g56.y >= y0) & (g56.y < y0 + 2 * CH)]
                for r in in56.itertuples():
                    px, py = int(round((r.x - x0) * 2)), int(round((r.y - y0) * 2))
                    cv2.circle(p_old, (px, py), 10, (130, 235, 130), 1, cv2.LINE_AA)
                    cv2.putText(p_old, str(int(r.track_id)), (min(PW - 38, px + 10), max(16, py - 6)), 0, 0.45, (150, 255, 150), 1, cv2.LINE_AA)

            # 新候选 rs68_cand_stitch（黄色=目标轨，绿色=邻轨，断后蓝叉=最后实测位置）
            if f >= bf:
                lx, ly = int(round((it["ex"] - x0) * 2)), int(round((it["ey"] - y0) * 2))
                cv2.drawMarker(p_new, (lx, ly), (255, 150, 70), cv2.MARKER_TILTED_CROSS, 12, 1, cv2.LINE_AA)
            g68 = by_f68.get(f)
            if g68 is not None:
                in68 = g68[(g68.x >= x0) & (g68.x < x0 + 2 * CW) & (g68.y >= y0) & (g68.y < y0 + 2 * CH)]
                for r in in68.itertuples():
                    px, py = int(round((r.x - x0) * 2)), int(round((r.y - y0) * 2))
                    is_tgt = int(r.track_id) == tid
                    col = (40, 225, 255) if is_tgt else (130, 235, 130)
                    cv2.circle(p_new, (px, py), 12 if is_tgt else 9, col, 2 if is_tgt else 1, cv2.LINE_AA)
                    cv2.putText(p_new, str(int(r.track_id)), (min(PW - 40, px + 11), max(16, py - 6)), 0, 0.48 if is_tgt else 0.44, col, 1, cv2.LINE_AA)

            canvas = np.zeros((VH, VW, 3), dtype=np.uint8)
            canvas[36:36 + PH] = np.hstack([p_raw, p_old, p_new])
            cv2.line(canvas, (PW, 36), (PW, 36 + PH), (70, 70, 70), 1)
            cv2.line(canvas, (2 * PW, 36), (2 * PW, 36 + PH), (70, 70, 70), 1)

            sp_txt = f"LastSplit #{int(it['last_split'])}" if pd.notna(it["last_split"]) else "Plain"
            hdr = f"{idx:02d}/10   Frame #{f}   Break #{bf} (offset {f - bf:+d})   Target ID={tid} (len={it['n_pts']})   WallDist={it['wdist']}px   [{sp_txt}]"
            cv2.putText(canvas, hdr, (10, 24), 0, 0.56, (245, 245, 245), 1, cv2.LINE_AA)
            for pi, title in enumerate([
                "Left: Pre-cleanup Raw (x6.5 contrast)",
                "Mid: rs56_mainline (current mainline)",
                "Right: rs68_cand_stitch (Yellow=target, Blue x=last pos)",
            ]):
                cv2.putText(canvas, title, (pi * PW + 8, VH - 8), 0, 0.46, (210, 210, 210), 1, cv2.LINE_AA)

            w_one.write(canvas)
            all_writer.write(canvas)

            if (f - bf) in sample_f_offsets:
                tile = cv2.resize(p_new, (220, 192), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, f"{idx:02d}|ID{tid}|#{f}", (4, 15), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                sample_tiles.append(tile)

        w_one.release()
        cap = cv2.VideoCapture(str(vpath))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok_r, _ = cap.read()
        cap.release()
        assert ok_r and nf == (f_end - f_start + 1), f"Failed video check: {vpath}"

        if sample_tiles:
            sheet_rows.append(np.hstack(sample_tiles))

        manifest_rows.append({
            "例": idx,
            "断点帧": bf,
            "拼接后轨号": tid,
            "轨迹总点数": it["n_pts"],
            "开始帧": f_start,
            "结束帧": f_end,
            "断前x": round(it["ex"], 1),
            "断前y": round(it["ey"], 1),
            "视频": vname,
            "分组": it["group"],
            "最后切分帧": it["last_split"],
            "末点墙距px": it["wdist"],
        })

    all_writer.release()
    df_m = pd.DataFrame(manifest_rows)
    df_m.to_csv(OUT_DIR / "抽样清单.csv", index=False, encoding="utf-8-sig")

    if len(sheet_rows) >= 10:
        ok1, b1 = cv2.imencode(".png", np.vstack(sheet_rows[:5]))
        b1.tofile(str(OUT_DIR / "断点自审_01.png"))
        ok2, b2 = cv2.imencode(".png", np.vstack(sheet_rows[5:10]))
        b2.tofile(str(OUT_DIR / "断点自审_02.png"))

    print(df_m.to_string(index=False))


if __name__ == "__main__":
    main()
