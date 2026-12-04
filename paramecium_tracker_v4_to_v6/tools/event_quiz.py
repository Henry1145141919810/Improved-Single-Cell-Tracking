"""秒级事件 Quiz：直接把已跑好的全长事件前数据传进引擎（或切片运行离线模块），1–2秒验证单个事件并生成三栏半速视频。

用法：
    python quiz.py                              跑全部事件
    python quiz.py 01_228_307 02a_114_split     只跑指定事件
    python quiz.py --variants rs51_pair rs63_t  指定对照变体与候选变体
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection_library import DetectorConfig
from duplicate_ride import raw_frame_reader, trim_duplicate_rides
from ghost_trim import ContactEvidence, GhostConfig, trim_ghosts
from quiz_state import build_injected_state
from tracker_core import run_tracking

SNAPS = Path(os.environ.get("QUIZ_SNAPSHOTS", ROOT.parent))
FRAMES_HOME = SNAPS / "20261126n_主_幽灵争抢归属"
M51_DIR = SNAPS / "20261125m_B_回溯保护与两轨比较" / "全长" / "rs51_pair"
N54_DIR = FRAMES_HOME / "全长" / "rs54_confirmed"
RAW_DIR = Path(os.environ.get("TRACK_RAW_FRAMES", ROOT / "data" / "raw_frames" / "160_degrees_WithSC"))
ROI_DIR = FRAMES_HOME / "data" / "frames" / "chunk_only" / "_roi_cropped"
CACHE_DIR = Path(os.environ.get("QUIZ_CACHE", ROOT / "runs" / "quiz_state_cache"))

FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
FONT_SM = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
PALETTE = ["#ffd944", "#5cd9e3", "#ff7b72", "#7ee787", "#d2a8ff", "#ffa657", "#79c0ff", "#f778ba", "#e3b341", "#56d364"]


def load_variants_dict():
    """只提取 run_experiments.py 里的 VARIANTS 字典定义与相对 ASCII 帧路径，不触发顶层运行脚本。"""
    import os
    os.chdir(FRAMES_HOME)  # Windows cv2.imread 必须走 ASCII 相对路径
    src = (ROOT / "run_experiments.py").read_text(encoding="utf-8")
    cut = src.index('\nif wanted == ["--stitch-reviewed-full"]:')
    header = src[:cut]
    ns = {"__file__": str(ROOT / "run_experiments.py"), "__name__": "_variants_loader"}
    old_argv = list(sys.argv)
    old_env = dict(os.environ)
    try:
        sys.argv = [str(ROOT / "run_experiments.py"), "rs51_pair"]
        os.environ["TRACK_FRAMES"] = r"data\frames\chunk_only"
        os.environ["START_FRAME"] = "0"
        os.environ["N_FRAMES"] = "2067"
        exec(compile(header, str(ROOT / "run_experiments.py"), "exec"), ns)
    finally:
        sys.argv = old_argv
        os.environ.clear()
        os.environ.update(old_env)
    return ns["VARIANTS"], ns["det"], ns["roi"], ns["wall"], ns["paths"]


class ReferenceData:
    def __init__(self, frame_paths: list[Path]):
        self._online51 = None
        self._os51 = None
        self._pts54 = None
        self._ghost51 = None
        self._bk_owner51 = None
        self._bk51 = None
        self.frame_paths = frame_paths
        crop = json.loads((ROI_DIR / "roi_crop.json").read_text(encoding="utf-8"))
        self.y0, self.y1, self.x0, self.x1 = crop["source_bounds_yx"]

        self._raw_cache: dict[int, np.ndarray] = {}

    def read_raw(self, abs_f: int) -> np.ndarray:
        abs_f = int(abs_f)
        if abs_f not in self._raw_cache:
            if len(self._raw_cache) >= 24:
                self._raw_cache.pop(next(iter(self._raw_cache)))
            buf = np.fromfile(str(RAW_DIR / f"160_degrees_WithSC{abs_f}.jpg"), dtype=np.uint8)
            im = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            self._raw_cache[abs_f] = im[self.y0:self.y1, self.x0:self.x1]
        return self._raw_cache[abs_f]

    @property
    def online51(self) -> pd.DataFrame:
        if self._online51 is None:
            self._online51 = pd.read_csv(M51_DIR / "online_points.csv.gz")
        return self._online51

    @property
    def os51(self) -> pd.DataFrame:
        if self._os51 is None:
            self._os51 = pd.read_csv(M51_DIR / "overlap_split_log.csv")
        return self._os51

    @property
    def pts54(self) -> pd.DataFrame:
        if self._pts54 is None:
            self._pts54 = pd.read_csv(N54_DIR / "all_track_points.csv")
        return self._pts54

    @property
    def ghost51(self) -> pd.DataFrame:
        if self._ghost51 is None:
            self._ghost51 = pd.read_csv(M51_DIR / "ghost_segments.csv")
        return self._ghost51


def run_event_variant(event: dict, vname: str, spec: dict, det: DetectorConfig, roi: np.ndarray, wall: np.ndarray, ref: ReferenceData):
    """对单个事件运行指定变体，返回 (real_points_df, summary_note_str, elapsed_sec)。"""
    t0 = time.time()
    mode = event["mode"]
    f0, f1 = event["frames"]
    tail = int(event.get("tail", 8))

    if mode == "online_inject":
        pre = int(event.get("pre", 8))
        start_abs = max(0, f0 - pre)
        end_abs = min(len(ref.frame_paths) - 1, f1 + tail)
        n_win = end_abs - start_abs + 1
        cfg = spec["cfg"]
        init_state = build_injected_state(
            ref.online51, ref.os51, ref.frame_paths, start_abs, n_win, det, cfg, roi, wall, CACHE_DIR
        )
        res = run_tracking(ref.frame_paths[start_abs:end_abs + 1], roi, wall, det, cfg, log=lambda *_: None,
                           initial_state=init_state, read_raw=lambda f: ref.read_raw(start_abs + f))
        pts = res["points"].copy()
        pts["frame"] = pts["frame"].astype(int) + start_abs
        pts = pts[(pts.frame >= f0 - 4) & (pts.frame <= end_abs) & (pts.point_type == "local_detection")].copy()
        notes = []
        if "fast_reacquire_log" in res and not res["fast_reacquire_log"].empty:
            fl = res["fast_reacquire_log"].copy()
            fl["frame"] += start_abs
            fl = fl[fl.frame.between(f0, f1)]
            for r in fl.itertuples():
                notes.append(f"#{int(r.frame)} fast_reacquire: tid={int(r.track_id)}(gap={int(r.gap)})")
        if "coast_log" in res and not res["coast_log"].empty:
            cl = res["coast_log"].copy()
            cl["frame"] += start_abs
            cl = cl[cl.frame.between(f0, f1)]
            for r in cl.itertuples():
                notes.append(f"#{int(r.frame)} coast: tid={int(r.track_id)}@{r.x:.0f},{r.y:.0f}")
        if "dipole_continuation_log" in res and not res["dipole_continuation_log"].empty:
            dl = res["dipole_continuation_log"].copy()
            dl["frame"] += start_abs
            dl = dl[dl.frame.between(f0, f1)]
            for r in dl.itertuples():
                notes.append(f"#{int(r.frame)} dipole(k={int(r.stride)}): tid={int(r.track_id)}@{r.x:.0f},{r.y:.0f}")
        if "backtrack_log" in res and not res["backtrack_log"].empty:
            bl = res["backtrack_log"].copy()
            bl["frame"] += start_abs
            bl = bl[bl.frame.between(f0, f1) & (bl.chosen != "base")]
            cx, cy = event["xy"]
            half = int(event.get("size", 180)) / 2 + 20
            near_tids = set(pts[(pts.x - cx).abs().le(half) & (pts.y - cy).abs().le(half)].track_id.astype(int))
            bl = bl[bl.track_id.isin(near_tids)]
            for r in bl.itertuples():
                notes.append(f"#{int(r.frame)} bk:{r.track_id}->{r.chosen}")
        return pts, (" | ".join(notes) or "常规在线匹配"), time.time() - t0

    elif mode == "offline_ghost":
        # Slice online tracks near event box over [f0-40, f1+40] so sliding windows & context are intact
        cx, cy = event["xy"]
        pad = 220
        win_a, win_b = max(0, f0 - 45), min(len(ref.frame_paths) - 1, f1 + 45)
        near_tids = set(ref.online51[
            ref.online51.frame.between(f0 - 10, f1 + 10)
            & (ref.online51.x - cx).abs().le(pad)
            & (ref.online51.y - cy).abs().le(pad)
        ].track_id.unique())
        sub_on = ref.online51[ref.online51.track_id.isin(near_tids) & ref.online51.frame.between(win_a, win_b)].copy()
        sub_on["online_track_id"] = sub_on["track_id"]
        gcfg: GhostConfig = spec.get("ghost_cfg", GhostConfig())
        contacts = ContactEvidence(ref.os51[ref.os51.frame.between(win_a, win_b)]) if gcfg.var_contact_guard else None

        from functools import lru_cache

        @lru_cache(maxsize=128)
        def _cc_frame(fi: int):
            e_ = cv2.multiply(cv2.imread(str(ref.frame_paths[fi]), cv2.IMREAD_GRAYSCALE), 2.0)
            _, l_, s_, _ = cv2.connectedComponentsWithStats((e_ >= det.candidate_intensity).astype(np.uint8), connectivity=8)
            return l_, s_

        def _raw_fn(fi, x, y):
            l_, s_ = _cc_frame(int(fi))
            H_, W_ = l_.shape
            xi, yi = int(round(x)), int(round(y))
            win = l_[max(0, yi - 3):min(H_, yi + 4), max(0, xi - 3):min(W_, xi + 4)]
            if not (0 <= xi < W_ and 0 <= yi < H_) or not win.any():
                return 0.0
            c = l_[yi, xi]
            if c == 0:
                ys_, xs_ = np.nonzero(win)
                j_ = int(np.argmin((ys_ + max(0, yi - 3) - yi) ** 2 + (xs_ + max(0, xi - 3) - xi) ** 2))
                c = win[ys_[j_], xs_[j_]]
            return float(s_[c, cv2.CC_STAT_AREA])

        raw_img_fn = ref.read_raw if getattr(gcfg, "var_raw_spot_guard", False) else None
        kwargs = dict(raw_fn=_raw_fn, contacts=contacts)
        if raw_img_fn is not None:
            kwargs["raw_img_fn"] = raw_img_fn
        trimmed, g_log = trim_ghosts(sub_on, gcfg, **kwargs)
        real_out = trimmed[(trimmed.point_type == "local_detection") & trimmed.frame.between(f0 - 4, f1 + tail)].copy()
        focus = set(event.get("focus_ids", []))
        g_hit = g_log[g_log.track_id.isin(focus)] if not g_log.empty and focus else g_log
        note = "; ".join(f"剪tid={int(r.track_id)}[{r.rule}]#{int(r.trim_start)}-{int(r.ghost_end)}({int(r.removed_points)}点)"
                         for r in g_hit.itertuples()) if not g_hit.empty else "目标轨未触发幽灵剪"
        return real_out, note, time.time() - t0

    elif mode == "offline_ride":
        cx, cy = event["xy"]
        pad = 250
        win_a, win_b = max(0, f0 - 40), min(len(ref.frame_paths) - 1, f1 + 40)
        near_tids = set(ref.pts54[
            ref.pts54.frame.between(f0 - 5, f1 + 5)
            & (ref.pts54.x - cx).abs().le(pad)
            & (ref.pts54.y - cy).abs().le(pad)
        ].track_id.unique())
        sub_pts = ref.pts54[ref.pts54.track_id.isin(near_tids) & ref.pts54.frame.between(win_a, win_b)].copy()
        if spec.get("duplicate_ride"):
            cfg = spec["cfg"]
            sub_os = ref.os51[ref.os51.frame.between(win_a, win_b)]
            out_pts, rlog = trim_duplicate_rides(
                sub_pts, sub_os, ref.read_raw, cfg.contrast_factor, det.candidate_intensity,
                cfg.search_base_radius, cfg.max_missed_frames
            )
            note = "; ".join(
                f"online#{int(r.kept_online)}/#{int(r.removed_online)} #{int(r.start_frame)}-{int(r.end_frame)}(剪{int(r.points_removed)}点)"
                + (f"[{getattr(r, 'reason', '')}]" if hasattr(r, "reason") else "")
                for r in rlog.itertuples()
            ) or "无连续>8帧假共骑剪除"
        else:
            out_pts = sub_pts
            note = "duplicate_ride=关(保留原样)"
        return out_pts[out_pts.frame.between(f0 - 4, f1 + tail)].copy(), note, time.time() - t0

    raise ValueError(f"Unknown quiz mode: {mode}")


def render_event_media(video_path: Path, event: dict, ref: ReferenceData, panels: list[tuple[str, pd.DataFrame]]):
    size = int(event.get("size", 180))
    x0, y0 = int(event["xy"][0] - size / 2), int(event["xy"][1] - size / 2)
    w = h = 440
    scale = w / size
    tail = int(event.get("tail", 8))
    f_start, f_end = max(0, event["frames"][0] - 4), min(len(ref.frame_paths) - 1, event["frames"][1] + tail)
    window_dim = event.get("contrast_mode") == "window_dim"
    focus_ids = set(event.get("focus_ids", []))
    colors = [{}, {}]

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 7.5, (w * 3, h + 58))
    stills = []
    try:
        for f in range(f_start, f_end + 1):
            img = ref.read_raw(f)
            ys, xs = max(0, y0), max(0, x0)
            crop = np.zeros((size, size), np.float32)
            part = img[ys:min(img.shape[0], y0 + size), xs:min(img.shape[1], x0 + size)]
            crop[ys - y0:ys - y0 + part.shape[0], xs - x0:xs - x0 + part.shape[1]] = part
            if window_dim:
                bg = float(np.median(crop))
                hi = max(bg + 14.0, float(np.percentile(crop, 99.2)))
                vis_u8 = np.clip((crop - (bg - 1.0)) / (hi - (bg - 1.0)) * 255.0, 0, 255).astype(np.uint8)
                gain_lbl = f"原图窗宽[{bg:.0f},{hi:.0f}]"
            else:
                vis_u8 = np.clip(crop * 9.0, 0, 255).astype(np.uint8)
                gain_lbl = "原图×9"
            gray = Image.fromarray(cv2.resize(vis_u8, (w, h), interpolation=cv2.INTER_NEAREST)).convert("RGB")
            canvas = Image.new("RGB", (w * 3, h + 58), (16, 16, 16))
            draw = ImageDraw.Draw(canvas)
            inside = event["frames"][0] <= f <= event["frames"][1]
            for k, (caption, data) in enumerate([("clean up前原图", None)] + panels):
                base = k * w
                canvas.paste(gray, (base, 58))
                draw.text((base + 6, 4), caption, font=FONT, fill="white")
                draw.text((base + 6, 29), f"#{f}  {gain_lbl}  0.5x" + ("" if inside else " (前后延伸)"),
                          font=FONT_SM, fill="#a8c3d2" if inside else "#777777")
                if data is None or data.empty:
                    continue
                rows = data[(data.frame == f) & data.x.between(x0, x0 + size - 1) & data.y.between(y0, y0 + size - 1)]
                for r in rows.itertuples():
                    tid = int(r.track_id)
                    if tid in focus_ids:
                        idx_c = sorted(focus_ids).index(tid) % len(PALETTE)
                        color = colors[k - 1].setdefault(tid, PALETTE[idx_c])
                    else:
                        color = colors[k - 1].setdefault(tid, PALETTE[(len(colors[k - 1]) + 3) % len(PALETTE)])
                    xx, yy = round((r.x - x0) * scale), round((r.y - y0) * scale) + 58
                    rad = 9 if tid in focus_ids else 7
                    draw.ellipse((base + xx - rad, yy - rad, base + xx + rad, yy + rad), outline=color, width=2)
                    draw.text((base + min(w - 48, xx + 10), max(60, yy - 20)), str(tid), font=FONT_SM,
                              fill=color, stroke_width=1, stroke_fill="black")
            bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
            stills.append((f, bgr))
    finally:
        writer.release()

    inside_stills = [s for s in stills if event["frames"][0] <= s[0] <= event["frames"][1]] or stills
    picks = [inside_stills[i] for i in np.linspace(0, len(inside_stills) - 1, min(6, len(inside_stills))).round().astype(int)]
    ok, buf = cv2.imencode(".png", np.vstack([p[1] for p in picks]))
    buf.tofile(str(video_path.with_suffix(".png")))


def box_stats(df: pd.DataFrame, event: dict) -> str:
    f0, f1 = event["frames"]
    size = int(event.get("size", 180))
    x0, y0 = event["xy"][0] - size / 2, event["xy"][1] - size / 2
    sub = df[df.frame.between(f0, f1) & df.x.between(x0, x0 + size) & df.y.between(y0, y0 + size)]
    if sub.empty:
        return "框内0点"
    cnts = sub.groupby("track_id").frame.agg(["count", "min", "max"]).sort_values("count", ascending=False)
    parts = [f"#{int(tid)}({int(r['count'])}点:{int(r['min'])}-{int(r['max'])})" for tid, r in cnts.head(5).iterrows()]
    return ", ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--variants", nargs=2, default=["rs54_confirmed", "rs68_cand"])
    ap.add_argument("--events", type=Path, default=Path(__file__).resolve().parent / "quiz_events.json")
    args = ap.parse_args()

    variants_dict, det, roi, wall, frame_paths = load_variants_dict()
    for v in args.variants:
        if v not in variants_dict:
            raise SystemExit(f"未知变体: {v}")

    events = json.loads(args.events.read_text(encoding="utf-8"))
    if args.ids:
        events = [e for e in events if e["id"] in args.ids]

    ref = ReferenceData(frame_paths)
    home = ROOT / "quiz_runs" / "_vs_".join(args.variants)
    home.mkdir(parents=True, exist_ok=True)

    rows = []
    for e in events:
        t_ev = time.time()
        panels = []
        notes = []
        stats_str = []
        for label, vname in zip(("对照", "候选"), args.variants):
            pts, note, sec = run_event_variant(e, vname, variants_dict[vname], det, roi, wall, ref)
            panels.append((f"{label}: {vname} ({e['mode']})", pts))
            notes.append(f"[{sec:.1f}s] {note}")
            stats_str.append(box_stats(pts, e))
        mp4 = home / f"{e['id']}.mp4"
        render_event_media(mp4, e, ref, panels)
        print(f"[完成 {time.time()-t_ev:.1f}s] {e['id']} | 对照轨={stats_str[0]} | 候选轨={stats_str[1]}", flush=True)
        rows.append({
            "事件": e["id"],
            "模式": e["mode"],
            "帧": f"#{e['frames'][0]}–{e['frames'][1]}",
            "对照框内轨迹": stats_str[0],
            "候选框内轨迹": stats_str[1],
            "对照动作": notes[0],
            "候选动作": notes[1],
            "验收问题": e["question"],
            "视频": mp4.name,
        })

    out_csv = home / "quiz结果汇总.csv"
    new_df = pd.DataFrame(rows)
    if out_csv.exists() and args.ids:
        old_df = pd.read_csv(out_csv, dtype=str).fillna("")
        new_df = pd.concat([old_df[~old_df["事件"].isin(new_df["事件"])], new_df], ignore_index=True)
    new_df.to_csv(out_csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
