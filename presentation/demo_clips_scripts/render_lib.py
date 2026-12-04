from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

DEMO = Path(__file__).resolve().parents[1]
FP = DEMO.parent
HO = FP / "ParameciumTracking_Handoff_20261127"
CHUNK_DIR = HO / "data" / "frames" / "chunk_only"
RAW_DIR = HO / "data" / "raw_frames" / "160_degrees_WithSC"
GIF_DIR = DEMO / "assets" / "gifs"
STILL_DIR = DEMO / "assets" / "stills"
VIDEO_DIR = DEMO / "assets" / "video"
QA_DIR = DEMO / "qa"

N_FRAMES = 2067
FPS_VIDEO = 15
CHUNK_W, CHUNK_H = 5845, 647

RUNS = {
    "t4": HO / "design/local_runs/round4/t4_reversal/all_track_points.csv.gz",
    "t2": HO / "design/local_runs/round3/t2_final_record/all_track_points.csv.gz",
    "t2_prestitch": HO / "design/local_runs/round3/t2_final_record/prestitch_points.csv.gz",
    "online_v2": HO / "design/local_runs/round3/online_base_v2/online_points.csv.gz",
    "rs69": HO / "baseline/rs69_fix_stitch/all_track_points.csv",
    "dt1": HO / "design/local_runs/ml/dt1_reference/all_track_points.csv.gz",
    "yolo_bt": HO / "design/local_runs/ml/armD_T2/all_track_points.csv.gz",
    "trackastra": HO / "design/local_runs/ml/armL_C1/all_track_points.csv.gz",
    "v7": FP / "草履虫追踪_最终主线交付包_20261202/草履虫追踪_最终主线交付包_20261202/03_核心数据结果/strong_25ge90_final.csv.gz",
    "v7_strict": FP / "草履虫追踪_最终主线交付包_20261202/草履虫追踪_最终主线交付包_20261202/03_核心数据结果/strict_21ge90_final.csv.gz",
}
V7_BRIDGES = FP / "草履虫追踪_最终主线交付包_20261202/草履虫追踪_最终主线交付包_20261202/03_核心数据结果/strong_25ge90_bridges.csv"


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


C = {
    "bg": "#0B1016",
    "panel": "#131A23",
    "line": "#273241",
    "text": "#E8EDF3",
    "muted": "#93A1B2",
    "ice": "#DCE6F2",
    "amber": "#F5A623",
    "blue": "#5AA9E6",
    "coral": "#FF6B5E",
    "pink": "#FF7AB6",
    "cyan": "#3FD0E0",
    "violet": "#B39DFF",
    "green": "#7BD389",
    "gray": "#6B7787",
}

TRACK_COLORS = ["#F5A623", "#5AA9E6", "#7BD389", "#FF7AB6", "#B39DFF", "#3FD0E0",
                "#FFD166", "#FF8C61", "#9AD0FF", "#C3E88D", "#F78FB3", "#70E1C8"]

STAGE_GROUP = {
    "mutual_match": "detect",
    "new_free_seed": "detect",
    "dim_seed": "detect",
    "dynamic_continuation": "local",
    "rsplit_dim_continuation": "local",
    "pos_split": "split",
    "coast_reacquire": "rescue",
    "fast_reacquire": "rescue",
    "dipole_continuation": "rescue",
    "backtrack_free": "rescue",
    "reverse_track": "reverse",
}
GROUP_COLOR = {
    "detect": C["ice"],
    "local": C["amber"],
    "split": C["pink"],
    "rescue": C["cyan"],
    "reverse": C["green"],
}
GROUP_LABEL = {
    "detect": "full-frame detection + mutual match",
    "local": "history-guided local re-detection",
    "split": "split of touching cells",
    "rescue": "rescue (coast / dipole / event recovery)",
    "reverse": "reverse tracking",
}

_FONT_FILES = {
    "regular": [Path("C:/Windows/Fonts/bahnschrift.ttf"), Path("C:/Windows/Fonts/arial.ttf")],
    "bold": [Path("C:/Windows/Fonts/arialbd.ttf"), Path("C:/Windows/Fonts/bahnschrift.ttf")],
}


@lru_cache(maxsize=None)
def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    for p in _FONT_FILES[weight]:
        if p.exists():
            f = ImageFont.truetype(str(p), size)
            if p.name == "bahnschrift.ttf":
                try:
                    f.set_variation_by_name("SemiBold" if weight == "bold" else "Regular")
                except Exception:
                    pass
            return f
    return ImageFont.load_default()


def track_color(tid) -> str:
    k = int(hashlib.md5(str(tid).encode()).hexdigest(), 16)
    return TRACK_COLORS[k % len(TRACK_COLORS)]


@lru_cache(maxsize=64)
def load_chunk(f: int) -> np.ndarray:
    p = CHUNK_DIR / f"160_degrees_WithSC{int(f)}.jpg"
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(p)
    return im.astype(np.float32)


def load_raw(f: int) -> np.ndarray:
    p = RAW_DIR / f"160_degrees_WithSC{int(f)}.jpg"
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(p)
    return im.astype(np.float32)


def _lut(lo: str, hi: str) -> np.ndarray:
    a = np.array(hex_rgb(lo), np.float32)
    b = np.array(hex_rgb(hi), np.float32)
    t = np.linspace(0, 1, 256, dtype=np.float32)[:, None]
    return np.clip(a + (b - a) * t, 0, 255).astype(np.uint8)


LUT = _lut(C["bg"], "#F2F7FF")


def enhance(img: np.ndarray, floor: float = 1.5, span: float = 16.0, gamma: float = 0.62,
            blur: float = 0.7) -> np.ndarray:
    x = cv2.GaussianBlur(img, (0, 0), blur) if blur > 0 else img
    v = np.clip((x - floor) / span, 0, 1) ** gamma
    g = (v * 255).astype(np.uint8)
    return LUT[g]


def crop_scaled(rgb: np.ndarray, box: tuple[int, int, int, int], out_w: int,
                out_h: int | None = None) -> tuple[np.ndarray, float]:
    x0, y0, w, h = box
    H, W = rgb.shape[:2]
    pad = np.zeros((h, w, 3), np.uint8)
    pad[:] = hex_rgb(C["bg"])
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + w, W), min(y0 + h, H)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    s = out_w / w
    oh = out_h if out_h else int(round(h * s))
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(pad, (out_w, oh), interpolation=interp), s


def frame_view(f: int, box: tuple[int, int, int, int], out_w: int, **enh) -> tuple[np.ndarray, float]:
    return crop_scaled(enhance(load_chunk(f), **enh), box, out_w)


class Mapper:
    def __init__(self, box, s):
        self.x0, self.y0 = box[0], box[1]
        self.s = s

    def __call__(self, x, y):
        return (int(round((x - self.x0) * self.s)), int(round((y - self.y0) * self.s)))


def _bgr(hexc: str) -> tuple[int, int, int]:
    r, g, b = hex_rgb(hexc)
    return (r, g, b)


def ring(img: np.ndarray, p, r: int, color: str, thick: int = 2):
    cv2.circle(img, p, int(r), _bgr(color), thick, lineType=cv2.LINE_AA)


def dot(img: np.ndarray, p, r: int, color: str):
    cv2.circle(img, p, int(r), _bgr(color), -1, lineType=cv2.LINE_AA)


def line(img: np.ndarray, p, q, color: str, thick: int = 2):
    cv2.line(img, p, q, _bgr(color), thick, lineType=cv2.LINE_AA)


def dashed(img: np.ndarray, p, q, color: str, thick: int = 2, dash: int = 10):
    p = np.array(p, float)
    q = np.array(q, float)
    L = np.linalg.norm(q - p)
    if L < 1:
        return
    n = int(L // dash)
    for i in range(0, n, 2):
        a = p + (q - p) * (i / n)
        b = p + (q - p) * (min(i + 1, n) / n)
        line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, thick)


def box_rect(img: np.ndarray, p0, p1, color: str, thick: int = 2):
    cv2.rectangle(img, p0, p1, _bgr(color), thick, lineType=cv2.LINE_AA)


def blend(img: np.ndarray, overlay: np.ndarray, alpha: float) -> np.ndarray:
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def trail(img: np.ndarray, pts: list, color: str, thick: int = 2, fade: bool = True):
    n = len(pts)
    if n < 2:
        return
    col = np.array(hex_rgb(color), np.float32)
    bg = np.array(hex_rgb(C["bg"]), np.float32)
    for i in range(1, n):
        a = (i / (n - 1)) if fade else 1.0
        c = bg + (col - bg) * (0.25 + 0.75 * a)
        cv2.line(img, pts[i - 1], pts[i], tuple(int(v) for v in c), thick, lineType=cv2.LINE_AA)


def text(img: np.ndarray, xy, s: str, color: str = C["text"], size: int = 22, weight: str = "regular",
         anchor: str = "la", bg: str | None = None, pad: int = 6) -> np.ndarray:
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    fnt = font(size, weight)
    if bg is not None:
        l, t, r, b = d.textbbox(xy, s, font=fnt, anchor=anchor)
        d.rounded_rectangle((l - pad, t - pad, r + pad, b + pad), radius=pad, fill=hex_rgb(bg))
    d.text(xy, s, font=fnt, fill=hex_rgb(color), anchor=anchor)
    img[:] = np.asarray(pil)
    return img


def chip(img: np.ndarray, xy, s: str, color: str, size: int = 22) -> np.ndarray:
    return text(img, xy, s, color=C["bg"], size=size, weight="bold", bg=color, pad=7)


def hud_time(img: np.ndarray, f: int, size: int = 20):
    h, w = img.shape[:2]
    text(img, (w - 14, h - 12), f"frame {f}  ·  {f / FPS_VIDEO:5.1f} s", color=C["muted"], size=size, anchor="rd")


def side_by_side(a: np.ndarray, b: np.ndarray, gap: int = 10) -> np.ndarray:
    h = max(a.shape[0], b.shape[0])
    out = np.zeros((h, a.shape[1] + gap + b.shape[1], 3), np.uint8)
    out[:] = hex_rgb(C["panel"])
    out[:a.shape[0], :a.shape[1]] = a
    out[:b.shape[0], a.shape[1] + gap:] = b
    return out


def stack(a: np.ndarray, b: np.ndarray, gap: int = 10) -> np.ndarray:
    w = max(a.shape[1], b.shape[1])
    out = np.zeros((a.shape[0] + gap + b.shape[0], w, 3), np.uint8)
    out[:] = hex_rgb(C["panel"])
    out[:a.shape[0], :a.shape[1]] = a
    out[a.shape[0] + gap:, :b.shape[1]] = b
    return out


def even(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return img[: h - (h % 2), : w - (w % 2)]


_POINT_COLS = ["frame", "track_id", "x", "y", "match_stage", "original_track_id", "online_track_id",
               "local_detection_area", "local_detection_median_intensity", "point_type"]


@lru_cache(maxsize=None)
def load_points(run: str) -> pd.DataFrame:
    p = RUNS.get(run, run)
    head = pd.read_csv(p, nrows=0).columns
    cols = [c for c in _POINT_COLS if c in head]
    d = pd.read_csv(p, usecols=cols)
    return d.sort_values(["track_id", "frame"]).reset_index(drop=True)


class Tracks:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.by_frame = {f: g for f, g in df.groupby("frame")}
        self.by_track = {t: g.set_index("frame") for t, g in df.groupby("track_id")}

    def at(self, f: int) -> pd.DataFrame:
        return self.by_frame.get(f, self.df.iloc[0:0])

    def history(self, tid, f: int, n: int) -> pd.DataFrame:
        g = self.by_track.get(tid)
        if g is None:
            return g
        return g.loc[(g.index > f - n) & (g.index <= f)]


def in_box(df: pd.DataFrame, box, margin: int = 0) -> pd.DataFrame:
    x0, y0, w, h = box
    m = (df.x >= x0 - margin) & (df.x < x0 + w + margin) & (df.y >= y0 - margin) & (df.y < y0 + h + margin)
    return df[m]


def draw_tracks(img: np.ndarray, T: Tracks, f: int, box, s: float, trail_len: int = 20,
                color_fn=None, ring_r: int | None = None, ids: bool = True, focus=None,
                dim_color: str = C["gray"], id_size: int = 18, thick: int = 2):
    M = Mapper(box, s)
    r = ring_r if ring_r else max(8, int(round(7 * s)))
    cur = in_box(T.at(f), box, margin=20)
    for row in cur.itertuples():
        tid = row.track_id
        foc = focus is None or tid in focus
        col = (color_fn(row) if color_fn else track_color(tid)) if foc else dim_color
        h = T.history(tid, f, trail_len)
        if h is not None and len(h) > 1 and foc:
            trail(img, [M(x, y) for x, y in zip(h.x.values, h.y.values)], col, thick)
        ring(img, M(row.x, row.y), r, col, thick)
        if ids and foc:
            text(img, (M(row.x, row.y)[0] + r + 3, M(row.x, row.y)[1] - r - 2), str(tid), color=col,
                 size=id_size, weight="bold", anchor="ls")
    return img


def build_palette(frames: list[np.ndarray], colors: int = 192) -> Image.Image:
    idx = np.linspace(0, len(frames) - 1, min(8, len(frames))).astype(int)
    tiles = [Image.fromarray(frames[i]).resize((frames[i].shape[1] // 2, frames[i].shape[0] // 2)) for i in idx]
    w = max(t.width for t in tiles)
    m = Image.new("RGB", (w, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        m.paste(t, (0, y))
        y += t.height
    extra = Image.new("RGB", (len(TRACK_COLORS) + len(C), 1))
    for i, hc in enumerate(TRACK_COLORS + list(C.values())):
        extra.putpixel((i, 0), hex_rgb(hc))
    big = Image.new("RGB", (max(m.width, extra.width), m.height + 1))
    big.paste(m, (0, 0))
    big.paste(extra, (0, m.height))
    return big.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)


def write_gif(frames: list[np.ndarray], path, fps: float = 12, colors: int = 192,
              hold_last: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = build_palette(frames, colors)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    dur = [int(round(1000 / fps))] * len(q)
    if hold_last and q:
        dur[-1] += hold_last
    q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=False, disposal=1)
    return path


def write_mp4(frames: list[np.ndarray], path, fps: float = 15, crf: int = 20) -> Path:
    import imageio_ffmpeg
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fr = [even(f) for f in frames]
    h, w = fr[0].shape[:2]
    wr = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                     macro_block_size=1, output_params=["-crf", str(crf), "-preset", "slow",
                                                                        "-movflags", "+faststart"])
    wr.send(None)
    for f in fr:
        wr.send(np.ascontiguousarray(f))
    wr.close()
    return path


def write_png(img: np.ndarray, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, optimize=True)
    return path


def contact_sheet(frames: list[np.ndarray], path, n: int = 6, width: int = 1600) -> Path:
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    tiles = []
    for i in idx:
        f = frames[i]
        s = (width / 2) / f.shape[1]
        tiles.append(cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA))
    rows = []
    for k in range(0, len(tiles), 2):
        pair = tiles[k:k + 2]
        if len(pair) == 1:
            pair.append(np.zeros_like(pair[0]))
        rows.append(side_by_side(pair[0], pair[1], gap=6))
    sheet = rows[0]
    for r in rows[1:]:
        sheet = stack(sheet, r, gap=6)
    return write_png(sheet, path)


def gif_report(path) -> dict:
    path = Path(path)
    im = Image.open(path)
    n = getattr(im, "n_frames", 1)
    return {"path": str(path), "bytes": path.stat().st_size, "frames": n, "size": im.size}
