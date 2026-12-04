from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import render_lib as R


def _rgb(hexc: str) -> np.ndarray:
    return np.array(R.hex_rgb(hexc), np.float32)


def track_layer(shape, T: R.Tracks, f: int, box, s: float, trail_len: int = 16, ring_r: int = 10,
                thick: int = 2, ring_thick: int = 2, margin: int = 20, color_fn=None):
    layer = np.zeros(shape, np.uint8)
    M = R.Mapper(box, s)
    heads = []
    cur = R.in_box(T.at(f), box, margin=margin)
    for row in cur.itertuples():
        tid = row.track_id
        hexc = color_fn(row) if color_fn else R.track_color(tid)
        col = _rgb(hexc)
        h = T.history(tid, f, trail_len)
        if h is not None and len(h) > 1:
            pts = [M(x, y) for x, y in zip(h.x.values, h.y.values)]
            n = len(pts)
            for i in range(1, n):
                a = i / (n - 1)
                c = col * (0.12 + 0.88 * a)
                cv2.line(layer, pts[i - 1], pts[i], tuple(int(v) for v in c), thick, lineType=cv2.LINE_AA)
        p = M(row.x, row.y)
        cv2.circle(layer, p, int(ring_r), tuple(int(v) for v in col), ring_thick, lineType=cv2.LINE_AA)
        heads.append((p, tid, hexc))
    return layer, heads


def composite(img: np.ndarray, layer: np.ndarray, glow: float = 0.0, sigma: float = 3.0) -> np.ndarray:
    out = img.astype(np.float32)
    if glow > 0:
        out += glow * cv2.GaussianBlur(layer.astype(np.float32), (0, 0), sigma)
    out = np.maximum(out, layer.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_ids(img: np.ndarray, heads, size: int = 14, dx: int = 9, dy: int = -9, offset=(0, 0)):
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    fnt = R.font(size, "bold")
    stroke = R.hex_rgb(R.C["bg"])
    for (x, y), tid, hexc in heads:
        d.text((x + dx + offset[0], y + dy + offset[1]), str(tid), font=fnt, fill=R.hex_rgb(hexc), anchor="ls",
               stroke_width=2, stroke_fill=stroke)
    img[:] = np.asarray(pil)
    return img


class Mp4Stream:
    def __init__(self, path, size, fps: float, crf: int = 20, preset: str = "slow"):
        import imageio_ffmpeg
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = size
        self.wr = imageio_ffmpeg.write_frames(str(self.path), (self.w, self.h), fps=fps, codec="libx264",
                                              pix_fmt_out="yuv420p", macro_block_size=1,
                                              output_params=["-crf", str(crf), "-preset", preset,
                                                             "-movflags", "+faststart"])
        self.wr.send(None)
        self.n = 0

    def send(self, frame: np.ndarray):
        assert frame.shape[:2] == (self.h, self.w), frame.shape
        self.wr.send(np.ascontiguousarray(frame))
        self.n += 1

    def close(self):
        self.wr.close()
        return self.path


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)
