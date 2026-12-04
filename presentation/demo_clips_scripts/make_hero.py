import sys
import time

import cv2
import numpy as np

sys.path.insert(0, "scripts")

import render_lib as R
import overview_draw as D

NAME = "hero"
BOX = (420, 27, 1600, 620)
OUT_W = 1600
F0, N = 1640, 72
TRAIL = 18
ENH = dict(span=11.0, gamma=0.55, blur=1.0)
BLEED_W, BLEED_H, BLEED_TOP = 1920, 1080, 300


def bleed(frame):
    h = int(round(frame.shape[0] * BLEED_W / frame.shape[1]))
    big = cv2.resize(frame, (BLEED_W, h), interpolation=cv2.INTER_CUBIC)
    canvas = np.empty((BLEED_H, BLEED_W, 3), np.uint8)
    canvas[:] = R.hex_rgb(R.C["bg"])
    canvas[BLEED_TOP:BLEED_TOP + h] = big[: BLEED_H - BLEED_TOP]
    return canvas


SUFFIX = {"t4": "", "v7": "_v7"}


def render(run: str = "t4", still: int | None = None):
    t0 = time.time()
    suf = SUFFIX.get(run, f"_{run}")
    T = R.Tracks(R.load_points(run))
    frames = []
    for f in range(F0, F0 + N):
        img, s = R.frame_view(f, BOX, OUT_W, **ENH)
        layer, _ = D.track_layer(img.shape, T, f, BOX, s, trail_len=TRAIL, ring_r=11, thick=2, ring_thick=2)
        frames.append(D.composite(img, layer, glow=0.9, sigma=3.5))
    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}{suf}.gif", fps=12, hold_last=800)
    k = (still - F0) if still is not None else -1
    R.write_png(frames[k], R.STILL_DIR / f"{NAME}{suf}.png")
    full = [bleed(fr) for fr in frames]
    R.write_mp4(full, R.VIDEO_DIR / f"{NAME}_bleed{suf}.mp4", fps=12)
    R.write_png(full[k], R.STILL_DIR / f"{NAME}_bleed{suf}.png")
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}{suf}_sheet.png", n=6)
    rep = R.gif_report(gif)
    rep["seconds"] = round(time.time() - t0, 1)
    print(rep)


if __name__ == "__main__":
    render(sys.argv[1] if len(sys.argv) > 1 else "t4", int(sys.argv[2]) if len(sys.argv) > 2 else None)
