import math
import sys
import time

sys.path.insert(0, "scripts")

import cv2
import numpy as np

import render_lib as R
import overview_draw as D

NAME = "problem_reveal"
W, H = 1100, 600
ROI_X, ROI_Y = 4, 1588
RAW_W, RAW_H = 6048, 4032
WIN = (480, 200, 820, 447)
F0 = 464
N_HOLD, N_ZOOM, N_PAUSE, N_FADE, N_PLAY = 10, 28, 4, 12, 40
CHIP_A = "full frame 6048 × 4032 · as stored"
CHIP_B = "channel crop · contrast-enhanced"


def verify_offset(frames=(0, 600, 1500)):
    for f in frames:
        raw = R.load_raw(f)
        c = R.load_chunk(f)
        sub = raw[ROI_Y:ROI_Y + R.CHUNK_H, ROI_X:ROI_X + R.CHUNK_W]
        res = cv2.matchTemplate(raw[1400:2450].astype(np.float32), c[200:500, 2000:3000], cv2.TM_CCORR_NORMED)
        _, _, _, ml = cv2.minMaxLoc(res)
        print(f"offset check f={f}: equal px {(sub == c).mean():.3f}, mean|diff| {np.abs(sub - c).mean():.3f}, "
              f"template x0={ml[0] - 2000} y0={ml[1] + 1400 - 200}")


def pyramid(img, levels=4):
    p = [img]
    for _ in range(levels - 1):
        a = p[-1]
        p.append(cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA))
    return p


def view(pyr, rect):
    vx, vy, vw, vh = rect
    k = W / vw
    j = 0
    while j + 1 < len(pyr) and 2 ** -(j + 1) >= k:
        j += 1
    m = np.float32([[k * 2 ** j, 0, -vx * k], [0, k * 2 ** j, -vy * k]])
    src = pyr[j]
    g = cv2.warpAffine(src, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.ones(src.shape[:2], np.float32)
    msk = cv2.warpAffine(ones, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    g = np.clip(g, 0, 255)
    bg = np.array(R.hex_rgb(R.C["bg"]), np.float32)
    out = msk[..., None] * np.dstack([g] * 3) + (1 - msk[..., None]) * bg
    return out.astype(np.uint8), k


def rect_at(u):
    s0 = H / RAW_H
    w0 = W / s0
    r0 = (RAW_W / 2 - w0 / 2, 0.0, w0, float(RAW_H))
    r1 = (WIN[0] + ROI_X, WIN[1] + ROI_Y, float(WIN[2]), WIN[2] * H / W)
    lw = math.exp(math.log(r0[2]) + (math.log(r1[2]) - math.log(r0[2])) * u)
    a = (r0[2] - lw) / (r0[2] - r1[2])
    cx = (r0[0] + r0[2] / 2) + ((r1[0] + r1[2] / 2) - (r0[0] + r0[2] / 2)) * a
    cy = (r0[1] + r0[3] / 2) + ((r1[1] + r1[3] / 2) - (r0[1] + r0[3] / 2)) * a
    lh = lw * H / W
    return (cx - lw / 2, cy - lh / 2, lw, lh)


def to_view(rect, x, y):
    vx, vy, vw, _ = rect
    k = W / vw
    return int(round((x - vx) * k)), int(round((y - vy) * k))


def frame_border(img, rect, alpha_roi):
    p0 = to_view(rect, 0, 0)
    p1 = to_view(rect, RAW_W, RAW_H)
    R.box_rect(img, p0, p1, R.C["line"], 1)
    if alpha_roi > 0:
        ov = img.copy()
        a = to_view(rect, ROI_X, ROI_Y)
        b = to_view(rect, ROI_X + R.CHUNK_W, ROI_Y + R.CHUNK_H)
        R.dashed(ov, a, (b[0], a[1]), R.C["amber"], 2, 12)
        R.dashed(ov, (a[0], b[1]), b, R.C["amber"], 2, 12)
        R.dashed(ov, a, (a[0], b[1]), R.C["amber"], 2, 12)
        R.dashed(ov, (b[0], a[1]), b, R.C["amber"], 2, 12)
        img[:] = R.blend(img, ov, alpha_roi)
    return img


def chip_a(img):
    return R.chip(img, (20, 20), CHIP_A, R.C["ice"], size=19)


def chip_b(img):
    return R.chip(img, (20, 20), CHIP_B, R.C["amber"], size=19)


def render():
    t0 = time.time()
    verify_offset()
    pyr = pyramid(R.load_raw(F0))
    frames = []
    for i in range(N_HOLD):
        rect = rect_at(0.0)
        img, _ = view(pyr, rect)
        frame_border(img, rect, D.ease(i / (N_HOLD - 1)))
        frames.append(chip_a(img))
    for i in range(N_ZOOM):
        u = D.ease((i + 1) / N_ZOOM)
        rect = rect_at(u)
        img, _ = view(pyr, rect)
        frame_border(img, rect, max(0.0, 1 - 2.2 * u))
        frames.append(chip_a(img))
    rect = rect_at(1.0)
    raw_end, _ = view(pyr, rect)
    for _ in range(N_PAUSE):
        frames.append(chip_a(raw_end.copy()))
    enh, _ = R.frame_view(F0, WIN, W)
    enh = enh[:H]
    for i in range(N_FADE):
        a = D.ease((i + 1) / N_FADE)
        img = R.blend(raw_end, enh, a)
        frames.append(chip_a(img) if a < 0.5 else chip_b(img))
    for k in range(N_PLAY):
        f = F0 + k
        img, _ = R.frame_view(f, WIN, W)
        img = np.ascontiguousarray(img[:H])
        chip_b(img)
        R.hud_time(img, f, size=18)
        frames.append(img)
    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}.gif", fps=12, hold_last=800)
    R.write_mp4(frames + [frames[-1]] * 10, R.VIDEO_DIR / f"{NAME}.mp4", fps=12)
    mid = W // 2
    poster = np.ascontiguousarray(np.concatenate([raw_end[:, :mid], enh[:, mid:]], axis=1))
    R.line(poster, (mid, 0), (mid, H), R.C["ice"], 2)
    R.chip(poster, (20, 20), "as stored", R.C["ice"], size=19)
    R.chip(poster, (mid + 20, 20), "contrast-enhanced", R.C["amber"], size=19)
    R.write_png(poster, R.STILL_DIR / f"{NAME}.png")
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}_sheet.png", n=8)
    R.write_png(frames[N_HOLD - 1], R.QA_DIR / f"{NAME}_full_frame.png")
    chk = np.dstack([np.clip(raw_end[..., 0].astype(np.float32) * 6, 0, 255)] * 3).astype(np.uint8)
    R.write_png(R.side_by_side(chk, enh, gap=8), R.QA_DIR / f"{NAME}_align_pair.png")
    rep = R.gif_report(gif)
    rep["seconds"] = round(time.time() - t0, 1)
    print(rep)


if __name__ == "__main__":
    render()
