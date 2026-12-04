import sys
import time
from multiprocessing import Pool

sys.path.insert(0, "scripts")

import cv2
import numpy as np
from PIL import Image, ImageDraw

import render_lib as R
import overview_draw as D

W, H = 1920, 1080
HALF = 2923
BOXES = [(0, 0, HALF, R.CHUNK_H), (R.CHUNK_W - HALF, 0, HALF, R.CHUNK_H)]
S = W / HALF
STRIP_H = int(round(R.CHUNK_H * S))
BAND_H = 64
LABEL_H = 34
Y_STRIPS = [BAND_H + 14 + LABEL_H, BAND_H + 14 + LABEL_H + STRIP_H + 14 + LABEL_H]
Y_BAR = Y_STRIPS[1] + STRIP_H + 26
TRAIL = 15
RING_R = 8
ID_SIZE = 18
OUT_FPS = 30
LOOP = (1527, 2066)
ENH = dict(span=12.0, gamma=0.58, blur=0.9)

RUN_INFO = {"t4": ("V6", ""), "v7": ("V7", "_v7")}
DIM_STAGE = "offline_dim_bridge"
DIM_DASHES = 6
DIM_LEGEND = "dashed ring = dim-cell bridge"

_T = None
_TEMPLATE = None
_N_TRACKS = None
_DIM = False


def band_text(n_tracks: int, label: str = "V6") -> str:
    return f"{label} tracker output  ·  {R.N_FRAMES:,} frames  ·  {n_tracks:,} tracks"


def dashed_ring(img, p, r, col, thick, n=DIM_DASHES):
    step = 360.0 / n
    for k in range(n):
        a0 = k * step
        cv2.ellipse(img, p, (int(r), int(r)), 0, a0, a0 + 0.55 * step, col, thick, lineType=cv2.LINE_AA)


def track_layer_dim(shape, T, f, box, s, trail_len, ring_r, thick, ring_thick, margin):
    layer = np.zeros(shape, np.uint8)
    M = R.Mapper(box, s)
    heads = []
    for row in R.in_box(T.at(f), box, margin=margin).itertuples():
        tid = row.track_id
        hexc = R.track_color(tid)
        col = np.array(R.hex_rgb(hexc), np.float32)
        h = T.history(tid, f, trail_len)
        if h is not None and len(h) > 1:
            pts = [M(x, y) for x, y in zip(h.x.values, h.y.values)]
            n = len(pts)
            for i in range(1, n):
                c = col * (0.12 + 0.88 * i / (n - 1))
                cv2.line(layer, pts[i - 1], pts[i], tuple(int(v) for v in c), thick, lineType=cv2.LINE_AA)
        p = M(row.x, row.y)
        c = tuple(int(v) for v in col)
        if row.match_stage == DIM_STAGE:
            dashed_ring(layer, p, ring_r, c, ring_thick)
        else:
            cv2.circle(layer, p, int(ring_r), c, ring_thick, lineType=cv2.LINE_AA)
        heads.append((p, tid, hexc))
    return layer, heads


def template(n_tracks: int, label: str = "V6", dim: bool = False) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = R.hex_rgb(R.C["bg"])
    img[:BAND_H] = R.hex_rgb(R.C["panel"])
    img[BAND_H - 1:BAND_H] = R.hex_rgb(R.C["line"])
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    d.text((32, BAND_H // 2), band_text(n_tracks, label), font=R.font(26, "bold"), fill=R.hex_rgb(R.C["text"]),
           anchor="lm")
    d.text((W - 32, BAND_H // 2), "2× speed", font=R.font(22), fill=R.hex_rgb(R.C["muted"]), anchor="rm")
    if dim:
        xl = W - 32 - int(R.font(22).getlength("2× speed")) - 56
        d.text((xl, BAND_H // 2), DIM_LEGEND, font=R.font(22), fill=R.hex_rgb(R.C["muted"]), anchor="rm")
        xi = xl - int(R.font(22).getlength(DIM_LEGEND)) - 12 - RING_R
    for y, lab in zip(Y_STRIPS, ["left half  ·  x 0–2923 px", "right half  ·  x 2922–5845 px"]):
        d.text((32, y - 10), lab, font=R.font(18), fill=R.hex_rgb(R.C["muted"]), anchor="lb")
    img = np.asarray(pil).copy()
    if dim:
        dashed_ring(img, (xi, BAND_H // 2), RING_R, R.hex_rgb(R.C["ice"]), 2)
    x0, x1 = 32, W - 32
    img[Y_BAR:Y_BAR + 4, x0:x1] = R.hex_rgb(R.C["line"])
    return img


def init(ids: bool, run: str = "t4"):
    global _T, _TEMPLATE, _N_TRACKS, _IDS, _DIM
    df = R.load_points(run)
    _T = R.Tracks(df)
    _N_TRACKS = int(df.track_id.nunique())
    _DIM = bool((df.match_stage == DIM_STAGE).any())
    _TEMPLATE = template(_N_TRACKS, RUN_INFO[run][0], _DIM)
    _IDS = ids


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def place_labels(labels, fnt):
    rings = [(x - RING_R - 1, y - RING_R - 1, x + RING_R + 1, y + RING_R + 1) for (x, y), _, _ in labels]
    placed = []
    out = []
    g = 2
    for (x, y), tid, hexc in sorted(labels, key=lambda t: (t[0][0], t[0][1])):
        s = str(tid)
        l, t, r, b = fnt.getbbox(s, anchor="lt", stroke_width=2)
        w, h = r - l, b - t
        cands = [(x + RING_R + g, y - RING_R - h + 3), (x + RING_R + g, y + RING_R - 3),
                 (x - RING_R - g - w, y - RING_R - h + 3), (x - RING_R - g - w, y + RING_R - 3)]
        best = None
        for k, (cx, cy) in enumerate(cands):
            cx = min(max(cx, 2), W - w - 2)
            box = (cx, cy, cx + w, cy + h)
            cost = sum(_overlap(box, p) for p in placed) + 0.5 * sum(_overlap(box, q) for q in rings) + 0.01 * k
            if best is None or cost < best[0]:
                best = (cost, (cx, cy), box)
        placed.append(best[2])
        out.append((best[1], s, hexc))
    return out


def render_frame(f: int, ids: bool | None = None) -> np.ndarray:
    ids = _IDS if ids is None else ids
    img = _TEMPLATE.copy()
    enh = R.enhance(R.load_chunk(f), **ENH)
    labels = []
    for box, y0 in zip(BOXES, Y_STRIPS):
        strip, s = R.crop_scaled(enh, box, W)
        strip = strip[:STRIP_H]
        if _DIM:
            layer, heads = track_layer_dim(strip.shape, _T, f, box, s, TRAIL, RING_R, 2, 2, 0)
        else:
            layer, heads = D.track_layer(strip.shape, _T, f, box, s, trail_len=TRAIL, ring_r=RING_R, thick=2,
                                         ring_thick=2, margin=0)
        img[y0:y0 + STRIP_H] = D.composite(strip, layer, glow=0.6, sigma=2.5)
        labels += [((x, y + y0), t, c) for (x, y), t, c in heads]
    x0, x1 = 32, W - 32
    xp = x0 + int(round((x1 - x0) * f / (R.N_FRAMES - 1)))
    img[Y_BAR:Y_BAR + 4, x0:xp] = R.hex_rgb(R.C["amber"])
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    if ids:
        fnt = R.font(ID_SIZE, "bold")
        stroke = R.hex_rgb(R.C["bg"])
        for (tx, ty), s, hexc in place_labels(labels, fnt):
            d.text((tx, ty), s, font=fnt, fill=R.hex_rgb(hexc), anchor="lt", stroke_width=2, stroke_fill=stroke)
    n_act = len(_T.at(f))
    d.text((32, Y_BAR + 34), f"{n_act} active tracks", font=R.font(20), fill=R.hex_rgb(R.C["muted"]), anchor="lb")
    d.text((W - 32, Y_BAR + 34), f"frame {f:4d}  ·  {f / R.FPS_VIDEO:5.1f} s", font=R.font(20),
           fill=R.hex_rgb(R.C["muted"]), anchor="rb")
    return np.asarray(pil)


def stream(frames, path, crf, workers=10, batch=48, ids=True, run="t4"):
    t0 = time.time()
    out = D.Mp4Stream(path, (W, H), OUT_FPS, crf=crf)
    frames = list(frames)
    chunks = [frames[i:i + batch] for i in range(0, len(frames), batch)]
    with Pool(workers, initializer=init, initargs=(ids, run)) as pool:
        pending = pool.map_async(render_frame, chunks[0], chunksize=4)
        for k in range(len(chunks)):
            imgs = pending.get()
            if k + 1 < len(chunks):
                pending = pool.map_async(render_frame, chunks[k + 1], chunksize=4)
            for im in imgs:
                out.send(im)
    out.close()
    dt = time.time() - t0
    size = out.path.stat().st_size
    print({"path": str(out.path), "frames": out.n, "bytes": size, "MB": round(size / 1e6, 2),
           "seconds": round(dt, 1), "duration_s": round(out.n / OUT_FPS, 2)})
    return out.path


def stills(ids=True, run="t4", frames=(1681, 500)):
    suf = RUN_INFO[run][1]
    init(ids, run)
    for f in frames:
        im = render_frame(f, ids=True)
        R.write_png(im, R.QA_DIR / f"demo_frame_{f}{suf}_ids.png")
        R.write_png(im[Y_STRIPS[0]:Y_STRIPS[0] + STRIP_H, 0:960], R.QA_DIR / f"demo_frame_{f}{suf}_crop_ids.png")
        im2 = render_frame(f, ids=False)
        R.write_png(im2[Y_STRIPS[0]:Y_STRIPS[0] + STRIP_H, 0:960], R.QA_DIR / f"demo_frame_{f}{suf}_crop_noids.png")


def sheet(path, out, n=6):
    import imageio_ffmpeg
    rd = imageio_ffmpeg.read_frames(str(path))
    meta = rd.__next__()
    w, h = meta["size"]
    total = int(round(meta["duration"] * meta["fps"]))
    want = set(np.linspace(0, total - 1, n).astype(int).tolist())
    picked = []
    for i, buf in enumerate(rd):
        if i in want:
            picked.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
    rd.close()
    R.contact_sheet(picked, out, n=len(picked))
    return total


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "loop"
    ids = "--no-ids" not in sys.argv
    run = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else "t4"
    suf = RUN_INFO[run][1]
    if mode == "still":
        stills(run=run)
    elif mode == "test":
        crf = int(sys.argv[2])
        stream(range(1527, 1527 + 300), R.QA_DIR / f"_test_crf{crf}{suf}.mp4", crf, ids=ids, run=run)
    elif mode == "loop":
        stream(range(LOOP[0], LOOP[1] + 1), R.VIDEO_DIR / f"demo_loop{suf}.mp4", crf=20, ids=ids, run=run)
        init(ids, run)
        R.write_png(render_frame(1681), R.STILL_DIR / f"demo_loop{suf}.png")
    elif mode == "full":
        stream(range(R.N_FRAMES), R.VIDEO_DIR / f"demo_full{suf}.mp4", crf=21, ids=ids, run=run)
    elif mode == "sheet":
        for name in ["demo_loop", "demo_full"]:
            src = R.VIDEO_DIR / f"{name}{suf}.mp4"
            if src.exists():
                print(name, sheet(src, R.QA_DIR / f"{name}{suf}_sheet.png"))


if __name__ == "__main__":
    main()
