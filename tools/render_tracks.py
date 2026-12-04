"""Draw a run's tracks over the background-subtracted frames and save an MP4 (and optionally a GIF).

    python tools/render_tracks.py <all_track_points.csv[.gz]> <frames dir> <out.mp4> [--gif out.gif]
           [--start 0] [--frames 150] [--box x,y,w,h] [--width 1280] [--trail 20] [--fps 15]

Each track gets a fixed colour, a ring at its current point, its id and a fading trail of its last positions.
Only real detections are in the point table, so a track that is not seen in a frame is not drawn there.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from frame_io import enhance, read_gray

PALETTE = ["#F5A623", "#5AA9E6", "#7BD389", "#FF7AB6", "#B39DFF", "#3FD0E0", "#FF6B5E", "#C8E66B",
           "#FFB86B", "#8FD3FF", "#E89BFF", "#6BE0B0"]


def bgr(hexc):
    h = hexc.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def colour(tid):
    return bgr(PALETTE[int(tid) % len(PALETTE)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points", type=Path)
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gif", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--box", type=str, help="crop x,y,w,h in frame pixels (default: whole frame)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--trail", type=int, default=20)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--gif-fps", type=float, default=10)
    args = ap.parse_args()

    pts = pd.read_csv(args.points, usecols=["frame", "track_id", "x", "y"])
    first = read_gray(args.frames_dir, args.start)
    x0, y0, w, h = map(int, args.box.split(",")) if args.box else (0, 0, first.shape[1], first.shape[0])
    s = args.width / w
    size = (args.width, int(round(h * s)) // 2 * 2)
    by_frame = {f: g for f, g in pts.groupby("frame")}
    history = {}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
    gif_frames = []
    for f in range(args.start, args.start + args.frames):
        img = enhance(read_gray(args.frames_dir, f)[y0:y0 + h, x0:x0 + w])
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        rows = by_frame.get(f)
        seen = set()
        if rows is not None:
            for r in rows.itertuples():
                if not (x0 <= r.x < x0 + w and y0 <= r.y < y0 + h):
                    continue
                tid = int(r.track_id)
                history.setdefault(tid, []).append((f, (r.x - x0) * s, (r.y - y0) * s))
                seen.add(tid)
        for tid, trail in history.items():
            trail[:] = [p for p in trail if f - p[0] < args.trail]
            if len(trail) > 1:
                for (fa, xa, ya), (fb, xb, yb) in zip(trail, trail[1:]):
                    if fb - fa > 1:
                        continue
                    a = 0.25 + 0.75 * (args.trail - (f - fb)) / args.trail
                    c = tuple(int(v * a) for v in colour(tid))
                    cv2.line(img, (int(xa), int(ya)), (int(xb), int(yb)), c, 2, cv2.LINE_AA)
            if tid in seen:
                _, x, y = trail[-1]
                cv2.circle(img, (int(x), int(y)), 9, colour(tid), 2, cv2.LINE_AA)
                cv2.putText(img, str(tid), (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            colour(tid), 1, cv2.LINE_AA)
        cv2.putText(img, f"frame {f}   tracks in view {len(seen)}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 210, 220), 1, cv2.LINE_AA)
        writer.write(img)
        if args.gif and (f - args.start) % max(1, round(args.fps / args.gif_fps)) == 0:
            gif_frames.append(img[:, :, ::-1].copy())
    writer.release()
    print(f"{args.out}: {args.frames} frames, {size[0]}x{size[1]}")

    if args.gif:
        from PIL import Image
        imgs = [Image.fromarray(a) for a in gif_frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], loop=0,
                     duration=int(1000 / args.gif_fps), optimize=True)
        print(f"{args.gif}: {len(imgs)} frames, {args.gif.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
