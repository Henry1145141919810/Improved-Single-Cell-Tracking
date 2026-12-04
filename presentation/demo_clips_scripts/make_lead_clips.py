from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_lib as R

PKG = R.FP / "草履虫追踪_最终主线交付包_20261202" / "草履虫追踪_最终主线交付包_20261202"
SRC_DIR = PKG / "04_核验视频"
TMP = R.QA_DIR / "lead_videos"
FF = imageio_ffmpeg.get_ffmpeg_exe()

CLIPS = {
    "R01": dict(name="lead_R01_tailguard", first=0, last=37, poster=28),
    "R03": dict(name="lead_R03_dimbridge", first=0, last=46, poster=28),
}


def copy_sources() -> dict[str, Path]:
    TMP.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in sorted(SRC_DIR.glob("R0*.mp4")):
        k = p.name[:3]
        dst = TMP / f"{k}.mp4"
        if not dst.exists() or dst.stat().st_size != p.stat().st_size:
            shutil.copyfile(p, dst)
        out[k] = dst
    return out


def probe(path: Path) -> dict:
    r = subprocess.run([FF, "-hide_banner", "-i", str(path)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    s = r.stderr
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", s)
    v = re.search(r"Video: (\w+).*?, (\d+)x(\d+).*?, ([\d.]+) fps", s)
    secs = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3))
    return dict(codec=v.group(1), w=int(v.group(2)), h=int(v.group(3)), fps=float(v.group(4)), dur=secs,
                bytes=path.stat().st_size)


def read_frames(path: Path) -> list[np.ndarray]:
    rd = imageio_ffmpeg.read_frames(str(path))
    meta = next(rd)
    w, h = meta["size"]
    return [np.frombuffer(b, np.uint8).reshape(h, w, 3).copy() for b in rd]


def transcode(src: Path, dst: Path, first: int, last: int, fps: float, crf: int = 18):
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS"
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-vf", vf, "-r", f"{fps:g}",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", str(dst)]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(CLIPS))
    a = ap.parse_args()
    src = copy_sources()
    for k, p in src.items():
        info = probe(p)
        n = len(read_frames(p))
        print(f"{k}: {info['w']}x{info['h']} {info['fps']:g} fps {info['dur']:.2f} s {n} frames codec {info['codec']} "
              f"{info['bytes']} B")
    for k in a.only:
        c = CLIPS[k]
        info = probe(src[k])
        frames = read_frames(src[k])
        mp4 = R.VIDEO_DIR / f"{c['name']}.mp4"
        transcode(src[k], mp4, c["first"], c["last"], info["fps"])
        Image.fromarray(frames[c["poster"]]).save(R.STILL_DIR / f"{c['name']}.png", optimize=True)
        out = read_frames(mp4)
        R.contact_sheet(out, R.QA_DIR / f"{c['name']}_sheet.png", n=6, width=1600)
        oi = probe(mp4)
        print(f"{c['name']}: {oi['w']}x{oi['h']} {oi['fps']:g} fps {len(out)} frames {oi['dur']:.2f} s "
              f"{oi['codec']} {oi['bytes']} B poster=source frame #{c['poster'] + 1}")


if __name__ == "__main__":
    main()
