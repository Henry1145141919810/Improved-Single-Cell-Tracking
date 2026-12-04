"""Cut the first N frames of the full recording into the sample pack used by the quick start.

    python tools/make_sample_data.py <chunk_only dir> <raw frame dir> <out.zip> [--frames 150]

Raw frames are cropped to the channel bounds in roi_crop.json (the tracker accepts pre-cropped raw frames), so the
pack stays small. The zip unpacks into a tracker's data/ folder:
    frames/chunk_only/160_degrees_WithSC{i}.jpg
    raw_frames/160_degrees_WithSC/160_degrees_WithSC{i}.jpg
"""
import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROI = Path(__file__).resolve().parents[1] / "paramecium_tracker_v7" / "data" / "frames" / "chunk_only" / "_roi_cropped"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chunk_dir", type=Path)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    crop = json.loads((ROI / "roi_crop.json").read_text(encoding="utf-8"))
    y0, y1, x0, x1 = crop["source_bounds_yx"]
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as zf:
        for i in range(args.frames):
            name = f"160_degrees_WithSC{i}.jpg"
            zf.write(args.chunk_dir / name, f"frames/chunk_only/{name}")
            raw = cv2.imdecode(np.fromfile(args.raw_dir / name, np.uint8), cv2.IMREAD_GRAYSCALE)
            raw = raw[y0:y1, x0:x1]
            ok, buf = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            if not ok:
                raise RuntimeError(f"could not encode {name}")
            zf.writestr(f"raw_frames/160_degrees_WithSC/{name}", buf.tobytes())
    print(f"{args.out}: {args.frames} frames, {args.out.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
