# Tools

Small stand-alone scripts for working with the frames and with tracker output. They need `numpy`,
`opencv-python-headless` and `pandas`; the GIF option of `render_tracks.py` also needs `Pillow` (installed with
`scikit-image`). Run them from the repository root.

| File | What it does |
|---|---|
| [`render_tracks.py`](render_tracks.py) | Draws a run's tracks over the background-subtracted frames and saves an MP4, and optionally a GIF |
| [`make_sample_data.py`](make_sample_data.py) | Cuts the first N frames of the full recording into the sample-pack zip |
| [`frame_io.py`](frame_io.py) | Frame reading and the contrast stretch used by `render_tracks.py` |

## render_tracks.py

```text
python tools/render_tracks.py <all_track_points.csv[.gz]> <frames dir> <out.mp4> [--gif out.gif]
       [--start 0] [--frames 150] [--box x,y,w,h] [--width 1280] [--trail 20] [--fps 15] [--gif-fps 10]
```

| Argument | Meaning | Default |
|---|---|---|
| `points` | A point table with the columns `frame`, `track_id`, `x`, `y` (plain or gzipped CSV) | required |
| `frames_dir` | Folder with the background-subtracted frames `160_degrees_WithSC{frame}.jpg` | required |
| `out` | Output MP4; its folder is created if needed | required |
| `--gif` | Also write a GIF to this path | off |
| `--start` | First frame to draw | 0 |
| `--frames` | Number of frames to draw | 150 |
| `--box` | Crop `x,y,w,h` in frame pixels | whole frame |
| `--width` | Output width in pixels; the height follows the crop's aspect ratio, rounded to an even number | 1280 |
| `--trail` | Length of the fading trail, in frames | 20 |
| `--fps` | MP4 frame rate | 15 |
| `--gif-fps` | GIF frame rate; the GIF keeps every `round(fps / gif-fps)`-th frame | 10 |

Each track gets a fixed colour (by track ID, from a 12-colour palette), a ring at its current point, its ID, and a
fading trail of its last positions. A trail is not drawn across frames where the track has no point. Every row of the
point table is drawn; rows are not filtered by `point_type`. The top-left corner shows the frame number and the
number of tracks in view. The MP4 is written by OpenCV with the `mp4v` codec, which some browsers do not play; the
GIF plays everywhere.

Example: the first 150 frames of a V7 run, after `python win_entry.py v7` in `paramecium_tracker_v7/`:

```bash
python tools/render_tracks.py paramecium_tracker_v7/runs/v7/all_track_points.csv \
    paramecium_tracker_v7/data/frames/chunk_only runs/v7_first150.mp4 --frames 150 --gif runs/v7_first150.gif
```

The outputs go to `runs/`, which git ignores; `render_tracks.py` creates the folder.

Use `--box` to zoom into part of the 5845 x 647 channel, for example `--box 4000,0,1800,647`.

## make_sample_data.py

```text
python tools/make_sample_data.py <chunk_only dir> <raw frame dir> <out.zip> [--frames 150] [--quality 95]
```

It writes the first `--frames` frames into an uncompressed zip that unpacks into a tracker's `data/` folder:

```text
frames/chunk_only/160_degrees_WithSC{i}.jpg              background-subtracted frames, copied as they are
raw_frames/160_degrees_WithSC/160_degrees_WithSC{i}.jpg   raw frames, cropped to the channel
```

The raw frames are cropped to the channel bounds in
`paramecium_tracker_v7/data/frames/chunk_only/_roi_cropped/roi_crop.json` (`source_bounds_yx`: rows 1588 to 2235,
columns 4 to 5849 of the 6048 x 4032 frame) and re-encoded as JPEG at `--quality`. The trackers accept raw frames that
are already cropped to this size, so the pack stays small. The 150-frame sample pack on the Releases page was made
with this script.

## frame_io.py

| Function | What it does |
|---|---|
| `read_gray(folder, frame, prefix="160_degrees_WithSC")` | Reads `<folder>/<prefix><frame>.jpg` as an 8-bit grayscale image (through `np.fromfile` and `cv2.imdecode`, so paths with non-ASCII characters work on Windows); raises `FileNotFoundError` if the file is missing or cannot be decoded |
| `enhance(gray, floor=1.5, span=14.0, gamma=0.6)` | Makes the dim background-subtracted frames visible (cells peak around gray level 20 of 255): Gaussian blur (sigma 0.7), `((x - floor) / span)` clipped to 0..1, raised to `gamma`, then mapped onto a dark blue-black to near-white colour ramp. Returns a 3-channel BGR image |

## Related folders

- [`../presentation/`](../presentation/): the scripts behind the demo clips. They draw in more detail but expect a
  fixed folder layout.
- [`../results/`](../results/): result tables and the list of run records in the release assets.
