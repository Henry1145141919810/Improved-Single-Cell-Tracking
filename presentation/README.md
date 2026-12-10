# Presentation: demo clips, demo video and report figure

The slides and the demo video were made for Final Project Day (Dec 6). In them, "V6" is the wall-direction variant `t4_reversal`, which the final report and the rest of this repository call **V5 + wall-dir**.

This folder holds the scripts that render the explanatory clips, the stills, the demo video and the all-versions bar
chart. The scripts do not track anything. They read finished point tables from tracker runs, the input frames, and a
few run logs, and they draw on top of the frames.

Rendered results are not stored here. A selection of rendered clips and stills (some renamed) is in
[`../docs/media/`](../docs/media/).

## Folder map

| Path | What it is |
|---|---|
| [`demo_clips_scripts/`](demo_clips_scripts/) | One script per clip, plus the shared drawing library `render_lib.py` and `overview_draw.py` |
| [`demo_video/`](demo_video/) | `make_final_demo_video.py` assembles the 3:26 demo video from the clips; `captions.json` and `numbers.json` drive it. See [`demo_video/README.md`](demo_video/README.md) |
| [`report_figures/make_version_chart.py`](report_figures/make_version_chart.py) | Bar chart of mean track span and tracks covering at least 60% of the video, Fiji / TrackMate and V1 to V7 |

## Requirements

- Python 3.12 with `numpy`, `pandas`, `opencv-python-headless` (or `opencv-python`) and `Pillow` (all pinned in
  [`../requirements.txt`](../requirements.txt)), plus `imageio-ffmpeg==0.8.2` (MP4 writing; it ships its own ffmpeg).
  `make_version_chart.py` also needs `matplotlib==3.11.2`:

  ```bash
  pip install -r requirements.txt imageio-ffmpeg==0.8.2 matplotlib==3.11.2   # from the repository root
  ```
- Fonts: the scripts look for Windows font files (`C:/Windows/Fonts/`: Bahnschrift and Arial in `render_lib.py`,
  Segoe UI and Arial in `make_final_demo_video.py`). If none is found, Pillow's small default font is used, so text
  looks different on other systems.
- The input frames and the run records at the paths listed below. None of them are in git.

## Paths the scripts expect

The scripts were written against the project's working folders, not against this repository's layout. All paths are
built in [`demo_clips_scripts/render_lib.py`](demo_clips_scripts/render_lib.py) from the script's own location:

| Constant | Resolves to |
|---|---|
| `DEMO` | this `presentation/` folder |
| `FP` | the repository root (the parent of `presentation/`) |
| `HO` | `<repository root>/ParameciumTracking_Handoff_20261127/`, the working folder of the V4 to V6 tracker |
| `CHUNK_DIR` | `HO/data/frames/chunk_only/` (background-subtracted frames `160_degrees_WithSC{f}.jpg`) |
| `RAW_DIR` | `HO/data/raw_frames/160_degrees_WithSC/` (stored frames, full size 6048 x 4032) |
| `GIF_DIR`, `STILL_DIR`, `VIDEO_DIR` | `presentation/assets/gifs/`, `assets/stills/`, `assets/video/` (outputs) |
| `QA_DIR` | `presentation/qa/` (contact sheets and check images, outputs) |

To run the scripts, recreate this layout next to `presentation/` (or edit the constants in `render_lib.py`):

```text
<repository root>/
├── presentation/                                   this folder; outputs go to assets/, qa/ and data/
├── ParameciumTracking_Handoff_20261127/            not in git
│   ├── data/frames/chunk_only/                     all 2,067 background-subtracted frames
│   ├── data/frames/chunk_only/_roi_cropped/        roi_mask.png, wall_mask.png, roi_crop.json
│   ├── data/raw_frames/160_degrees_WithSC/         full-size stored frames
│   ├── data/detection_ui_config.json
│   ├── baseline/rs69_fix_stitch/                   V4 run
│   ├── design/local_runs/round3/t2_final_record/   V5 run
│   ├── design/local_runs/round3/online_base_v2/    online-pass record
│   ├── design/local_runs/round4/t4_reversal/       V6 run
│   ├── design/local_runs/ml/                       dt1_reference/, armD_T2/, armL_C1/
│   ├── design/gold/                                gold_links.csv, gold_ghosts.csv
│   ├── design/analysis/score_arms.py
│   ├── design/ml_baseline/                         results.json, full_table.csv
│   └── src/stitching.py
└── <V7 delivery package folder>/<same name again>/
    ├── 03_.../                                     V7 result tables
    ├── 04_.../                                     Arthur's verification videos R01_*.mp4, R03_*.mp4
    └── 05_.../                                     V7 source code (run_experiments.py)
```

The V7 package folder and its `03_`, `04_` and `05_` subfolders have Chinese names. Copy them from the `RUNS`
dictionary and `V7_BRIDGES` in `render_lib.py`, from `PKG` in `make_lead_clips.py` and `make_metrics_v7.py`, and
from `V7_SRC` in `make_online_v7.py`, or change those constants.

Point tables, by the key that `render_lib.load_points()` takes:

| Key | Version | File |
|---|---|---|
| `rs69` | V4 | `HO/baseline/rs69_fix_stitch/all_track_points.csv` |
| `t2` | V5 | `HO/design/local_runs/round3/t2_final_record/all_track_points.csv.gz` |
| `t2_prestitch` | V5 before stitching | `HO/design/local_runs/round3/t2_final_record/prestitch_points.csv.gz` |
| `online_v2` | online pass only | `HO/design/local_runs/round3/online_base_v2/online_points.csv.gz` |
| `t4` | V6 | `HO/design/local_runs/round4/t4_reversal/all_track_points.csv.gz` |
| `dt1` | V5 points cut at every detection gap (frame-to-frame linking reference) | `HO/design/local_runs/ml/dt1_reference/all_track_points.csv.gz` |
| `yolo_bt` | YOLO26s + ByteTrack, setting T2 | `HO/design/local_runs/ml/armD_T2/all_track_points.csv.gz` |
| `trackastra` | Trackastra, setting C1 | `HO/design/local_runs/ml/armL_C1/all_track_points.csv.gz` |
| `v7` | V7 (`r5_final_strong`, the reported run) | `<V7 package>/03_.../strong_25ge90_final.csv.gz` |
| `v7_strict` | V7 strict (`r5_final`) | `<V7 package>/03_.../strict_21ge90_final.csv.gz` |

`V7_BRIDGES` is `<V7 package>/03_.../strong_25ge90_bridges.csv`, the list of layer-2 dim-cell bridges.

Other run files read by single scripts: `t4_reversal/config_resolved.json`, `stitch_links.csv`,
`ghost_segments.csv`, `reverse_seeds.csv` and `track_statistics.csv`; `online_base_v2/online_cfg.json` and
`overlap_split_log.csv`; `rs69_fix_stitch/split_log.csv`.

Where to get the data: the full input frames are not public (ask the authors). The 150-frame sample pack and the run
records are GitHub Release assets of this repository (see [`../results/README.md`](../results/README.md)). Copy the
files into the layout above. Before running a script, check that every file it reads exists.

## Running

Run the clip scripts from `presentation/`. Each script imports `render_lib.py` from its own folder, and all paths are
absolute, so the working directory does not change where files are read or written.

```bash
cd presentation
python demo_clips_scripts/make_hero.py v7
python demo_clips_scripts/make_stitch.py --v7
```

Most clip scripts write a GIF to `assets/gifs/`, an MP4 to `assets/video/`, a poster PNG to `assets/stills/` and a
contact sheet to `qa/` (`make_lead_clips.py` and `make_demo_video.py` write no GIF). Many also write a facts file to
`presentation/data/` with the numbers shown in the clip.

## Clip scripts (`demo_clips_scripts/`)

Scripts for V6 and V7 share their events and look. The V7 versions carry the suffix `_v7` in their output names.

| Script | What it renders | Reads | Options | Output names |
|---|---|---|---|---|
| `make_problem_reveal.py` | The problem: a full stored frame looks black; the view zooms into the channel and fades to the contrast-enhanced crop, where the cells appear | full-size raw frames, chunk frames | none | `problem_reveal` |
| `make_hero.py` | Hero clip: tracks with glowing fading trails over part of the channel (frames 1640 to 1711), plus a 1920 x 1080 "bleed" version used as the title background | `t4` or `v7` | `[run] [still_frame]`; run defaults to `t4` | `hero`, `hero_bleed` (`_v7` for V7) |
| `make_contrast_gifs.py` | Side by side, same crop and frames: frame-to-frame linking vs V6, and YOLO26s + ByteTrack vs V6, counting distinct IDs; also whole-video track spans | `dt1`, `yolo_bt`, `t4` | keys `baseline_vs_ours`, `ml_vs_ours` (default both) | `baseline_vs_ours`, `ml_vs_ours`, `data/track_span_stats.csv` |
| `make_contrast_gifs_v7.py` | The same two comparisons with V7 on the right | `dt1`, `yolo_bt`, `t4`, `v7` | `render`, `scan` (search the video for windows of similar density), `spans` (default all three) | `baseline_vs_ours_v7`, `ml_vs_ours_v7`, `data/track_span_stats_v7.csv` |
| `make_detect_split.py` | V6 splits two touching cells so each keeps its ID (tracks 246 and 426, frames 1101 to 1105) | `t4`, `t2`, `rs69`, online and V4 split logs, V6 config | none | `detect_split` |
| `make_association.py` | V6 keeps a fading cell through history-guided local re-detection with a lower threshold (track 26, frames 67 to 109) | `t4`, `online_v2`, both configs | none | `association` |
| `make_rescue.py` | V6 recovers a cell through a crossing (cells 587 and 544, frames 1303 to 1323) | `t4`, `online_v2`, V4 run | none | `rescue` |
| `make_online_v7.py` | V7 versions of the three clips above (it imports those scripts), and whole-video statistics of the online stages, V7 next to V6 | `v7`, `t4`, V6 config, V7 source | `detect_split`, `association`, `rescue`, `stats` (default all four) | `detect_split_v7`, `association_v7`, `rescue_v7`, `data/online_modules_v7_stats.json` |
| `make_reverse_track.py` | Reverse tracking walks back from a late track's first point and recovers its missed start (V6 fragment 612; V7 fragment 614) | `t4`, `online_v2`, `reverse_seeds.csv`; `v7` and `t4` with `--v7` | `--v7` | `reverse_track` (`_v7`) |
| `make_stitch.py` | V6 stitch: track 4's fragments 1227 and 1228 joined across a 14-frame gap at the wall, with the predicted path. With `--v7`: a layer-1 soft stitch in V7 (fragments 560 and 765, 10-frame gap) | `t4`, `t2`, `rs69`, gold links, ROI and wall masks; `v7` and bridges with `--v7` | `--v7` | `stitch`, `stitch_final.png`, `data/stitch_summary_v6.json`; `stitch_v7`, `data/stitch_summary_v7.json` |
| `make_dim_bridge.py` | V7 layer-2 dim-cell bridge: a faint stretch walked from both ends and joined (default bridge 632 to 1023) | `v7`, bridges, `t4`, `t2` | `--bridge 53 981` for the other example | `dim_bridge_v7`, `dim_bridge_v7_53_981`, `data/<name>_facts.json` |
| `make_ghost_trim.py` | Ghost trimming, before and after: online track 458 keeps going as a "ghost" on noise after the cell is gone; the tail is cut (gold ghost item T1_H32) | `online_v2`, `t2_prestitch`, `t4`, `ghost_segments.csv`, gold ghosts | none | `ghost_trim` |
| `make_reversal_check.py` | V6's wall-direction check, side by side: V5 joins two different cells at the wall (left), V6 keeps them apart (right), on gold-set junctions | `t2`, `t4`, gold links, ROI mask | `--out B13 A14` (default), `--survey`, `--cases ...` | `reversal_check`, `reversal_check_2`, `data/reversal_check_claims.csv` |
| `make_lead_clips.py` | Trimmed copies of Arthur's verification videos R01 (tail guard) and R03 (dim bridge) from the V7 package | `04_.../R0*.mp4` | `--only R01 R03` | `lead_R01_tailguard`, `lead_R03_dimbridge` |
| `make_demo_video.py` | The whole 5,845-px channel in two stacked halves at 1920 x 1080, all tracks, IDs and counters | `t4` or `v7` | mode `loop` (frames 1527 to 2066, default), `full` (all 2,067 frames at 30 fps, i.e. 2x speed), `still`, `test <crf>`, `sheet`; `--run t4\|v7`; `--no-ids` | `demo_loop`, `demo_full` (`_v7` for V7) |
| `make_overview_facts.py` | A table of channel facts with their sources: V6 track counts, cell area and brightness, speed, and a template-match check of the crop offset inside the raw frames | `t4`, raw and chunk frames, `roi_crop.json` | none | `data/overview_facts.csv` |
| `make_metrics_versions.py` | Version metrics table, Fiji / TrackMate and V1 to V6, ML baseline, NUDT | V4 to V6 runs, ML results, midterm report source, NUDT folders | `--rescore` | `data/metrics_versions.json`, `.md` |
| `make_metrics_v7.py` | The same with V7 (strong and strict), paired tests on the gold set, V7 stage statistics | V4 to V7 runs, `data/metrics_versions.json`, `data/stitch_summary_v6.json`, `data/score_arms_v7.json` | `--rescore` | `data/metrics_v7.json`, `.md` |
| `render_lib.py` | Shared library, not run on its own: paths, colour palette, frame loading and contrast stretch, point-table loading, drawing helpers, GIF / MP4 / PNG writers, contact sheets | | | |
| `overview_draw.py` | Shared helpers, not run on its own: track layer with fading trails, glow compositing, ID labels, a streaming MP4 writer, easing | | | |

Notes:

- `make_metrics_versions.py` and `make_metrics_v7.py` produced the files in
  [`../results/version_metrics/`](../results/version_metrics/). Without saved scores in `presentation/data/` they call
  the scorer `HO/design/analysis/score_arms.py` (in this repository:
  `../paramecium_tracker_v4_to_v6/design/analysis/score_arms.py`) through a separate environment at
  `<repository root>/ml_env/.venv/Scripts/python.exe`. `make_metrics_versions.py` also reads the midterm report source
  `<repository root>/midterm_report_en_v2.tex` and NUDT folders under `../new_modality_benchmark/` in their original
  layout. These two scripts are a record of how the numbers were computed. They do not run from a fresh clone.
- `make_metrics_v7.py` needs the outputs of `make_metrics_versions.py` and `make_stitch.py` first.
- `make_problem_reveal.py` and `make_overview_facts.py` need full-size raw frames. Raw frames that are already cropped
  to the channel, as in the 150-frame sample pack, do not work for them.

## Demo video (`demo_video/`)

`make_final_demo_video.py` builds the silent 3:26 demo video (1920 x 1080, 30 fps) from the rendered clips.
`captions.json` sets the segment order, durations, clip sources, playback speed and every on-screen text.
`numbers.json` holds every number on the result cards and in the captions. Details, the section list and the clip
sources are in [`demo_video/README.md`](demo_video/README.md).

Inputs, all relative to `presentation/`:

- the clips listed in `captions.json`, in `assets/video/`: `problem_reveal.mp4`, `baseline_vs_ours_v7.mp4`,
  `detect_split_v7.mp4`, `association_v7.mp4`, `reverse_track_v7.mp4`, `stitch_v7.mp4`, `dim_bridge_v7.mp4`,
  `lead_R03_dimbridge.mp4` and `demo_full_v7.mp4`;
- `assets/stills/hero_bleed_v7.png` (title and closing background);
- chunk frames 1600 to 1723 from `CHUNK_DIR`, for the channel overview.

Render those clips first:

```bash
cd presentation
python demo_clips_scripts/make_problem_reveal.py
python demo_clips_scripts/make_contrast_gifs_v7.py render
python demo_clips_scripts/make_online_v7.py detect_split association
python demo_clips_scripts/make_reverse_track.py --v7
python demo_clips_scripts/make_stitch.py --v7
python demo_clips_scripts/make_dim_bridge.py
python demo_clips_scripts/make_lead_clips.py --only R03
python demo_clips_scripts/make_demo_video.py full --run v7
python demo_clips_scripts/make_hero.py v7
```

Then build the video, again from the repository root. The script imports `render_lib.py` from `demo_clips_scripts/` by itself:

```bash
cd presentation
python demo_video/make_final_demo_video.py            # full video
python demo_video/make_final_demo_video.py --stills   # one preview frame per segment
```

The script writes `demo_video/CIS5810_Group28_Demo_Video.mp4`, `demo_video/timeline.json` and `demo_video/preview/`.

## Report figure (`report_figures/`)

`make_version_chart.py` draws the all-versions figure: mean track span and tracks covering at least 60% of the video
for Fiji / TrackMate and V1 to V7, with V7 highlighted. The numbers are typed into the script. They come from
section 1 of [`../results/version_metrics/metrics_v7.md`](../results/version_metrics/metrics_v7.md). The script writes
`presentation/figures/fig_versions.pdf` and `fig_versions.png`, and creates the folder if needed:

```bash
python presentation/report_figures/make_version_chart.py
```

## Related folders

- [`../results/`](../results/): the metric tables these scripts read or produced.
- [`../tools/render_tracks.py`](../tools/render_tracks.py): a simple, self-contained way to draw any run's tracks
  over the frames, with no fixed folder layout.
- [`../paramecium_tracker_v4_to_v6/`](../paramecium_tracker_v4_to_v6/) and
  [`../paramecium_tracker_v7/`](../paramecium_tracker_v7/): the trackers that produce the point tables.
