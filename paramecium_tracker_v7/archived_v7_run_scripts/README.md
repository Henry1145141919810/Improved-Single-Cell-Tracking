# Archived V7 run scripts

These are the offline scripts that produced the reported V7 numbers on the home video (2,067 frames). They are kept as
they were run, with two changes: absolute paths were replaced by environment variables, and the module docstrings were
rewritten.

The integrated entry point (`python win_entry.py v7`, or `r5_final_strong`, see the [V7 README](../README.md)) merges
the same steps into one run. It was **not** the run that produced the reported numbers; this folder documents the run
that did.

## Run order

| Step | What | Code | Output | Recorded runtime |
|---|---|---|---|---|
| 1 | Full online + reverse run, variant `r5_v4` | `python win_entry.py r5_v4` in the tracker folder. The exact code version of the original run was not recovered. | `runs/r5_v4/` (the `V7_ONLINE_RUN` folder) | online 2,571.9 s + reverse 2,535.8 s |
| 2 | Layer 1: ghost re-cleaning and soft stitching, strict and strong branches | [`run_v6d_and_dim_v4.py`](run_v6d_and_dim_v4.py) | `<V7_OUT>/dim_rescue_v4/` | 257.4 s |
| 3 | Layer 2: self-calibrated dim-cell bridging | [`run_tier2_selfcalib_bridge.py`](run_tier2_selfcalib_bridge.py), which imports helpers from [`run_full_2067_offline_1plus2.py`](run_full_2067_offline_1plus2.py) | `<V7_OUT>/tier2_selfcalib_bridge/` | 131.1 s |

Step 1 took about 1 h 30 min from start to final write (its recorded parts are the online pass, 2,571.9 s, and reverse tracking, 2,535.8 s); steps 2 and 3 took about 6.5 min, about 1 h 37 min in all, on a laptop CPU (Ryzen 9 8940HX).

**V7 is `tier2_selfcalib_bridge/F2_v6d_strong_final.csv.gz`**, the strong branch. `F1_v6d_strict_final.csv.gz` is the
strict branch ("V7 strict" in [`../../results/version_metrics/metrics_v7.md`](../../results/version_metrics/metrics_v7.md)).

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `V7_CODE_DIR` | the tracker folder (parent of this folder) | Where `src/` is imported from. |
| `V7_ONLINE_RUN` | `runs/r5_v4` | Folder of the finished online + reverse run (step 1). |
| `V7_OUT` | `runs/archived_v7` | Output root of steps 2 and 3. |
| `TRACK_FRAMES` | `<V7_CODE_DIR>/data/frames/chunk_only` | Background-subtracted frames, with `_roi_cropped/` inside (masks). |
| `V7_FRAME_CACHE` | `<V7_OUT>/dim_rescue_v4/frame_cache` (step 2), `<V7_OUT>/offline_1plus2_v1/frame_cache` (step 3) | Optional folder of `<frame name>.npy` arrays. A frame with an `.npy` file is loaded from it; any other frame is read from its JPEG in `TRACK_FRAMES`. Nothing in these scripts writes this cache. |

The defaults of `V7_ONLINE_RUN` and `V7_OUT` are relative to the **current directory**, so run the scripts from the
tracker folder (`paramecium_tracker_v7/`) to use them.

## How to rerun

From `paramecium_tracker_v7/`, with the full 2,067 frames in place (see the [V7 README](../README.md#full-run)):

```bash
# Step 1: online + reverse run. SAVE_ONLINE=1 is required: layer 1 reads online_points.csv.gz.
SAVE_ONLINE=1 RECORD_SHAPE=1 PATCH_SCALE_FREE=1 SCENE_SCALE_JSON=data/scene_scale.json python win_entry.py r5_v4

# Step 2: layer 1
python archived_v7_run_scripts/run_v6d_and_dim_v4.py

# Step 3: layer 2
python archived_v7_run_scripts/run_tier2_selfcalib_bridge.py
```

In PowerShell, set the variables first, for example `$env:SAVE_ONLINE = "1"`, then run the command.

Notes:

- Round-5 runs, `r5_v4` included, were made with `RECORD_SHAPE=1`, `PATCH_SCALE_FREE=1` and `SCENE_SCALE_JSON` set
  (comment above `r5_mainline_on` in [`../run_experiments.py`](../run_experiments.py)). Because the original code
  version of step 1 was not recovered, today's `r5_v4` may not reproduce the original run point for point. Its
  recorded settings and source hash are in
  [`../../results/v7_provenance/online_run_config_resolved.json`](../../results/v7_provenance/online_run_config_resolved.json).
- Steps 2 and 3 read every frame in `TRACK_FRAMES`. It must be the same frame set that step 1 tracked.
- Step 2 prints a check on online track 512 of the home-video run (`int(...)` of its last frame). On a run without
  that track, for example a short window, the script stops with a `ValueError`. Step 3's checks on fixed track ids
  only print.
- Importing `run_full_2067_offline_1plus2.py` creates the empty folder `<V7_OUT>/offline_1plus2_v1/`.

## What each script reads and writes

### `run_v6d_and_dim_v4.py` (layer 1)

Reads from `V7_ONLINE_RUN`: `scene_scale.json`, `config_resolved.json` (its stitch settings), `overlap_split_log.csv`
(contact evidence), `online_points.csv.gz`, `all_track_points.csv`, `reverse_seeds.csv`, `reverse_met_tracks.csv`,
`ghost_segments.csv`, `reverse_points.csv.gz`.

What it does:

1. Fits the HMM ghost model (`bg_visual_hmm`, with end-burr trimming and strong mid-track cuts) on the online points.
2. Cleans the online points with it, and cleans the `r5_v4` result with track ids reset to the pre-stitch ids
   (`original_track_id`). It keeps the reverse-track points and the forward points that survived the online cleaning.
3. Runs `stitch_confirmed` (reverse joins gated by own speed, then the soft global stitch) twice: strict
   (`F1_v6d_strict`) and strong (`F2_v6d_strong`, near-tie pairings kept).
4. Tries a first dim-gap rescue on both branches. Step 3 does **not** use this rescue; it starts from the stitched
   tables of point 3.

Writes to `<V7_OUT>/dim_rescue_v4/`:

| File | Content |
|---|---|
| `F1_v6d_strict/all_track_points.csv.gz`, `F2_v6d_strong/all_track_points.csv.gz` | Stitched point tables (input of step 3). |
| `F1_v6d_strict/`, `F2_v6d_strong/`: `stitch_links.csv`, `stitch_candidates.csv`, `reverse_endpoint_joins.csv`, `reverse_join_rejected.csv` | Stitch records of each branch. |
| `F1_v6d_strict_rescued.csv.gz`, `F2_v6d_strong_rescued.csv.gz`, `*_bridges.csv` | Result of the first dim-gap rescue (not used later). |
| `comparison_v4.csv` | Summary row per table (tracks, tracks covering 60 / 80 / 90 % of the video by observed points, spans, interior ends, jumps, bridges). |

### `run_tier2_selfcalib_bridge.py` (layer 2)

Reads `scene_scale.json`, `all_track_points.csv` and `ghost_windows.csv.gz` from `V7_ONLINE_RUN`, and the two stitched
tables from `<V7_OUT>/dim_rescue_v4/`.

What it does: fits the self-calibrated dim-cell model on the `r5_v4` result (confirmed dim frames against background
patches), walks every remaining gap of both branches from both ends with that model, and keeps a bridge when both walks
lock onto the same cell and pass the speed and wall checks. The strong branch also keeps near-tie bridges.

Writes to `<V7_OUT>/tier2_selfcalib_bridge/`:

| File | Content |
|---|---|
| `F2_v6d_strong_final.csv.gz` | **V7**: final point table of the strong branch. |
| `F1_v6d_strict_final.csv.gz` | Final point table of the strict branch. |
| `F1_v6d_strict_bridges.csv`, `F2_v6d_strong_bridges.csv` | One row per bridge (source, target, gap, hits, lock frames, score, ...). |
| `comparison_tier2a.csv` | Summary rows before and after bridging for both branches. |

### `run_full_2067_offline_1plus2.py` (helpers)

Step 3 imports `SelfCalibDimModel`, `BridgeState`, `step3_dim_bridge_sweeps`, `finalize_step3` and `make_diff_reader`
from it. Run as a script, it performs an earlier ordering of the offline steps (ghost cleaning, residual dim tracks,
global stitching, dim bridging) and writes `<V7_OUT>/offline_1plus2_v1/`. That ordering was not used for the reported
V7 result.

## Recorded results

The tables of the reported run are kept in [`../../results/v7_provenance/`](../../results/v7_provenance/):

| File | Corresponds to |
|---|---|
| `online_run_config_resolved.json` | `config_resolved.json` of the `r5_v4` run (step 1). |
| `scene_scale_r5_v4.json` | `scene_scale.json` of the `r5_v4` run (same values as `../data/scene_scale.json`). |
| `stage_comparison_online_run.csv` | The `r5_v4` row of `comparison.csv` (step 1). |
| `stage_comparison_layer1.csv` | `comparison_v4.csv` (step 2). |
| `stage_comparison_final.csv` | `comparison_tier2a.csv` (step 3). |

The final point tables themselves (and the other run records) are in `run_records.zip`, an asset of the `v1.0.0`
GitHub release of this repository.
