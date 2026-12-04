# V7: the final tracker

V7 is the final version of the paramecium tracker. It is a classical tracker: it uses no training labels and no learned
model. Its input is the background-subtracted video strip of the microfluidic channel (2,067 frames, 15 fps, 5845 x 647
pixels). Its output is one table of observed cell positions with a track id per point.

This folder holds the V7 code, its unit tests, the small configuration files it needs, and the scripts that produced
the reported V7 numbers ([`archived_v7_run_scripts/`](archived_v7_run_scripts/README.md)). Figures and videos of the
method are in the [repository README](../README.md).

## Contents

- [How V7 works](#how-v7-works)
- [Setup](#setup)
- [Quick run on the sample pack](#quick-run-on-the-sample-pack)
- [Full run](#full-run)
- [Variants](#variants)
- [Environment variables](#environment-variables)
- [Outputs](#outputs)
- [Folder map](#folder-map)
- [Module map (`src/`)](#module-map-src)
- [Tests](#tests)
- [Related folders](#related-folders)

## How V7 works

V7 makes two passes over the video.

The [repository README](../README.md) and [docs/method.md](../docs/method.md) group these stages into 8 numbered steps.
Below they are listed in full, including three small stages that the 8-step summary leaves out: the scene-scale
estimate, the contact identity check and the output filter.

```mermaid
flowchart LR
    F[Frames] --> O["Pass 1: online, frame by frame<br/>detect, match, split contacts,<br/>event replay, new tracks"]
    O --> G[HMM ghost cleaning]
    G --> R[Seeded reverse tracking]
    R --> E["Contact identity check<br/>+ output filter"]
    E --> S[Layer 1: soft stitching]
    S --> D[Layer 2: dim-cell bridging]
    D --> T[all_track_points.csv]
```

**Pass 1, online (forward in time, one frame at a time).** These are the online settings of the round-5 variant
`r5_v4`.

1. *Detect.* Each frame is enhanced (x2), thresholded, and every bright component is cleaned around its own median
   brightness and filtered by size and shape (`detection_library.py`). Components that hold more than one cell are cut:
   a recursive median split (`recursive_split.py`), an Otsu split of merged blobs (`median_split_dyn.py`) and a
   Canny-edge seam test (`canny_split.py`). Thin fibre-like components are rejected.
2. *Match.* Every live track and every candidate vote for each other. A pair is accepted only when both votes agree
   (mutual best match). The similarity combines distance to the predicted position, area, brightness, shape,
   orientation, heading and a rotation-aligned appearance patch. Uncertain tracks wait until the others have chosen.
3. *Search locally when a track finds nothing.* The track searches its predicted area again with a threshold tied to
   its own recent brightness (dynamic continuation). An isolated track can also be found from the signed difference
   between two raw frames (a motion "dipole", `dipole_continuation.py`). A track that still finds nothing is held on
   its prediction for up to 5 frames (longer during contacts); held positions are not written to the output.
4. *Split contacts.* When two or more tracks predict onto one blob, the blob is split at their positions by a Gaussian
   mixture and a joint template fit (`overlap_split.py`). The summed brightness decides how many cells are really in
   the blob; a track that gets no part waits up to 10 frames.
5. *Replay events.* When a track breaks, short trial histories with other candidates are tried on a copy of the track
   state. A trial is committed only if it is accepted (`event_recovery.py`).
6. *Start new tracks.* Unclaimed blobs with an area of at least 20 pixels start new tracks. A dim cell that the
   detector rejects can also start a track if it keeps a cell-like shape and moves over the last frames; such a track
   is on probation (it cannot take blobs from established tracks) until it has 4 observed points and has moved.

**Pass 2, offline (the whole video at once).**

1. *Scene scale.* A body length L (square root of the median area) and a typical speed v0 are estimated from confident
   matches (`scene_scale.py`). Later stages express their limits in units of L and v0.
2. *HMM ghost cleaning.* A ghost is a stretch of a track that follows background noise after the cell is lost. The
   background model is calibrated on walks that chase noise peaks in empty parts of the channel; the cell model is a
   Gaussian mixture refined by EM; a two-state hidden Markov model (Viterbi) labels each window of a track
   (`ghost_cluster.py`, mode `bg_visual_hmm`). Ghost runs at the head or tail of a track are cut. A ghost run in the
   middle is cut only when the evidence is strong or the parts before and after do not fit the cell's own speed.
   Sparse points next to a cut are trimmed too, but an end that recovers into confident matches is kept.
3. *Seeded reverse tracking.* From the first point of every track, the same tracking loop runs backwards in time
   (`reverse_copy.py`). The tracks found in pass 1 take part as read-only competitors, so the reverse walk cannot take
   their points. Points found before the track's start are added; attaching stops once more than 6 frames pass
   without a free point. When a reverse walk reaches the end of another track, that pair becomes a join candidate.
   Reverse points are cleaned of ghosts with the same model, and the extended heads are checked again.
4. *Contact identity check.* For each contact between two tracks, clean velocities before and after the contact decide
   whether the two identities were swapped (`episode_swap.py`).
5. *Output filter.* Tracks with fewer than 5 observed points, or less than 25 % observed points, are dropped. From here
   on only observed points are kept; gaps are never filled by interpolation.
6. *Layer 1: soft stitching* (`mainline_stitch.py`, `stitching.py`). Reverse joins are kept only if the jump fits the
   cells' own recent speed. All other track ends and starts are then paired globally (Hungarian assignment) with
   continuous costs in units of L instead of hard pixel gates, with wall-aware motion prediction. When two pairings are
   almost equally good, the strong mode (V7) keeps the globally best one; the strict mode rejects it.
7. *Layer 2: dim-cell bridging* (`offline_dim_rescue.py`). A dim-cell model is fitted on this video's own confirmed dim
   frames against background patches. Each remaining gap is walked from both ends; a bridge is kept when both walks
   lock onto the same cell and pass speed and wall checks. Bridge points are observed positions (`match_stage` =
   `offline_dim_bridge`). The V7 run does not start new tracks for leftover dim cells in empty areas (that stage is
   on in `r5_final_strong`).

## Setup

Python 3.12 with numpy, opencv-python-headless, pandas, scipy, scikit-image and scikit-learn. The pinned versions are
in [`../requirements.txt`](../requirements.txt).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
python -m pip install -r ../requirements.txt
```

Run every command below from inside `paramecium_tracker_v7/`.

## Quick run on the sample pack

The sample pack `sample_150_frames.zip` (the first 150 frames) is an asset of the `v1.0.0` GitHub release of this
repository. Download it into `paramecium_tracker_v7/` (from the release page, or with the GitHub CLI as below) and
unpack it into `data/`:

```bash
gh release download v1.0.0 -p sample_150_frames.zip
python -c "import zipfile; zipfile.ZipFile('sample_150_frames.zip').extractall('data')"
```

This creates `data/frames/chunk_only/160_degrees_WithSC0.jpg ... 149.jpg` (background-subtracted frames) and
`data/raw_frames/160_degrees_WithSC/` (raw frames, already cropped to the channel). The masks in
`data/frames/chunk_only/_roi_cropped/` are already in git. Then run:

```bash
python win_entry.py v7
```

This takes about a minute on a laptop CPU (65 s on ours). The results are in `runs/v7/` (see [Outputs](#outputs)), plus one summary
row in `runs/comparison.csv`. To see the tracks drawn on the frames:

```bash
python ../tools/render_tracks.py runs/v7/all_track_points.csv data/frames/chunk_only runs/v7/tracks.mp4 --gif runs/v7/tracks.gif
```

`win_entry.py` needs a variant name; without one it prints a usage line and stops.

## Full run

The full input frames (3.6 GB) are not in git and not public; they are available from the authors on request. Either
place them so that `data/frames/chunk_only/` holds the 2,067 background-subtracted frames and
`data/raw_frames/160_degrees_WithSC/` the raw frames, or point the tracker at other folders:

```bash
TRACK_FRAMES=/path/to/chunk_only TRACK_RAW_FRAMES=/path/to/160_degrees_WithSC python win_entry.py v7
# PowerShell: $env:TRACK_FRAMES = "D:\frames\chunk_only"; $env:TRACK_RAW_FRAMES = "D:\frames\160_degrees_WithSC"; python win_entry.py v7
```

Rules for the input folders:

- Frame files are named `<prefix><number>.jpg` (`160_degrees_WithSC0.jpg`, ...). The number in the name is the frame
  number and is sorted as an integer. One prefix per folder; frames must be contiguous.
- The masks are read from `<TRACK_FRAMES>/_roi_cropped/` (`roi_mask.png`, `wall_mask.png`, `roi_crop.json`). If
  `TRACK_FRAMES` points elsewhere, copy `data/frames/chunk_only/_roi_cropped/` into that folder.
- Raw frames may be full camera frames (they are cropped with `roi_crop.json`) or already cropped to 5845 x 647. V7
  needs them (dipole search); the run stops if no raw frame folder is found.

A full run takes roughly 1.5 hours on a laptop CPU. Most of it is the online pass and the reverse pass: 2,571.9 s and
2,535.8 s in the archived `r5_v4` run on a Ryzen 9 8940HX. To run only a window, set `START_FRAME` and `N_FRAMES`
(output frame numbers then start at 0 at `START_FRAME`):

```bash
START_FRAME=500 N_FRAMES=300 python win_entry.py v7
```

`win_entry.py` is the entry point on every platform. It runs `run_experiments.py` under a guarded main module, so
worker processes started with `spawn` (Windows) do not re-run the experiment. Several variants can be given in one call
(`python win_entry.py v7 r5_final`); variants with the same online settings share one online pass.

## Variants

`run_experiments.py` defines every variant as a Python dict near the top of the file (`VARIANTS`). It also keeps
hundreds of historical experiment variants from the development rounds, so earlier results can be rerun; most of them
are not needed. The ones that matter:

| Variant | What it runs |
|---|---|
| `v7` | **V7 as reported.** `r5_final_strong` with the residual dim-track stage off (`track_residual=False`). This is how the reported V7 run and the NUDT V7 run were configured. |
| `r5_final_strong` | Integrated final entry: online settings of `r5_v4` plus the full offline chain, strong stitching and strong dim bridging, residual dim tracks on. |
| `r5_final` | Same chain in strict identity mode: near-tie pairings are rejected in stitching and dim bridging. Residual dim tracks on. |
| `r5_v4` | The online + reverse run that the archived V7 scripts start from (see [`archived_v7_run_scripts/`](archived_v7_run_scripts/README.md)). |
| `v5` | Alias of `t2_final` (V5), for comparison inside this code base. |

V4 and V6 are run from [`../paramecium_tracker_v4_to_v6/`](../paramecium_tracker_v4_to_v6/) (aliases `v4`, `v5`, `v6`).

For the variant `v7`, `win_entry.py` sets `RECORD_SHAPE=1`, `PATCH_SCALE_FREE=1` and
`SCENE_SCALE_JSON=data/scene_scale.json` unless they are already set. It does this only when `v7` is one of the
arguments; it then applies to every variant in that call. To run `r5_final_strong` or `r5_final` with the same online
settings, set these three variables yourself. `data/scene_scale.json` holds the scales measured in the `r5_v4` run
(L = 6.245 px).

## Environment variables

All variables are optional. "On" means the value `1`.

| Variable | Default | Effect |
|---|---|---|
| `TRACK_FRAMES` | `data/frames/chunk_only` | Folder of background-subtracted frames; must contain `_roi_cropped/`. |
| `TRACK_RAW_FRAMES` | `data/raw_frames/160_degrees_WithSC` if it exists | Folder of raw frames. |
| `RUNS_DIR` | `runs` | Output root. A relative path is taken from the tracker folder. |
| `START_FRAME` | `0` | First frame of the window. Output frame numbers are relative to it. |
| `N_FRAMES` | all frames from `START_FRAME` | Number of frames to track. |
| `RECORD_SHAPE` | off (on for `v7`) | Adds `aspect_ratio`, `orientation` and `blob_source` to every point. |
| `PATCH_SCALE_FREE` | off (on for `v7`) | Sizes the appearance-patch windows in body lengths L (read from `SCENE_SCALE_JSON`) and replaces the fixed elongation gates with a continuous weight. |
| `SCENE_SCALE_JSON` | unset (`data/scene_scale.json` for `v7`) | A `scene_scale.json` file. Required when `PATCH_SCALE_FREE` is on; also gives the body length for the physical wall-slide rule. |
| `FRAME_WORKERS` | `0` | If greater than 1, this many processes compute per-frame detection candidates ahead of the tracking loop. |
| `FRAME_WORKER_THREADS` | `1` | OpenCV threads per worker when workers are spawned (Windows). |
| `FRAME_CACHE_DIR` | unset | Disk cache of per-frame candidates, reused by later runs with the same detector settings and masks. |
| `FRAME_CACHE_VERIFY` | `0` | `N`: recompute every N-th cached frame and stop if it differs from the cache. |
| `FAST2` | off | Extra speed-ups that keep per-frame data in memory; the code comments state that results are unchanged. |
| `NOFAST` | off | Turns off the default exact speed-ups (used for timing). |
| `SAVE_ONLINE` | off | Writes `online_points.csv.gz`, `online_cfg.json` and `frame_evidence.pkl` (needed by `LOAD_ONLINE` and the archived layer-1 script). |
| `LOAD_ONLINE` | unset | Folder of a run saved with `SAVE_ONLINE`: skip the online pass and rerun only the offline stages. Stops if the saved online settings differ. |
| `ONLINE_ONLY` | off | Stop after the online pass and its logs; no offline stages and no `comparison.csv`. |
| `TRACE` | off | Writes `replay/` with per-frame track states, candidate pairs and blobs. |
| `SAVE_PRESTITCH` | off | Writes `prestitch_points.csv.gz`, the exact input of the final stitch. |
| `SAVE_PRE_EP` | off | Writes `pre_episode_points.csv.gz`, the points before the contact identity check. |
| `SR_WORKERS` | `1` | Processes for the per-seed reverse walk of older variants; not used by `v7`. |
| `GHOST_ORIENT` | off | Used only by the historical `t1b_cluster*` variants. |
| `BK_NOOP`, `BK_NOSPEED`, `LV_NOOVR` | off | Diagnostics for historical backtracking and lock-check code paths. |

## Outputs

Each variant writes to `runs/<variant>/` (or `<RUNS_DIR>/<variant>/`). A rerun overwrites the files it writes but does
not delete older files. The main files of a `v7` run:

| File | Content |
|---|---|
| `all_track_points.csv` | The result: one row per observed point, sorted by frame then track. Columns: `frame`, `track_id`, `x`, `y` (pixels in the 5845 x 647 frame), `local_detection_area`, `local_detection_median_intensity`, `match_stage` (how the point was found, for example `mutual_match`, `dynamic_continuation`, `dipole_continuation`, `pos_split`, `reverse_track`, `offline_dim_bridge`), `match_cost`, `point_type` (always `local_detection` in V7), `original_track_id` (id before the final stitch), `online_track_id` (id given by the online pass), and with `RECORD_SHAPE` also `aspect_ratio`, `orientation`, `blob_source`. For dim-bridge points both id columns hold the bridged track's id. |
| `track_statistics.csv` | One row per track: `track_id`, `points`, `start_frame`, `end_frame`, `duration_frames`, `coverage_pct` (observed points as a percentage of all frames). Sorted by `points`, largest first. |
| `config_resolved.json` | Variant name, SHA-256 of `src/*.py` + `run_experiments.py`, start frame, frame count, and every resolved setting. |
| `scene_scale.json` | Scales measured from confident matches: `A0` (median area), `L` (body length), `B0` (median brightness), `v0` and `v0_p95` (median and 95th-percentile step in px/frame), sample counts. |
| `ghost_segments.csv` | Ghost cuts (forward pass, plus those found after the reverse pass): `track_id`, `segment_track_id`, `trim_start`, `ghost_start`, `ghost_end`, `removed_points`, `remainder_track_id`, `rule`. |
| `post_reverse_ghost_segments.csv` | Ghost cuts made on the heads added by the reverse pass. |
| `ghost_windows.csv.gz`, `ghost_model.json` | Per-window ghost scores and a summary of the fitted ghost model. |
| `reverse_points.csv.gz` | All points of the reverse pass, in forward frame numbers. |
| `reverse_seeds.csv` | One row per track start: `track_id`, `seed_frame`, `found` (points added), `new_start`, `stop` (`joined` or `forward_tracker`). |
| `reverse_met_tracks.csv`, `reverse_copy_encounters.csv` | Which other tracks each reverse walk reached, and where. |
| `reverse_endpoint_joins.csv`, `reverse_join_rejected.csv` | Reverse joins kept as forced links, and those rejected by the own-speed check. |
| `stitch_links.csv` | Accepted stitch links: `source_track_id`, `target_track_id`, `source_end_frame`, `target_start_frame`, `gap_frames`, `distance`, `used_stationary`, `radius`, `cost`, `mode` (for example `reverse_join`, `open`, `wall_tangent`, `perimeter`, `flex_overlap`), `joint_margin` and `is_ambiguous_swap` (the near-tie check), and `forced` when reverse joins were applied. |
| `stitch_candidates.csv` | Every scored stitch candidate. |
| `offline_dim_bridges.csv` | One row per dim-cell bridge (source and target track, gap, number of hits, score). |
| `episode_log.csv` | Contact identity checks and whether the identities were swapped. |
| `overlap_split_log.csv`, `split_log.csv`, `canny_merge_log.csv` | Online logs of contact splits, recursive splits and Canny seam tests. |
| `backtrack_*.csv`, `seed_start_claims.csv`, `weak_trials.csv`, `coast_log.csv`, `fast_reacquire_log.csv`, `dipole_continuation_log.csv`, `mutual_frame_diagnostics.csv`, `var_contact_*.csv` | Further online and offline logs, for debugging. |

`r5_final` and `r5_final_strong` also write `offline_residual_dim_tracks.csv.gz` (dim tracks started in empty areas).

`<RUNS_DIR>/comparison.csv` has one summary row per variant: track counts, tracks covering at least 60 / 80 / 90 % of
the video (by observed points; the `_span` columns count by first-to-last frame), mean and median span, jumps faster
than 25 px/frame, per-stage counters (ghost cuts, reverse joins, stitch links, dim bridges) and `tracking_seconds` (the
online pass). Rows of other variants already in the file are kept.

## Folder map

| Path | Purpose |
|---|---|
| `win_entry.py` | Entry point: `python win_entry.py <variant> [<variant> ...]`. |
| `run_experiments.py` | Variant definitions and the pipeline driver: online pass, offline stages, exports. |
| `src/` | Tracker modules (see below). |
| `test_*.py` | Unit tests (see below). |
| `data/detection_ui_config.json` | Detector settings; only the `detector` block is read. |
| `data/scene_scale.json` | Body length and speed scale used by `PATCH_SCALE_FREE` for `v7`. |
| `data/frames/chunk_only/_roi_cropped/` | Channel mask (`roi_mask.png`), wall band (`wall_mask.png`), crop of the raw frame (`roi_crop.json`), mask polygons (`roi_regions.json`). |
| `data/frames/chunk_only/`, `data/raw_frames/160_degrees_WithSC/` | Input frames (not in git: the sample pack or the full frames). |
| `archived_v7_run_scripts/` | The offline scripts that produced the reported V7 numbers. |

## Module map (`src/`)

Grouped by pipeline stage. "Not used by V7" means the code is reached only by other variants or is switched off in V7.

**Detection**

| File | Role | Step |
|---|---|---|
| `detection_library.py` | Threshold, median cleanup, size classes and shape filters; marks large blobs that need a split. | Online, every frame |
| `recursive_split.py` | Recursive median split of a raw component into cell-sized pieces, with merge-back of one cell cut in two. | Online, detection |
| `median_split_dyn.py` | Otsu split of a merged blob inside its own body region. | Online, detection |
| `canny_split.py` | Tests whether a blob is two touching cells from interior Canny edges and a brightness dip. | Online, detection |
| `seed_local_detection_v70.py` | Turns detector output into blob objects and keeps blobs inside the channel or wall band. | Online, detection |
| `overlap_mask_match_v70.py` | Blob data class (`MaskBlob`), mask orientation, overlap-gated appearance matching helpers. | Online, shared |
| `roi_wall_acceptance_v59.py` | Accepts a point inside the channel mask or the wall band. | Online, detection |
| `unified_local_detection_plan_v59.py` | Fixed-grid local tiles and a per-frame scan ledger. | Online, detection |

**Online association**

| File | Role | Step |
|---|---|---|
| `tracker_core.py` | The online tracker: `TrackerConfig` (all online switches), the frame loop `run_tracking`, local searches, contact handling, event replay, new tracks, `export_tables`. | Online |
| `run_accurate_tracking_160_withsc.py` | The original tracker; supplies the per-track mechanics (prediction, wall-tangent motion, point records). | Online |
| `mutual_matcher.py` | Mutual-best matching with the six-cue similarity. | Online, matching |
| `dipole_continuation.py` | Local re-detection of an isolated, unmatched track from frame-difference dipoles in the raw frames. | Online, local search |
| `dipole_tracking.py` | The V2 dipole detector, reused by `dipole_continuation.py`. | Online, local search |
| `seed_probation.py` | Trial period for weak blobs (`WeakTrials`): they stay claimable until consecutive measurements confirm them. Off in V7 (`weak_trial_frames=0`). | Online, new tracks |
| `copy_context.py` | Context variables that scope the saved frame evidence to the current pass. | Online / reverse |

**Splitting and contacts**

| File | Role | Step |
|---|---|---|
| `overlap_split.py` | Splits a blob shared by two or more tracks at their positions (Gaussian mixture + joint template fit, brightness count). | Online, contacts |
| `split_prototype.py` | Merged-blob cutting methods; its Gaussian-mixture method is used by `overlap_split.py`. | Online, contacts |
| `merge_freeze.py` | Freezes track state while cells share a merged blob. Not used by V7 (switched off). | Online, contacts |
| `episode_swap.py` | Decides identities across a contact from clean velocities before and after it. | Offline, after reverse |

**Event replay**

| File | Role | Step |
|---|---|---|
| `event_recovery.py` | Read-only trial histories for a broken track; commits a trial only when accepted. | Online |
| `quiz_state.py` | Injects a saved pre-event track state into `run_tracking` to recheck one event quickly. Not imported by `run_experiments.py` or the tests. | Development tool |

**Ghost cleaning**

| File | Role | Step |
|---|---|---|
| `ghost_cluster.py` | Ghost model and cutting: two-class EM + two-state HMM (`bg_visual_hmm`, used by V7) or the older one-class density. | Offline |
| `ghost_trim.py` | Older rule-based ghost trimming (not used by V7); its `ContactEvidence` (contact log reader) is used by V7. | Offline |

**Reverse tracking**

| File | Role | Step |
|---|---|---|
| `reverse_copy.py` | Seeded reverse pass through the normal tracking loop with read-only forward tracks; `attach` adds reverse points and returns the join tables. | Offline |
| `signal_identity.py` | Normalised cross-correlation of raw image windows, used by `reverse_copy.py`. | Offline |
| `seed_reverse.py` | Older per-seed reverse walks; V7 uses only its `tau_to_forward` frame mapping. | Offline |
| `reverse_extend.py` | Older whole-video reverse extension; V7 uses only its `ReverseConfig`. | Offline |
| `backward_seed.py`, `forward_search.py` | Older local searches backwards from track starts and forwards from track ends. Not used by V7. | Offline |

**Stitching**

| File | Role | Step |
|---|---|---|
| `stitching.py` | Gap closing: fragment ends, candidate links, wall model (`WallModel`), soft costs, Hungarian assignment with the swap-margin check (strict / strong). | Offline, layer 1 |
| `mainline_stitch.py` | `stitch_confirmed`: gates reverse joins by own speed and runs the stitch on observed-only points. | Offline, layer 1 |

**Dim-cell bridging**

| File | Role | Step |
|---|---|---|
| `offline_dim_rescue.py` | Self-calibrated dim-cell model; bidirectional gap bridging; residual dim tracks in empty areas (off in V7). | Offline, layer 2 |

**Output repairs (switch `raw_output_review`, off by default, not used by V7)**

| File | Role |
|---|---|
| `candidate_output.py` | Runs the repairs below in order on an observed-only table. |
| `raw_candidate.py`, `raw_spots.py` | Appearance patches, fast-link review, and local bright-peak search in raw frames. |
| `weak_event.py`, `crossing_repair.py`, `sparse_tail.py`, `contact_neighbour.py`, `strict_ride.py` | Weak-peak recovery after contacts, joint re-assignment at crossings, sparse-tail replacement, neighbour check after separation, frame-by-frame co-ride confirmation. |

**Metrics and utilities**

| File | Role |
|---|---|
| `metrics.py` | Summary indicators without ground truth (spans, coverage, jumps, jump attribution to stitch links). |
| `scene_scale.py` | Estimates `A0`, `L`, `B0`, `v0` from confident matches. |
| `kinematics.py` | Own-speed plausibility test used by ghost cleaning, reverse joins, stitching and metrics. |
| `frame_index.py` | Finds frame files by the integer in their name. |
| `duplicate_ride.py` | `raw_frame_reader` (reads and crops raw frames); duplicate co-ride pruning (off in V7). |

## Tests

```bash
python -m unittest discover -s . -p "test_*.py"
```

125 tests. They use synthetic data only, so they pass without the frames.

| File | Tests | Scope |
|---|---|---|
| `test_candidate_repairs.py` | 8 | Event ordering, seed ownership and retry rules of event replay; `stitch_confirmed` without reverse evidence. |
| `test_dim_probation.py` | 1 | A dim track on probation never steals from or blocks an established track. |
| `test_event_recovery.py` | 18 | Trial histories in `EventRecovery`: conflicts, refused and accepted trials, seed rejoin, retry limits. |
| `test_no_interpolation.py` | 3 | With gap filling off, missing frames stay empty in local search, reverse extension and joins. |
| `test_r5_contact_fixes.py` | 4 | Shared-blob backtracking on the raw component, several sharers, protected split children, physical wall slide. |
| `test_r5_contact_pair.py` | 3 | Which blob owners are protected during backtracking. |
| `test_r5_flux_count.py` | 4 | Choosing how many tracks a merged blob holds from summed brightness. |
| `test_r5_ghost_bg_hmm.py` | 4 | The HMM ghost model keeps bright, dim and still cells, cuts noise tails, handles mid-track ghosts, maps reverse frames. |
| `test_r5_hardgates_v5.py` | 5 | Dimensionless replacements of hard gates (backward motion, wall slide in stitching, speed-scaled radius, shared-blob owner). |
| `test_r5_layer1_general.py` | 8 | Online contact fixes: persistent clean templates, spatial brightness subsets, shared-blob checks, safe rollback. |
| `test_r5_layer2_general.py` | 5 | Damped waiting inside merged blobs, reverse-attach gap limit, midpoint velocity and corner fallback in stitching. |
| `test_r5_others.py` | 4 | Ghost features at contact frames, difference-image brightness helper, reverse-walk gate default. |
| `test_r5_soft_v6.py` | 11 | Ghost end trimming, soft stitching (strict vs strong), strong mid-track ghost cuts, contact subset choice, residual dim tracks. |
| `test_seed_probation.py` | 8 | Claims on new track starts and the trial period of weak tracks. |
| `test_strict_ride.py` | 4 | Co-ride confirmation boundaries (8 vs 9 frames, gaps, separation). |
| `test_t0_harness.py` | 6 | Frame ordering and missing-frame errors, jump attribution, scene scale. |
| `test_t1_modules.py` | 7 | Ghost-run hysteresis and cutting, wall geometry around obstacles, own-speed kinematics. |
| `test_t2_modules.py` | 9 | Cache equality check, reverse own-speed gate, reverse attach tables, orientation term. |
| `test_t_pipeline_fixes.py` | 7 | Duplicate co-ride trimming, static-fibre removal, variance-cut guards, rejection of bad new-track starts. |
| `test_y_dipole_and_absvar.py` | 6 | Variance-based ghost cut, three-track contact subsets, adaptive dipole search, backward-jump veto, stitch normalisation. |

## Related folders

| Folder | Content |
|---|---|
| [`archived_v7_run_scripts/`](archived_v7_run_scripts/README.md) | The offline scripts and run order that produced the reported V7 numbers. |
| [`../paramecium_tracker_v4_to_v6/`](../paramecium_tracker_v4_to_v6/) | V4, V5 and V6 (`python win_entry.py v4` / `v5` / `v6`). |
| [`../results/version_metrics/`](../results/version_metrics/) | Metrics of all versions; V7 in `metrics_v7.md`. |
| [`../results/v7_provenance/`](../results/v7_provenance/) | Configuration and stage tables of the archived V7 run. |
| [`../new_modality_benchmark/`](../new_modality_benchmark/) | V7 and V5 on the NUDT-MIRSDT infrared small-target set (`code_v7/` is this code plus a port mode). |
| [`../tools/`](../tools/) | `render_tracks.py` (draw a run as MP4 / GIF) and `make_sample_data.py` (build the sample pack). |
