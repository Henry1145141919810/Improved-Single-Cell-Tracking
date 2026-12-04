# paramecium_tracker_v4_to_v6

This folder holds the code for tracker versions **V4, V5 and V6**. It also holds the evaluation code (the human gold set and the scorer) and the ML-baseline code, which were used to compare all versions. The final tracker, V7, is in [`../paramecium_tracker_v7/`](../paramecium_tracker_v7/). V7 was built from this code base and writes the same output format.

The tracker is classical and needs no training labels. It follows about 80 dim paramecia in a background-subtracted microscope video of a microfluidic channel: 2,067 frames at 15 fps, cropped to a 5845 x 647 px strip. All three versions run the same online (frame-by-frame) tracking pass. They differ only in the offline steps that run after it.

- [The three versions](#the-three-versions)
- [Setup](#setup)
- [Input data](#input-data)
- [Running a version](#running-a-version)
- [Environment variables](#environment-variables)
- [Outputs](#outputs)
- [Pipeline and module map](#pipeline-and-module-map)
- [Scoring a run](#scoring-a-run)
- [design/analysis/](#designanalysis)
- [design/gold/](#designgold)
- [design/ml_baseline/](#designml_baseline)
- [tools/](#tools)
- [Tests](#tests)
- [Related folders](#related-folders)

## The three versions

| Version | Command | Internal variant | What it is |
|---|---|---|---|
| V4 | `python win_entry.py v4` | `rs69_fix_stitch` | Online tracker, then ghost trim, per-seed reverse tracking, a contact-episode identity check, real-observation-only output with duplicate-ride pruning, and a final stitch (wall-tangent and perimeter link modes). |
| V5 | `python win_entry.py v5` | `t2_final` | A modular rebuild of V4 with a regression harness. The stitching fixes are switches that are off by default; V5 turns on the ones listed below. The online pass is the same as V4's. |
| V6 | `python win_entry.py v6` | `t4_reversal` | V5 plus a direction check on wall and perimeter stitch joins. |

Switches that V5 turns on (in `StitchConfig` and `ReverseConfig`):

| Switch | Effect |
|---|---|
| `perim_true_dist=True` | Perimeter link distance = max(arc length along the wall, straight line). The arc alone collapses at island tips. |
| `crossing_check=True` | A link whose straight segment cuts into the island uses the geodesic distance inside the ROI. |
| `stay_side_k=3.0` | The "stayed put" link hypothesis is allowed only when the sideways displacement is at most 3 x max(L, v x sqrt(gap)). |
| `rev_gate="max"` | A forced reverse join is kept only if its displacement D over g frames passes the own-speed gate D <= 2.5 v g + 1.0 L, using the larger of the two end speeds v. L is the body scale (see `scene_scale.json` below). |
| `shared_tail_check=True` | When the reverse walk meets another track G before G's last frame, every later point of G must lie within 2 L of the walk. If not, no join is made there. |

The V6 direction check (`reversal_min_speed=2.0`, `reversal_repair=True`) works on wall and perimeter joins. It applies when both ends move at 2 px/frame or more, in nearly opposite directions (cosine < -0.8), and the target start is more than 10 px from the source end. According to the code comments, this is the most common way two cells that pass each other head-on in the narrow channel get joined by mistake (8 wrong and 1 right among such joins in the human gold set). The stitch is first solved as usual. Then only these joins are removed, and the freed ends are re-paired only among ends that are still free. A cell that turns around in place (small displacement) can still be joined.

![V5 and V6 at the same moment: V5 joins the two fragments into one track, V6 keeps them apart](../docs/media/v6_reversal_check.gif)

The aliases are the last lines of the variant list in `run_experiments.py`:

```python
VARIANTS["v4"] = VARIANTS["rs69_fix_stitch"]
VARIANTS["v5"] = VARIANTS["t2_final"]
VARIANTS["v6"] = VARIANTS["t4_reversal"]
```

The other names in that list are earlier experiments. Each one changes one thing relative to the variant it is built from. The comments next to them (many in Chinese) record what each round tried.

**Runtime:** about 20-25 minutes of CPU time per version on the full 2,067-frame video.

### Reported numbers

The table below is taken from [`../results/version_metrics/metrics_versions.md`](../results/version_metrics/metrics_versions.md). Those numbers were scored with `design/analysis/score_arms.py` (real points only, tracks with at least 6 points, gold tolerance 1.5 px).

| Metric | V4 | V5 | V6 |
|---|---|---|---|
| Tracks (>= 6 points) | 340 | 346 | 395 |
| Mean span (frames) | 558.3 | 549.0 | 476.1 |
| Tracks spanning >= 60 % of the video | 43 | 43 | 31 |
| Jumps > 25 px/frame | 116 | 113 | 113 |
| Gold: same cell kept together | 51/55 | 51/55 | 50/55 |
| Gold: different cells kept apart | 1/17 | 3/17 | 11/17 |
| Gold: identity balanced accuracy | 0.493 | 0.552 | 0.778 |

V6's rule was designed from errors in these same gold labels, so its 0.778 is an in-sample score.

## Setup

Python 3.12. The pinned packages are in [`../requirements.txt`](../requirements.txt): numpy, opencv-python-headless, pandas, scipy, scikit-image, scikit-learn and Pillow. The local [`requirements.txt`](requirements.txt) repeats them without Pillow.

```bash
cd paramecium_tracker_v4_to_v6
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r ../requirements.txt
python -m unittest discover -s . -p "test_*.py"     # 89 tests, no data needed
```

## Input data

| Path (default) | Content | In git |
|---|---|---|
| `data/frames/chunk_only/` | Background-subtracted frames, cropped to the 5845 x 647 channel strip. One file per frame. | no |
| `data/frames/chunk_only/_roi_cropped/roi_mask.png` | Channel ROI mask, 5845 x 647. | yes |
| `data/frames/chunk_only/_roi_cropped/wall_mask.png` | Wall mask (255 = wall). Used for the wall distance and the wall-tangent prediction, and to accept detections in the calibrated band at the ROI edge. | yes |
| `data/frames/chunk_only/_roi_cropped/roi_crop.json` | Position of the strip in the raw frame: the strip is `raw[1588:2235, 4:5849]`. | yes |
| `data/frames/chunk_only/_roi_cropped/roi_regions.json` | The add/subtract polygons the ROI mask was drawn from. Not read by the code. | yes |
| `data/raw_frames/160_degrees_WithSC/` | Raw frames before cleanup, either full size or already cropped to 5845 x 647. V4-V6 need them: dipole continuation, the raw-spot guard of the ghost trim and duplicate-ride pruning all read raw pixels. | no |
| `data/detection_ui_config.json` | Detector settings. Only the `"detector"` block is read. The other keys are left over from an interactive tool. | yes |

Frame files are matched by a pattern: one shared prefix, then an integer frame number, then `.jpg`, `.png`, `.tif` or `.bmp` (for example `160_degrees_WithSC0.jpg`). They are ordered by the number, not by the text. A missing number in the requested range is an error.

The frames are not stored in git. The full set is 3.6 GB; see the top-level README for how to get it. A 150-frame sample pack and the run records are GitHub Release assets of this repository. The sample pack unpacks into a tracker's `data/` folder as `frames/chunk_only/160_degrees_WithSC<i>.jpg` and `raw_frames/160_degrees_WithSC/160_degrees_WithSC<i>.jpg`, so after unzipping it into `paramecium_tracker_v4_to_v6/data/` the default paths work.

## Running a version

Run from this folder. The tracker finds its own `src/` and `data/` relative to the script, so the current directory only matters for relative paths you pass in environment variables.

```bash
python win_entry.py v5                 # one version, all frames found in the frame folder
python win_entry.py v4 v5 v6           # several versions in one call
N_FRAMES=300 python win_entry.py v6    # first 300 frames only
START_FRAME=1000 N_FRAMES=300 python win_entry.py v6
TRACK_FRAMES=/data/chunk_only TRACK_RAW_FRAMES=/data/raw python win_entry.py v5
```

The same in PowerShell (an `$env:` variable stays set for the rest of the session; clear it with `Remove-Item Env:N_FRAMES`):

```powershell
$env:N_FRAMES = "300"; python win_entry.py v6
```

- **Why `win_entry.py`:** `run_experiments.py` has no `if __name__ == "__main__":` guard. On Windows, multiprocessing starts workers with spawn, which re-imports the main module. `win_entry.py` is a guarded main module that runs `run_experiments.py` under another module name. Use it on every operating system.
- **Several versions in one call:** the online tracking result is cached in memory by its configuration. V4, V5 and V6 use the same online configuration, so `python win_entry.py v4 v5 v6` runs the online pass once and then runs the offline stages for each version.
- **Variant names:** the output folder is named after the name you pass. `v5` writes `runs/v5/`. `t2_final` writes `runs/t2_final/` with the same configuration. Without a name, `win_entry.py` prints a usage line and stops.
- **Log:** progress is printed to the console. Save it with, for example, `python win_entry.py v5 2>&1 | tee v5_log.txt`.
- **Windows paths:** the tracker reads frames with `cv2.imread`, which on Windows cannot open paths that contain non-ASCII characters. Keep the frame folder on an ASCII path. If the frames are on the current drive, the script tries a relative path instead.

## Environment variables

Inputs, window and outputs:

| Variable | Default | Meaning |
|---|---|---|
| `TRACK_FRAMES` | `data/frames/chunk_only` | Folder of background-subtracted frames. It must contain `_roi_cropped/` with `roi_mask.png`, `wall_mask.png` and `roi_crop.json`. |
| `TRACK_RAW_FRAMES` | `data/raw_frames/160_degrees_WithSC` | Folder of raw frames. If it is unset and the default folder is missing, the run stops with an error. |
| `RUNS_DIR` | `runs` | Output root, relative to this folder (an absolute path also works). It must not be inside `baseline/`. |
| `N_FRAMES` | all frames from `START_FRAME` | Number of frames to track. |
| `START_FRAME` | `0` | First frame to track. Frame numbers in the outputs are relative to it. |

Speed options. The code comments for `FAST2`, `FRAME_WORKERS` and `FRAME_CACHE_DIR` state that they do not change the results.

| Variable | Default | Meaning |
|---|---|---|
| `FRAME_WORKERS` | off | N > 1: N processes compute the per-frame detections ahead of the tracker. |
| `FRAME_WORKER_THREADS` | `1` | OpenCV threads per worker process (spawned workers only). |
| `SR_WORKERS` | `1` | Processes for the per-seed reverse tracking. |
| `FAST2` | off | `1`: keeps the per-frame candidates of the online pass in memory, so the seed reverse pass reuses them instead of recomputing them. |
| `FRAME_CACHE_DIR` | unset | Disk cache of the per-frame candidates, shared across runs. `FRAME_CACHE_VERIFY=N` recomputes every N-th cached frame and compares it with the cache. |
| `NOFAST` | off | `1`: turns the built-in speed-ups off (used to time the old code path). |

Developer options:

| Variable | Meaning |
|---|---|
| `SAVE_ONLINE=1` | Also write `online_points.csv.gz` and `online_cfg.json`: the online points before ghost trim, reverse tracking and stitching. |
| `LOAD_ONLINE=<run folder>` | Skip the online pass and read the online points and logs from a folder saved with `SAVE_ONLINE=1`. The run stops if that folder was tracked with a different online configuration. The released V6 record was made this way. |
| `ONLINE_ONLY=1` | Stop after the online pass and its logs. No offline stages, no `comparison.csv`. |
| `SAVE_PRESTITCH=1` | Also write `prestitch_points.csv.gz`, the exact input of the final stitch. Needed for an exact `design/analysis/stitch_replay.py`. |
| `SAVE_PRE_EP=1` | Also write `pre_episode_points.csv.gz`, the points before the contact-episode check. |
| `TRACE=1` | Write a `replay/` subfolder with per-frame blobs, track states and candidate pairs. |
| `BK_NOSPEED`, `BK_NOOP`, `LV_NOOVR` | Diagnostics of the backtracking code. Leave them unset. |

## Outputs

Each run writes to `runs/<variant>/` (or `$RUNS_DIR/<variant>/`). The two main tables have the same format as V7's.

**`all_track_points.csv`** has one row per observed cell position. V4-V6 output real observations only, so every row has `point_type = local_detection` and a track has no row in frames where it was not seen.

| Column | Meaning |
|---|---|
| `frame` | Frame number, 0-based, relative to `START_FRAME`. |
| `track_id` | Final track id after stitching. |
| `x`, `y` | Position in pixels in the 5845 x 647 strip (x along the channel). |
| `local_detection_area` | Area of the detected blob, px. |
| `local_detection_median_intensity` | Median brightness of the blob. |
| `match_stage` | How the point was found, for example `mutual_match`, `dynamic_continuation`, `pos_split` (child of a split overlap blob), `reverse_track`, `dipole_continuation`, `new_free_seed`, `dim_seed`. |
| `match_cost` | Matching cost of the point. |
| `point_type` | Always `local_detection` in V4-V6. |
| `original_track_id` | Track id before the final stitch (the fragment id). |
| `online_track_id` | Track id given by the online pass, kept through trimming and stitching. |

**`track_statistics.csv`** has one row per track: `track_id`, `points`, `start_frame`, `end_frame`, `duration_frames`, `coverage_pct` (points / total frames x 100).

**`runs/comparison.csv`** (in the output root) has one summary row per variant: track counts, span and coverage counts, jumps > 25 px/frame, own-speed jumps (inside tracks and at stitch links), stage counters, scene scales and online tracking time. A new run replaces only the rows of the variants it ran.

Other files in the run folder:

| File | Content |
|---|---|
| `config_resolved.json` | Variant name, SHA-256 of `src/*.py` and `run_experiments.py`, frame window, and the full resolved configuration. |
| `scene_scale.json` | Scales measured on the video's confident matches (`mutual_match`, cost <= 0.15): `A0` median area, `L` = sqrt(A0) body scale, `B0` median brightness, `v0` median speed (px/frame), `v0_p95`. |
| `ghost_segments.csv` | Ghost-trim cuts: `track_id`, `segment_track_id`, `trim_start`, `ghost_start`, `ghost_end`, `removed_points`, `remainder_track_id`, `rule`. |
| `var_contact_forward.csv`, `var_contact_reverse.csv` | Windows the variance ghost rule flagged but did not cut, because they overlap a logged two-track contact. |
| `seed_reverse_log.csv`, `reverse_points.csv.gz` | Per-seed reverse walks and their points (in forward time). |
| `reverse_seeds.csv`, `reverse_met_tracks.csv` | Per forward track: points found backwards, new start, and stop reason (`joined`, `joined_shared`, `followed_other_track`, `speed_jump`, `claimed`, ...); tracks met by the reverse walks. |
| `episode_log.csv` | Contact episodes checked by `episode_swap` and whether the two tracks were swapped. |
| `duplicate_ride_log.csv` | Stretches where two tracks rode on one cell and the points that were removed. |
| `stitch_links.csv`, `stitch_candidates.csv` | Links made by the final stitch (`mode`: `wall_tangent`, `perimeter`, `reverse_join`, `flex_overlap`, `open`) and all candidates considered. |
| `reverse_endpoint_joins.csv` | Confirmed reverse joins passed to the stitch as forced links. |
| `reverse_join_rejected.csv` | V5, V6: reverse joins removed by the own-speed gate. |
| `reversal_dropped_links.csv` | V6: links removed by the direction check. |
| `overlap_split_log.csv`, `split_log.csv`, `backtrack_*.csv`, `dipole_continuation_log.csv`, `coast_log.csv`, `fast_reacquire_log.csv`, `seed_start_claims.csv`, ... | Logs of the online pass, written when the pass produced them. |

To look at a run, [`../tools/render_tracks.py`](../tools/render_tracks.py) draws `all_track_points.csv` over the frames and saves an MP4 or GIF.

## Pipeline and module map

V4-V6 run these stages in order (see the loop at the end of `run_experiments.py`):

1. **Online forward pass** (`tracker_core.run_tracking`). For every frame it detects blobs on the 2x-enhanced frame and splits merged blobs. It matches tracks to blobs by a mutual-best vote, follows dim cells with a local dynamic threshold, and re-detects isolated misses from a frame-difference dipole. It also seeds new tracks and backtracks around conflicts.
2. **Ghost trim** (`ghost_trim`). Cuts stretches where a track sits on noise or on a still, dim speck. The rest of the track gets a new id.
3. **Per-seed reverse tracking** (`seed_reverse`). Tracks backwards from every track start. The reverse tracks are ghost-trimmed too. Then `reverse_extend` decides how far each track is extended backwards and which earlier fragment it joins.
4. **Contact-episode identity check** (`episode_swap`). Decides which cell is which after two cells touch, from their clean velocities before and after the contact.
5. **Real-only output.** Predicted and interpolated positions are dropped. `duplicate_ride` removes long stretches where two tracks sit on one cell.
6. **Final stitch** (`mainline_stitch`, then `stitching`). Confirmed reverse joins, then gap closing by Hungarian assignment. The V5 and V6 switches act here.
7. **Export** (`tracker_core.export_tables`) and label-free summaries (`metrics`, `scene_scale`).

Top-level files:

| File | Role |
|---|---|
| `win_entry.py` | Entry point (see [Running a version](#running-a-version)). |
| `run_experiments.py` | Variant table (`VARIANTS`) and the run loop. Note that its module docstring describes the first experiments, not the current versions. |
| `requirements.txt` | Pinned dependencies. |
| `data/` | ROI masks and detector settings (see [Input data](#input-data)). |

`src/` modules, grouped by stage. "Not used by V4-V6" means the module serves other variants in the list or a tool.

| Stage | Module | Role |
|---|---|---|
| Frames and geometry | `frame_index.py` | Finds numbered frame files: integer order, one name prefix, error on a missing frame. |
| Frames and geometry | `roi_wall_acceptance_v59.py` | Accepts a detection inside the ROI mask or the calibrated wall band. |
| Frames and geometry | `unified_local_detection_plan_v59.py` | Fixed grid tiles with a halo for local detection, and a per-frame ledger allowing one special raw scan per track. |
| Frames and geometry | `seed_local_detection_v70.py` | Converts detector output to `MaskBlob` objects and keeps the blobs inside the ROI. |
| Frames and geometry | `scene_scale.py` | Video-level scales (A0, L, B0, v0) from confident matches. |
| Frames and geometry | `kinematics.py` | Own-speed plausibility (D <= 2.5 v g + 1.0 L) and end speeds, shared by the stitch gates and the jump metrics. |
| Detection and splitting | `detection_library.py` | The detector: threshold, median cleanup, size classes, shape filters. |
| Detection and splitting | `recursive_split.py` | Repeats the median cleanup on one raw component to find every cell-sized piece, and puts a single cell cut in two back together. |
| Detection and splitting | `median_split_dyn.py` | Otsu split of a merged blob, limited to the blob's own body. |
| Detection and splitting | `canny_split.py` | Two-cell test with interior Canny edges and a brightness valley. V4-V6 use only its blob-mask helper (through `median_split_dyn`). |
| Detection and splitting | `overlap_split.py` | Overlap blobs that hold two or more tracked cells: flags them by raw area, assigns the tracks whose predictions lie on them, and places each cell by a Gaussian mixture plus a joint template fit. |
| Detection and splitting | `split_prototype.py` | Methods for cutting a merged blob with a known cell count. `overlap_split` uses its Gaussian-mixture method. |
| Detection and splitting | `overlap_mask_match_v70.py` | The `MaskBlob` data type, mask orientation, a mask-overlap gate and appearance matching. |
| Detection and splitting | `dipole_tracking.py` | Signed frame-difference dipole detection, carried over from V2. Only `detect_dipoles` is used here. |
| Online tracking | `tracker_core.py` | The online tracker: `TrackerConfig` (every online switch), per-frame candidates, matching, dynamic continuation, seeding, backtracking, and `export_tables`. |
| Online tracking | `run_accurate_tracking_160_withsc.py` | The original tracker. Supplies the per-track state and prediction (`AccurateTrack`), wall-tangent geometry and velocity swap. Its own `__main__` points to folders that are not in this repository. |
| Online tracking | `mutual_matcher.py` | Mutual-best matching: tracks vote for blobs and blobs vote for tracks, and a pair is kept only when both agree. |
| Online tracking | `event_recovery.py` | Read-only per-track trials used to backtrack around a break or conflict. |
| Online tracking | `dipole_continuation.py` | Local dipole re-detection for an isolated track that found no match. Uses an adaptive frame lag and a direction check. |
| Online tracking | `seed_probation.py` | Weak blobs kept as claimable observations until confirmed. Not active in V4-V6 (`weak_trial_frames=0`). |
| Online tracking | `merge_freeze.py` | Freezes track state while cells share a merged blob. Off in V4-V6. |
| Online tracking | `copy_context.py` | Context flags for the `reverse_copy` pass. Not used by V4-V6. |
| Offline stages | `ghost_trim.py` | Ghost segments (rule layers, including the variance rule and the contact guard) and track renumbering. |
| Offline stages | `seed_reverse.py` | Per-seed reverse tracking with the same prediction, candidates and similarity as the forward pass. |
| Offline stages | `reverse_extend.py` | Rules for extending a track backwards and joining it to an earlier fragment (`ReverseConfig`). |
| Offline stages | `episode_swap.py` | Contact-episode identity check and track swap. |
| Offline stages | `duplicate_ride.py` | Removes duplicate tracks on one cell lasting more than 8 frames, using raw frames. Also holds `raw_frame_reader`. |
| Offline stages | `stitching.py` | Gap closing: candidates, costs, Hungarian assignment, wall modes, and the V5/V6 switches (`StitchConfig`). |
| Offline stages | `mainline_stitch.py` | Final stitch on the real-only table: confirmed reverse joins, their own-speed gate, then `stitching.stitch`. |
| Offline stages | `metrics.py` | Label-free summaries: track counts, spans, interior starts and ends, jumps, jump attribution to links. |
| Offline stages | `ghost_cluster.py` | Alternative ghost rule (one-class Gaussian-mixture density over window features). Not used by V4-V6. |
| Offline stages | `backward_seed.py` | Older backward search from each new seed with a local dynamic threshold. Not used by V4-V6. |
| Offline stages | `forward_search.py` | Mirror of `backward_seed` from each track end. Not used by V4-V6. |
| Offline stages | `reverse_copy.py` | Seeded reverse pass through the normal tracking loop (variant `t2b_copy`). Not used by V4-V6. |
| Offline stages | `signal_identity.py` | Cross-correlation of raw grayscale windows, used by `reverse_copy`. Not used by V4-V6. |
| Raw-image output review | `candidate_output.py` | Chain of raw-image repairs on the real-only table (switch `raw_output_review`). Not used by V4-V6. |
| Raw-image output review | `raw_candidate.py` | Joins fast breaks between adjacent frames, plus an appearance-patch helper. Not used by V4-V6. |
| Raw-image output review | `raw_spots.py` | Finds independent bright peaks in a local raw window. Not used by V4-V6. |
| Raw-image output review | `weak_event.py` | Recovers weak peaks after a contact ends, and re-checks variance cuts. Not used by V4-V6. |
| Raw-image output review | `crossing_repair.py` | At a crossing where both exits are observed, compares the two possible assignments together. Not used by V4-V6. |
| Raw-image output review | `sparse_tail.py` | Replaces a sparse split tail near fibres or wall texture with a reverse-tracked segment that has its own motion evidence. Not used by V4-V6. |
| Raw-image output review | `contact_neighbour.py` | After two cells separate, checks the neighbour track backwards. Not used by V4-V6. |
| Raw-image output review | `strict_ride.py` | Frame-by-frame confirmation of two tracks riding one cell. Not used by V4-V6. |
| Tool support | `quiz_state.py` | Injects the pre-event track state from a finished run into `run_tracking`. Used by `tools/event_quiz.py`. |

## Scoring a run

[`design/analysis/score_arms.py`](design/analysis/score_arms.py) is the scorer used for V4-V7 and the ML baselines. It reports track structure and the human gold-set scores.

**What it needs:**

- `design/gold/gold_links.csv` and `design/gold/gold_ghosts.csv` (committed).
- The V5 reference run at `design/local_runs/round3/t2_final_record/`. The scorer reads only `all_track_points.csv` or `all_track_points.csv.gz` from it. It always loads the reference, because every result includes a sign test against V5. `--match` and `--links` also compare against it. This folder is not in git: copy `run_records/v5_t2_final/` from the run-records release asset to that path. If the file is missing, the scorer stops with a `StopIteration` traceback from `load()`.
- With no run arguments, it scores the two records `t2_final` and `t4_reversal`. That also needs the V6 record at `design/local_runs/round4/t4_reversal/` (`all_track_points.csv` or `.csv.gz`).

**Commands** (paths are relative to `design/analysis/`):

```bash
cd design/analysis
python score_arms.py v5=../../runs/v5 v6=../../runs/v6
python score_arms.py v6=../../runs/v6/all_track_points.csv --out v6_scores.json --claims v6_claims.csv
python score_arms.py yolo=/path/to/all_track_points.csv.gz@4 --match
```

- `<name>=<path>`: the path is a run folder (holding `all_track_points.csv` or `.csv.gz`) or a points CSV with `frame, track_id, x, y` and optionally `point_type`. Rows with an empty `track_id` each get their own id.
- `@tol`: lookup tolerance in px for gold and ghost points (default 1.5). Above 1.5 the scorer also reports the unscored counts at 4 and 6 px.
- `--match`: one-to-one matching of each run's points to V5's points (Hungarian, 8 px gate; recall and precision at 4 and 6 px, frame shifts -1/0/+1).
- `--links`: agreement of frame-to-frame links with V5, for runs built on V5's own points.
- `--out <file.json>` saves the printed JSON. `--claims <file.csv>` saves the per-claim results.

**What it reports** (JSON on stdout):

- **Structure**, on real points only. `tracks_all` counts all tracks. `tracks`, `mean_span`, `median_span`, `longest`, `ge400`, and `ge60`/`ge80`/`ge90` use tracks with at least 6 points; ge60 means a span of at least 60 % of 2,067 frames. `cells_per_frame` = points in those tracks / 2,067. `jumps_gt25` counts consecutive-point steps faster than 25 px/frame. The video length 2,067 is fixed in the script, so span percentages of a shorter window run are still relative to the full video.
- **Gold links.** For each claim, both sides' points are looked up in the run (same frame, nearest real point within the tolerance). Each side is assigned the majority track of its points; a tie goes to the point nearest the junction. A `same` claim is right when both sides are on one track and "missed" (a break) when they are on two. A `diff` claim is right when they are on two tracks and "wrong" (an identity error) when they are on one. A side with no point found is `n/a`. The scorer reports right / scored / n/a per label with Wilson 95 % intervals. Balanced accuracy is the mean of the two right-rates, given only when at least 10 `diff` claims are scored, with a bootstrap 95 % interval. It also reports per-gap strata (gap = `b_frame - a_frame`: <= 1, 2-4, 5-30, > 30) and a sign test against V5.
- **Ghosts.** A labelled stretch counts as kept if at least 50 % of its points have a run point within the tolerance. Kept is right for `real`; removed is right for `noise`.
- **`gap_rules`**: balanced accuracy of the reference rule "link if gap <= w frames" on the same claims, for comparison.

[`design/analysis/gold_score.py`](design/analysis/gold_score.py) is a smaller scorer with the same lookup rules: `python gold_score.py <name>=<run folder or points file> ... [--detail out.csv]` (use `<name>::<path>` if the name or path contains `=`). It uses all 73 rows of `gold_links.csv`. `score_arms.py` drops claim `R3B_B10` (72 claims), so the two scripts differ by one `diff` claim.

## design/analysis/

Analysis and review scripts. Many of them read folders that are not in this repository: `baseline/rs69_fix_stitch/`, `design/review_T1/`, `design/review_R3/`, and runs under `design/local_runs/`. They show how the reported analyses were made, and you need those run folders to rerun them. Scripts that load the variant table by running the top part of `run_experiments.py` (`stitch_replay.py`, `link_features.py`, `blobfeat2.py`) also need the frame folder (`TRACK_FRAMES` or the default) to contain frames.

| Script | What it does |
|---|---|
| `score_arms.py` | Structure and gold-set scorer for V4-V7 and the ML baselines (see [Scoring a run](#scoring-a-run)). |
| `gold_score.py` | Small gold-set scorer: link claims and ghost stretches per run. |
| `build_gold.py` | Builds `design/gold/` from the human review sheets (rounds T1 and R3). Usage: `build_gold.py <v2_po30 run folder>`. Needs the review folders and runs, which are not in git. |
| `gold_strata.py` | Gold-link results per gap stratum for the V5 and V6 records. |
| `arm_stats.py` | Structure and gold numbers for the V5 and V6 records, for all tracks and for tracks with at least 6 points, at tolerances 1.5 and 4 px. |
| `stitch_replay.py` | Replays only the final stitch of a finished run for a list of variants. With `prestitch_points.csv.gz` (saved with `SAVE_PRESTITCH=1`) the replay is exact. Without it, fragments are rebuilt from `all_track_points.csv` and `flex_overlap` links will differ. Usage: `stitch_replay.py <run folder> <out folder> <variant>[@key=value,...] ...`; the `@` overrides set `StitchConfig` fields. It also reads `reverse_seeds.csv`, `reverse_met_tracks.csv`, `ghost_segments.csv` and `scene_scale.json` (or `online_points.csv.gz`), and writes `<out>/<variant>/` and `<out>/replay_summary.csv`. |
| `compare_runs.py` | Regression check: compares every file of a base run with the same file in a new run (identical bytes, or tables equal row by row within 1e-9, or equal after sorting). Usage: `compare_runs.py <run> <base>`. Give the base explicitly; the default is `baseline/rs69_fix_stitch`, which is not in git. File names must match: the release records store `all_track_points.csv.gz`, while a fresh run writes `all_track_points.csv`. |
| `window_compare.py` | Keep-or-drop rule for a switch on two evaluation windows: own-speed jumps at links must not rise, tracks covering 60 % or more may drop by at most 1, and online time may rise by at most 30 %. Usage: `window_compare.py <runs root> <variant>=<base> ...`, with run folders `<root>/W1_<name>` and `<root>/W2_<name>`. |
| `link_diff.py` | Which stitch links a variant removes or adds relative to a reference, with their speed plausibility. Usage: `link_diff.py <base run> <replay folder> <reference variant> <variant> ...`. |
| `link_features.py` | Per-link features of a stitch result (exit and entry velocity, angle, wall-tangent components, displacement, nearby tracks, fragment sizes), with the gold label where one exists. Usage: `link_features.py <run folder> <stitch out folder> <out.csv>`. |
| `calib_gate.py` | Calibrates the own-speed gate constants (k_v, k_L): false rejections on confident steps, and which reverse joins each setting rejects. Usage: `calib_gate.py <run folder> [scene_scale.json]`. |
| `scales.py` | Prints area, brightness and speed distributions of a run's online points, and the scales A0, B0 and L taken from its mutual matches. Usage: `scales.py <run folder>` (needs `online_points.csv.gz`). |
| `ghost_eval.py` | Runs `ghost_cluster` with several configurations on a run's online points and compares the result with that run's `ghost_trim` cuts. Usage: `ghost_eval.py <run folder> [key=value,...] ...`. |
| `ghost_gmm_check.py` | Checks whether Gaussian mixtures, and an anchored one-class density (the idea `ghost_cluster.py` uses), separate labelled ghost windows from kept windows. Reads an external audit package that is not in this repository. |
| `blobfeat2.py` | Writes every per-frame candidate blob of a variant (position, area, brightness, orientation, aspect ratio) to `<out>/cands.csv.gz`. Variant from env `VARIANT` (default `rs69_fix_stitch`); uses 8 processes. |
| `orient2.py` | Orientation change of a cell between frames compared with the nearest competing blob, binned by aspect ratio, to calibrate an orientation cost term. Usage: `orient2.py <run folder> <blobfeat2 out folder> [radius]`. |
| `make_review.py` | Review sheets (6-frame strips) for round T1: stitch links and ghost segments that the T1 variants disagree on, plus a hidden answer key. |
| `make_review_r3.py` | Round-3 review material: flagged, control and refused links as strips and GIF clips (part A), and blind side-by-side clips of two versions (part B). |
| `make_review_r4.py` | Round-4 review material in the same format: links the V6 check removed, links its repair step made instead, unchanged controls, joins refused by V5's tail check, blind side-by-side clips, and before/after clips that are kept apart until the blind parts are labelled. Usage: `make_review_r4.py <old run> <new run> <t1_final run> <out folder>`. |
| `render_review_wide.py` | Wider-view copies of the round-4 clips, with the same items and blinding. |
| `score_review_r3.py` | Scores the round-3 review against its answer key (Wilson intervals, sign test). |
| `make_review_viewer.py` | Builds the data for the offline review viewer: per item, every frame as a brightened crop with all tracks, untracked detections and track events. Usage: `make_review_viewer.py <review dir> <old run> <new run> <t1_final run> <frame cache dir> [<before/after dir>]`; the frame cache folder is the hashed subfolder that a run with `FRAME_CACHE_DIR` creates (it holds one `<frame file>.pkl` per frame). Writes `<review dir>/viewer/data.js` and copies `review_viewer.html` there as `viewer.html`. |
| `review_viewer.html` | Offline review player. Open `viewer.html` in a browser next to its `data.js`. It plays the clips frame by frame with track overlays, and lets the reviewer mark missed cells and export the marks as CSV. |

## design/gold/

The human gold set. It is a fixed list of labelled claims, stored by position (frame, x, y), so it can score any run even when track numbers change. An identical copy is in [`../results/gold_set/`](../results/gold_set/). The files are UTF-8 with a byte-order mark; read them with `encoding="utf-8-sig"`.

**`gold_links.csv`** holds 73 identity claims at junctions: 55 `same`, 18 `diff`. Both scorers skip any claim whose side is not found in the run. `score_arms.py` also drops `R3B_B10`, so 72 claims are used: 55 same and 17 different.

| Column | Meaning |
|---|---|
| `gold_id` | Claim id. The prefix is the source (`T1_L..`, `R3A_..`, `R3B_B..`). |
| `source` | Review round: `T1` (stitch links of `rs69_fix_stitch`), `R3A` (round 3 part A, stitch links), `R3B` (round 3 part B, claims read off side-by-side clips). |
| `kind` | `stitch_link` (a junction made by the stitcher) or `track_claim` (a claim about a long track in a clip). |
| `label` | `same` (the cell at A is the cell at B) or `diff` (different cells). |
| `category` | Why the item was picked for review. T1: `G` link removed by the reverse-join speed gate, `M` link removed by the smooth wall weight, `C` link kept by every variant (control). R3A: `S` link flagged by the own-speed or > 25 px/frame check, `C` random unflagged link (control), `R` join refused by the interpolated tail check. Empty for R3B. |
| `a_points`, `b_points` | Up to 3 real points per side, as `frame:x:y;frame:x:y;...`. A is the side that ends at the junction and B the side that starts after it. Only points within 4 frames of the junction are used, since the reviewer saw only those frames. |
| `a_frame`, `b_frame` | Last frame of side A and first frame of side B. Their difference is the gap used for the strata. |
| `note` | Reviewer or builder note, partly in Chinese (for example "not the same worm", "target is on noise"). |

**`gold_ghosts.csv`** holds 33 labelled stretches of one online track: 18 `noise` and 15 `real`.

| Column | Meaning |
|---|---|
| `gold_id` | Stretch id (`T1_H..`, plus `R3B_B06`). |
| `source` | `T1` or `R3B`. |
| `label` | `noise` or `real`. |
| `detail` | The reviewer's original label, in Chinese. On `real` rows it means "real cell". On `noise` rows it means either "jumps around erratically" or "does not move". |
| `category` | Why the stretch was picked: `N` cut only by `ghost_cluster`, `O` cut only by the old `ghost_trim`, `B` cut by both, `K` kept by both (control). Empty for `R3B_B06`. |
| `online_track_id` | Track id in the online points of the `rs69_fix_stitch` run the stretch was taken from. Empty for `R3B_B06`. |
| `f0`, `f1` | First and last frame of the stretch. |
| `points` | The labelled online points, as `frame:x:y;...`. |

## design/ml_baseline/

The ML baselines: a YOLO26s detector with the ByteTrack tracker, and the Trackastra linker run on this tracker's detections. Both are scored with `score_arms.py`. See [`design/ml_baseline/README.md`](design/ml_baseline/README.md) for the scripts and how to rerun them. The write-up and result tables are in [`../results/ml_baseline/`](../results/ml_baseline/). The run records, including the YOLO weights, are in the run-records release asset.

## tools/

These are development scripts by Arthur Lu. They render verification videos from saved runs. **They are not needed to reproduce any result.** They expect local run folders with fixed names (several in Chinese) next to or inside this folder. `event_quiz.py` and `spot_video.py` use Pillow and load the Windows font `C:/Windows/Fonts/msyh.ttc`, so as written they run only on Windows.

| File | What it does |
|---|---|
| `event_quiz.py` | Replays single tracking events from a saved full-length run. It injects the track state from just before the event (`src/quiz_state.py`) and reruns only the event window, or only the ghost step, for a control and a candidate variant (default `rs54_confirmed` vs `rs68_cand`). It renders a 3-panel half-speed (7.5 fps) MP4 per event and a summary CSV into `quiz_runs/<control>_vs_<candidate>/`. |
| `quiz_events.json` | The event list: id, mode (`online_inject` or `offline_ghost`), frame range, crop position and size, track ids to watch, and the question to check (in Chinese). |
| `make_break_videos.py` | Picks 10 random non-wall track ends from an `rs68_cand_stitch` run (5 after an encounter, 5 ordinary) and renders 3-panel 0.5x videos (raw frame, `rs56_mainline`, `rs68_cand_stitch`), a combined video and a contact sheet. |
| `make_break_videos_rs69.py` | Two video sets for `rs69_fix_stitch`: the earlier ten breaks before and after the fixes (against `rs68_cand_stitch`), and ten new random non-wall breaks (against `rs56_mainline`). |
| `spot_video.py` | Helper `movie()` that renders a 3-panel slow-motion clip (raw crop, old tracks, new tracks) at 7.5 fps and checks the frame count. No command-line entry point. |

Environment variables the tools read:

| Variable | Used by | Meaning |
|---|---|---|
| `TRACK_RAW_FRAMES` | `event_quiz.py`, `make_break_videos.py`, `make_break_videos_rs69.py` | Raw frame folder (default `data/raw_frames/160_degrees_WithSC`). |
| `QUIZ_SNAPSHOTS` | `event_quiz.py` | Root of the snapshot folders holding the reference runs (default: the parent of this folder). |
| `QUIZ_CACHE` | `event_quiz.py` | Cache of local detections (default `runs/quiz_state_cache`). |
| `RS69_SNAPSHOT` | `make_break_videos_rs69.py` | Root that holds the run folders (default: this folder). |
| `BREAK_VIDEO_OUT` | `make_break_videos_rs69.py` | Output folder (default `runs/break_videos_rs69`). |
| `RS68_SAMPLE_LIST` | `make_break_videos_rs69.py` | CSV listing the earlier ten breaks. Required. |

Known quirks: the usage text of `event_quiz.py` says `quiz.py`. Its default `--events` path points to `quiz_events.json` in this folder's root, but the file is in `tools/`, so pass `--events tools/quiz_events.json`. `make_break_videos.py` creates its output folder as soon as it is imported.

## Tests

```bash
python -m unittest discover -s . -p "test_*.py"
```

The suite has 89 tests on small synthetic inputs and needs no data. Run the whole suite: `test_dim_probation.py` relies on another test module having put `src/` on `sys.path`. To run one file on its own, set `PYTHONPATH=src`.

| File | Tests | Covers |
|---|---|---|
| `test_t0_harness.py` | 6 | Frame lookup (integer order, missing frames, mixed prefixes), jump attribution, scene scale. |
| `test_t1_modules.py` | 7 | `ghost_cluster` runs and cuts, geodesic crossing distance, kinematics gate. |
| `test_t2_modules.py` | 9 | Frame-cache value equality, reverse own-speed gate, `reverse_copy` attach, interpolated tail walk, orientation term. |
| `test_t4_modules.py` | 12 | V6 direction check and repair, island-tip ring frame, stay-at-wall rule. |
| `test_t_pipeline_fixes.py` | 7 | Duplicate-ride pruning, static fibre vs moving dim cell, variance-cut protections, open-start seeding. |
| `test_y_dipole_and_absvar.py` | 6 | Three-member overlap split, absolute-difference variance ghost rule, adaptive dipole continuation. |
| `test_event_recovery.py` | 18 | Event backtracking trials, retry recovery, pair comparison. |
| `test_seed_probation.py` | 8 | Seed ownership with weak trials. |
| `test_dim_probation.py` | 1 | A probation track never steals from or vetoes an established track. |
| `test_candidate_repairs.py` | 8 | Recovery-event ordering, owner registration, stitch fallbacks. |
| `test_strict_ride.py` | 4 | Co-ride boundaries (8 vs 9 frames, gaps, separation). |
| `test_no_interpolation.py` | 3 | Missing frames stay empty in local search, reverse extension and joins. |

## Related folders

| Folder | Content |
|---|---|
| [`../paramecium_tracker_v7/`](../paramecium_tracker_v7/) | The final tracker V7. Same entry point, same output format, scored with the same `score_arms.py`. |
| [`../results/`](../results/) | Result tables: [`version_metrics/`](../results/version_metrics/) (V1-V7 numbers), [`gold_set/`](../results/gold_set/) (copy of `design/gold/`), [`ml_baseline/`](../results/ml_baseline/) (ML-baseline plan, results and tables), [`nudt_mirsdt/`](../results/nudt_mirsdt/) (benchmark on a second dataset). |
| [`../tools/`](../tools/) | `render_tracks.py` draws a run's tracks over the frames as MP4 or GIF. `make_sample_data.py` builds the 150-frame sample pack. |
| [`../earlier_versions/`](../earlier_versions/) | Older code bases. |
| [`../docs/media/`](../docs/media/) | Figures and short videos used in the documentation. |
