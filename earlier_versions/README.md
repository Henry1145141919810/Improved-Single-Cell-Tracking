# Earlier versions

Code from before the V4 to V6 tracker, kept for reference. The current trackers are in
[`../paramecium_tracker_v4_to_v6/`](../paramecium_tracker_v4_to_v6/) and
[`../paramecium_tracker_v7/`](../paramecium_tracker_v7/).

| Folder | What it is | Version names |
|---|---|---|
| [`interactive_batch_pipeline_v10/`](interactive_batch_pipeline_v10/) | The midterm-era interactive pipeline: a Jupyter notebook with tabs for preprocessing, ROI drawing, a one-frame detection preview, tracking and passage-time analysis, plus a multi-dataset batch queue | Its documentation does not use the V1 to V7 names. It calls the packaged tracker "the validated v8/v9 tracker" and gives its SHA-256 |
| [`tracking_experiments_v4_development/`](tracking_experiments_v4_development/) | The V4 development experiments: isolated, switchable changes to a configurable copy of that tracker (offline stitching, mutual matching, backward seed search, splitting touching cells, ghost trimming) | Its variants (`baseline`, `exp1_*` to `exp3_*`, `s20_*`, `st_*`, `cont_*`, `a04_*`, `rec_*`) are not V4 itself. V4 is the variant `rs69_fix_stitch` in [`../paramecium_tracker_v4_to_v6/run_experiments.py`](../paramecium_tracker_v4_to_v6/run_experiments.py), alias `v4` |

## interactive_batch_pipeline_v10

Read [`interactive_batch_pipeline_v10/README.md`](interactive_batch_pipeline_v10/README.md) first. The notebook covers:

1. grayscale conversion, rotation and crop of the raw frames;
2. "chunk-only" background subtraction (a median background per chunk of frames; no frame difference, fixed gain,
   contrast enhancement or median filter);
3. manual ROI, wall-band and passage-node drawing (OpenCV window);
4. a one-frame detection preview with the seed-area threshold and all detector parameters;
5. launching the tracker in the background, then track statistics, node states and mean first passage time.

Start it with:

```bash
cd earlier_versions/interactive_batch_pipeline_v10/08_latest_pipeline/00_interactive
python -m pip install -r requirements.txt
python -m jupyter lab Paramecium_Pipeline_Interactive.ipynb
```

The ROI tool opens an OpenCV window, so this environment needs `opencv-python` (listed in its `requirements.txt`),
not the headless build used by the trackers.

| Path | Content |
|---|---|
| `08_latest_pipeline/00_interactive/` | The notebook, its widget interface (`pipeline_interface.py`), the batch runner (`batch_runner.py`), the tracker launcher (`tracking_launcher.py`), node states and mean first passage time (`state_analysis.py`), `requirements.txt` and an English guide (`INTERACTIVE_PIPELINE_GUIDE_EN.md`) |
| `08_latest_pipeline/01_roi/draw_roi_mask_v55.py` | The ROI and passage-node drawing tool |
| `08_latest_pipeline/02_detection/` | The detector (`detection_library.py`, plus a legacy copy), the active settings `detection_ui_config.json` and the reference settings `detection_config_golden_20260923.json` |
| `08_latest_pipeline/03_linking/` | The tracker `run_accurate_tracking_160_withsc.py` (Hungarian 1-to-1 assignment, median clean-up and Otsu split of overlapping blobs, local dynamic-threshold rescue, up to 12 missed frames) and its helper modules |
| `08_latest_pipeline/05_tests_and_audits/` | Tests of the batch interface, preflight and workflow, of `state_analysis.py`, and a detector audit against the reference settings |
| `02_dependencies/preprocessing_core/chunk_plus_diff_latest.py` | The background-subtraction core that the notebook loads |
| `PACKAGE_VALIDATION.md` | What was checked when the batch layer was added (hashes of the tracker, detector and settings; tests) |
| `BATCH_GUIDE_CN.md` | Batch-queue guide, in Chinese |

The batch tab in the code works as `BATCH_GUIDE_CN.md` describes: add raw folders, run a 50-frame background
subtraction for every dataset in parallel, draw each ROI in turn, approve the detection previews, then
"PROCESS ALL" runs background subtraction, linking, node states and mean first passage time for every dataset. The
batch section of the English `README.md` describes an older 100-frame version of this flow ("Prepare all 100").

## tracking_experiments_v4_development

Its own [`README.md`](tracking_experiments_v4_development/README.md) is in Chinese. In English: every feature is a
separate module behind a switch, and the default configuration reproduces the original tracker byte for byte
(`tests/test_regression.py`, passed on 500 frames).

| Module | Switch | What it does |
|---|---|---|
| `src/tracker_core.py` | `TrackerConfig(rescue_enabled=..., matcher="legacy"/"mutual")` | The core loop of the original tracker, split out and made configurable |
| `src/stitching.py` | `stitch(points, StitchConfig(wall_mode="tangent"/"perimeter"), WallModel, forced=joins)` | Experiment 1: offline stitching. It reads the tracker output only and does not change the online logic |
| `src/mutual_matcher.py` | `TrackerConfig(matcher="mutual", mutual={...})` | Experiment 2: a richer similarity matrix and a two-way vote; a pair is accepted only when the track and the candidate both choose each other |
| `src/backward_seed.py` | `backward_search(points, frames, roi, wall, DetectorConfig, BackwardConfig())` | Experiment 3: from every new seed, search backward frame by frame (normal detector, local dynamic threshold, similarity); when the search reaches the end of another track, output an end-to-start link |
| `src/canny_split.py` | `TrackerConfig(merge_split="canny", canny={...})` | Experiment 4: decide from Canny edges inside a blob and a brightness valley whether it is two touching cells, and split it if so |
| `src/median_split_dyn.py` | `TrackerConfig(merge_split="median_dyn")` | Median / Otsu split without the fixed thresholds 18 and 20; children are searched only inside the blob |
| `src/tracker_core.py` (merge branching) | `TrackerConfig(merge_branching=True)` | Strategy 1: a swallowed track splits into a "follow" branch and a "stay in place" branch; the branch confirmed first is kept |
| `src/ghost_trim.py` and stitching `flex` | `trim_ghosts(points)`, `stitch(..., flex={id: frames})` | Strategy 2: cut a ghost segment back to where the track first went dark; when stitching a trimmed track, the target may start earlier |
| `src/metrics.py` | none | Track-quality indicators that need no ground truth |

The other files in `src/` are the original tracker and its helpers. Every module in `src/` also exists in
[`../paramecium_tracker_v4_to_v6/src/`](../paramecium_tracker_v4_to_v6/src/), some unchanged and some in a later,
revised form.

Commands from its README, run inside `tracking_experiments_v4_development/`:

```bash
python prepare_frames.py "<raw frame folder>" 500   # background-subtract frames with the pipeline's own code
python tests/test_regression.py 500                 # default config == original tracker
python tests/test_stitching.py                      # likewise test_mutual.py, test_backward.py, test_stitching_perimeter.py,
                                                    # test_canny_split.py, test_median_split_dyn.py, test_ghost_flex.py, test_merge_branch.py
python run_experiments.py [variant ...]             # writes runs/<variant>/ and runs/comparison.csv
python diagnose_stitch.py exp1_no_rescue_stitch     # classify the track ends that stayed unlinked
python audit_stitch_links.py exp1_no_rescue_stitch 10   # montage of stitch links for checking by eye
python audit_backward.py exp3_no_rescue_backseed 10     # montage of backward-search extensions
python audit_canny.py s20_canny_online_only 15 3        # Canny split decisions
python break_diagnosis.py --shape                       # why online tracks break: 5 frames before and after each break
```

Inputs: the frames go to `data/frames/chunk_only/160_degrees_WithSC{i}.jpg`, with the ROI in tracking coordinates in
`data/frames/chunk_only/_roi_cropped/`. `prepare_frames.py` creates both from raw frames, using the reference ROI in
`data/roi/` and the preprocessing code of `../interactive_batch_pipeline_v10/`. The detector settings are
`data/detection_ui_config.json`.

Other scripts:

| Script | What it does |
|---|---|
| `golden_compare.py <variant>` | Compares a variant with the original tracker (`runs/baseline`) along every original track and lists gaps, ID changes and switches |
| `golden_audit.py` | Audit page of examples from `golden_compare.py` |
| `lock_audit.py` | Audit page: how tracks lock onto large dim clumps |
| `make_track_video.py` | Follow-camera video of one track, with its brightness and area over time |
