# Reproducing the results

From a fresh clone to every table in [results.md](results.md). All commands are run from the repository root unless a
`cd` says otherwise.

1. [Environment](#1-environment)
2. [Data](#2-data)
3. [Run a tracker](#3-run-a-tracker)
4. [Score a run](#4-score-a-run)
5. [Re-score the reported runs without rerunning](#5-re-score-the-reported-runs-without-rerunning)
6. [ML baselines](#6-ml-baselines)
7. [NUDT-MIRSDT](#7-nudt-mirsdt)
8. [Figures, clips and the demo video](#8-figures-clips-and-the-demo-video)
9. [Unit tests](#9-unit-tests)

## 1. Environment

Python 3.12. The trackers are CPU-only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, opencv-python-headless, pandas, scipy, scikit-image, scikit-learn, pillow
```

`requirements.txt` pins the versions the results were produced and tested with. The ML baselines need PyTorch,
`ultralytics==8.4.222` and `trackastra==0.5.6` in addition (section 6).

## 2. Data

| Data | Size | Where |
|---|---|---|
| Sample pack: first 150 frames (background-subtracted + raw, cropped to the channel) | 61 MB | release asset `sample_150_frames.zip` |
| Full video: 2,067 background-subtracted frames + 2,067 raw frames | 3.6 GB | not public; ask the authors |
| Run records: point tables and logs of the reported runs | 70 MB | release asset `run_records.zip` |
| NUDT-MIRSDT | ~1 GB | [DTUM repository](https://github.com/TinaLRJ/Multi-frame-infrared-small-target-detection-DTUM) |

```bash
gh release download v1.0.0 -p sample_150_frames.zip -p run_records.zip
```

A tracker expects this layout inside its folder (`paramecium_tracker_v7/` or `paramecium_tracker_v4_to_v6/`); the ROI
and wall masks are already committed:

```
data/
├── detection_ui_config.json                 committed
├── scene_scale.json                         committed (V7 only)
├── frames/chunk_only/
│   ├── _roi_cropped/                        committed: roi_mask.png, wall_mask.png, roi_crop.json
│   └── 160_degrees_WithSC{0..2066}.jpg      background-subtracted frames
└── raw_frames/160_degrees_WithSC/
    └── 160_degrees_WithSC{0..2066}.jpg      raw frames (full size or cropped to the channel)
```

The sample pack unzips straight into that layout:

```bash
python -c "import zipfile; zipfile.ZipFile('sample_150_frames.zip').extractall('paramecium_tracker_v7/data')"
python -c "import zipfile; zipfile.ZipFile('sample_150_frames.zip').extractall('paramecium_tracker_v4_to_v6/data')"   # only for V4-V6
```

Frames stored elsewhere: set `TRACK_FRAMES` (that folder must also contain `_roi_cropped/`) and `TRACK_RAW_FRAMES`.

## 3. Run a tracker

```bash
cd paramecium_tracker_v7
python win_entry.py v7              # V7; full video about 1.5 h, sample about 1 min
cd ../paramecium_tracker_v4_to_v6
python win_entry.py v5              # or v4, v6; about 20-25 min each on the full video; on the sample, extract it here too (section 2)
```

| Variable | Effect |
|---|---|
| `RUNS_DIR` | output root, relative to the tracker folder (default `runs/`) |
| `N_FRAMES`, `START_FRAME` | run on a window of the video |
| `TRACK_FRAMES`, `TRACK_RAW_FRAMES` | frame folders (defaults above) |
| `FRAME_WORKERS` | worker processes that compute the per-frame detection candidates |

For `v7`, `win_entry.py` also sets `RECORD_SHAPE=1`, `PATCH_SCALE_FREE=1` and `SCENE_SCALE_JSON=data/scene_scale.json`
unless they are already set. Each run writes `runs/<variant>/` and appends a row to `runs/comparison.csv`.

**About V7's reported numbers.** They come from archived runs of the same pipeline made in three steps: a full online
and reverse run (variant `r5_v4`), then a layer-1 script and a layer-2 script, kept in
[`paramecium_tracker_v7/archived_v7_run_scripts/`](../paramecium_tracker_v7/archived_v7_run_scripts/README.md). The
exact code of the archived online run was not recovered. `win_entry.py v7` merges the steps into one program with the
same stages; it is what the NUDT-MIRSDT V7 result was produced with. The reported V7 point table is
`run_records/v7_r5_final_strong/strong_25ge90_final.csv.gz`.

## 4. Score a run

The scorer [`score_arms.py`](../paramecium_tracker_v4_to_v6/design/analysis/score_arms.py) reports structure and
gold-set results for any point table. It always compares against the V5 reference run, so put that in place first:

```bash
python -c "import zipfile; zipfile.ZipFile('run_records.zip').extractall('.')"
mkdir -p paramecium_tracker_v4_to_v6/design/local_runs/round3 paramecium_tracker_v4_to_v6/design/local_runs/round4
cp -r run_records/v5_t2_final paramecium_tracker_v4_to_v6/design/local_runs/round3/t2_final_record
cp -r run_records/v6_t4_reversal paramecium_tracker_v4_to_v6/design/local_runs/round4/t4_reversal

cd paramecium_tracker_v4_to_v6/design/analysis
python score_arms.py v7=../../../paramecium_tracker_v7/runs/v7
```

`<name>=<path>` takes a run folder or a points CSV; `@4` after the path sets a 4 px tolerance; `--out file.json`
and `--claims file.csv` save the results. Output fields are explained in
[`paramecium_tracker_v4_to_v6/README.md`](../paramecium_tracker_v4_to_v6/README.md#scoring-a-run). Span percentages
are always relative to 2,067 frames, so scores of a sample run are not comparable with full-video scores.

## 5. Re-score the reported runs without rerunning

After the copy in section 4:

```bash
cd paramecium_tracker_v4_to_v6/design/analysis
python score_arms.py \
    v5=../local_runs/round3/t2_final_record \
    v6=../local_runs/round4/t4_reversal \
    v7=../../../run_records/v7_r5_final_strong/strong_25ge90_final.csv.gz
```

This prints the V5–V7 rows of the all-versions table and the gold-set scores in
[results.md](results.md#all-versions): for V7, 290 tracks, mean span 651.0, 54 tracks covering 60%, same-cell claims
32/43 and different-cell claims 5/9. The ML-baseline records are in `run_records/ml_baseline/` and are scored the same
way (YOLO boxes with `@4`).

## 6. ML baselines

YOLO26s + ByteTrack and Trackastra, run on the same video. Code, frozen settings and commands:
[`paramecium_tracker_v4_to_v6/design/ml_baseline/README.md`](../paramecium_tracker_v4_to_v6/design/ml_baseline/README.md).
The trained YOLO26s weights are in `run_records/ml_baseline/armD_train/`. Write-up:
[`results/ml_baseline/07_ML_baseline_results.md`](../results/ml_baseline/07_ML_baseline_results.md).

## 7. NUDT-MIRSDT

The ported trackers (`code/` = V5, `code_v7/` = V7), the frame adapter, the scorer port and the frozen settings are in
[`new_modality_benchmark/`](../new_modality_benchmark/README.md), with step-by-step commands. The run log with the
settings frozen before each test run is [`new_modality_benchmark/STATUS.md`](../new_modality_benchmark/STATUS.md).

## 8. Figures, clips and the demo video

- [`tools/render_tracks.py`](../tools/README.md): any run's tracks over the frames, as MP4 and GIF.
- [`presentation/`](../presentation/README.md): the scripts behind the clips in the README, the 3:26 demo video and the
  version chart. They expect the full video and the run records in the folders listed in that README.

## 9. Unit tests

No data needed; the same tests run in CI on every push.

```bash
cd paramecium_tracker_v7 && python -m unittest discover -s . -p "test_*.py"          # 125 tests
cd ../paramecium_tracker_v4_to_v6 && python -m unittest discover -s . -p "test_*.py" # 89 tests
```
