# ML baseline: folder index

Code, settings and generated results for the ML baseline. The process and results write-up is
[`results/ml_baseline/07_ML_baseline_results.md`](../../../results/ml_baseline/07_ML_baseline_results.md).

## Results (generated; do not edit by hand)

`make_tables.py` writes these four files into this folder. `full_table.md` and `results_tables.md` are committed here
and in [`results/ml_baseline/`](../../../results/ml_baseline/); `full_table.csv` and `results.json` are committed only
there.

| File | Content |
|---|---|
| [`full_table.csv`](../../../results/ml_baseline/full_table.csv), [`full_table.md`](full_table.md) | The full outcome table: every arm (12 columns, Fiji / TrackMate to V7) × every metric (30 rows). The Fiji / TrackMate and simple-baseline (V1) columns are TBD here; the main README takes those two columns from the midterm report. |
| [`results_tables.md`](results_tables.md) | Table A (external baselines vs ours), Table B (controls), gold strata, gate G1 and alignment lines |
| [`results.json`](../../../results/ml_baseline/results.json) | Every number behind the tables |

## Settings and code

| File | Role |
|---|---|
| `config_frozen.json` | All settings, fixed before any run, plus the one post-freeze deviation (duplicate-box merge) |
| `common.py` | Paths, frame reader, brightness lookup table (÷20), run-record writer |
| `arm_d_yolo.py` | YOLO26s + ByteTrack: `tiles`, `train`, `detect`, `gate` (G1), `track` (T1/T2), `control` (ByteTrack on our detections) |
| `arm_l_trackastra.py` | Trackastra on our detections (`run`: C1 and C2) and the Δt=1 reference (`dt1ref`) |
| `make_tables.py` | Scores every run and writes all the generated files above |
| `crop_sheet.py` | The 6-crop detector sheet for the human check |
| `import_teammate.py` | Imports a per-point table from Fiji / TrackMate or the simple baseline and checks its frame alignment, offset and units |
| [`../analysis/score_arms.py`](../analysis/score_arms.py) | Generic scorer: structure, gold set, strata, ghosts, sign tests, detection matching, Δt=1 link agreement |

## Run records

The run records are the `ml_baseline` folder of `run_records.zip` (release v1.0.0). To use them with the scripts here,
unpack the zip and copy the contents of `run_records/ml_baseline/` to `paramecium_tracker_v4_to_v6/design/local_runs/ml/`.
The folder holds:
- `armD_train/`: `last.pt`, `raw_dets.npz`, `gate_G1.json`, `tile_manifest.csv`, `args.yaml`, `results.csv`, `train_log.txt`, `train_timings.json`, `detect_timings.json`, `detector_crop_sheet.png`, `tile_label_check.png`;
- `sensitivity/armD_T2_nomerge/` and `sensitivity/nomerge_vs_merged_scores.json`: T2 without the post-freeze duplicate merge, scored next to the merged run;
- `armD_T1/`, `armD_T2/`, `btours_T1/`, `btours_T2/`, `armL_C1/`, `armL_C2/`, `dt1_reference/`: each with `all_track_points.csv.gz`, `config.json`, `versions.json`, `timings.json` and `run_log.txt`;
- `gate_S_scorer_acceptance.json`: the scorer reproducing our existing numbers before any ML arm was scored.

To score these records without rerunning anything, see
[reproduce.md section 5](../../../docs/reproduce.md#5-re-score-the-reported-runs-without-rerunning).

## Rerun

Paths are relative to the repository root (see `common.py`):
- the ML environment is `ml_env/`: its own venv, and the pretrained `yolo26s.pt` from Ultralytics placed by hand in
  `ml_env/weights/` (SHA-256 646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b). With `YOLO_OFFLINE=1`
  it is not downloaded automatically;
- training tiles go to `ml_work/`; both folders are ignored by git;
- run records go to `paramecium_tracker_v4_to_v6/design/local_runs/ml/`.

The scripts read the full frames from `paramecium_tracker_v4_to_v6/data/frames/chunk_only/` (the full video is not
public; ask the authors) and V5's points from `paramecium_tracker_v4_to_v6/design/local_runs/round3/t2_final_record/`
([reproduce.md section 4](../../../docs/reproduce.md#4-score-a-run)). `make_tables.py` skips any arm whose folder is
missing, but it needs `local_runs/ml/armD_train/` (training and detection timings) for the runtime rows; it includes V7 when `paramecium_tracker_v4_to_v6/design/local_runs/v7/r5_final_strong/` holds V7's point table
as `all_track_points.csv.gz` (in the release it is `run_records/v7_r5_final_strong/strong_25ge90_final.csv.gz`).

The ML runs used torch 2.11.0 (CUDA 12.8 build) with torchvision 0.26.0, ultralytics 8.4.222, trackastra 0.5.6,
lap 0.5.14, numpy 2.5.4, pandas 3.1.2 and scipy 1.18.1.

```bash
# from the repository root; on Windows use ml_env/.venv/Scripts/python instead of ml_env/.venv/bin/python
python -m venv ml_env/.venv
ml_env/.venv/bin/python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
ml_env/.venv/bin/python -m pip install ultralytics==8.4.222 trackastra==0.5.6 lap==0.5.14 numpy==2.5.4 pandas==3.1.2 scipy==1.18.1
export PY="$PWD/ml_env/.venv/bin/python" YOLO_CONFIG_DIR="$PWD/ml_env/ycfg" YOLO_OFFLINE=1
cd paramecium_tracker_v4_to_v6/design/ml_baseline
"$PY" -B arm_d_yolo.py tiles      # ~11 s
"$PY" -B arm_d_yolo.py train      # ~12 min GPU (idle machine)
"$PY" -B arm_d_yolo.py detect     # ~1.7 min GPU
"$PY" -B arm_d_yolo.py gate       # gate G1
"$PY" -B arm_d_yolo.py track      # T1, T2 (seconds, CPU)
"$PY" -B arm_d_yolo.py control    # ByteTrack on our detections
"$PY" -B arm_l_trackastra.py dt1ref
"$PY" -B arm_l_trackastra.py run  # ~4-5 min
"$PY" -B arm_d_yolo.py track_nomerge   # sensitivity record for the duplicate merge
"$PY" -B make_tables.py           # all generated tables in this folder
"$PY" -B crop_sheet.py
# optional: per-point tables of Fiji / TrackMate and the simple baseline (runs named fiji / simple fill their columns):
"$PY" -B import_teammate.py fiji <file.csv>     # gate M
"$PY" -B import_teammate.py simple <file.csv>   # gate M
"$PY" -B make_tables.py
```

Every script runs from `ml_baseline/` with `-B`. `YOLO_CONFIG_DIR` keeps the Ultralytics settings file inside
`ml_env/`, and `arm_d_yolo.py` turns its telemetry (`sync`) off. Importing ultralytics without `YOLO_CONFIG_DIR` set
recreates `%APPDATA%/Ultralytics/settings.json` with telemetry on; delete that file if it appears.
