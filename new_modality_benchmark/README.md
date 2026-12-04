# NUDT-MIRSDT transfer test

This folder tests the paramecium tracker on a different kind of video: thermal-infrared sequences from the
NUDT-MIRSDT small-target benchmark. The tracking logic is not changed and nothing is trained. Only the tracker's
size, distance and brightness settings are rescaled to the new targets.

Two versions were tested, each with one frozen setting and one test run:

- **V5** (`t2_final`), code in [`code/`](code/)
- **V7** (the final tracker, `r5_final_strong`), code in [`code_v7/`](code_v7/)

| Where to look | What it holds |
|---|---|
| [`../results/nudt_mirsdt/README.md`](../results/nudt_mirsdt/README.md) | V5 result: full comparison table, per-sequence results, error analysis, caveats |
| [`../results/nudt_mirsdt/V7/README.md`](../results/nudt_mirsdt/V7/README.md) | V7 result, next to V5 |
| [`STATUS.md`](STATUS.md) | Run log. Every frozen setting was written there before its test run |

## Headline result

| Version | SNR <= 3 (8 hard sequences): Pd | Fa | All 20 test sequences: Pd | Fa |
|---|---|---|---|---|
| V5 (`t2_final`) | 45.94 | 117.30 | 55.00 | 48.41 |
| V7 (`r5_final_strong`) | 47.45 | 128.72 | 60.73 | 53.20 |

- **Pd**: share of ground-truth targets that were detected, in %. Higher is better.
- **Fa**: false-alarm pixels per 100,000 image pixels. Lower is better.
- Read the two together. Flagging every pixel gives Pd 100 with a huge Fa. Flagging nothing gives Fa 0 with Pd 0.

Rank among 25 rows (the 24 published methods plus one of ours):

| Version | SNR <= 3: Pd | SNR <= 3: Fa | All 20: Pd | All 20: Fa |
|---|---|---|---|---|
| V5 | 8th | 23rd | 16th | 22nd |
| V7 | 8th | 24th | 13th | 22nd |

On the hard subset, both versions detect more targets than all 11 single-frame deep networks and 6 of the 8 classical
methods in the published table. Their weakness is false alarms. Most false pixels come from false tracks on changing
background clutter, above all in sequence 119.

![Pd vs Fa for V5, V7 and the 24 published methods](../results/nudt_mirsdt/V7/figures/nudt_pd_vs_fa_v5_v7.png)

## The benchmark

- **Data.** NUDT-MIRSDT: 120 sequences of 100 frames each, split into 80 training and 20 test sequences.
  - Backgrounds are real, static thermal-infrared scenes (8-bit).
  - One small synthetic target moves through each sequence, at most one per frame, at about 1 px per frame.
- **Test subsets.**
  - SNR <= 3 (hard): sequences 47, 56, 59, 76, 92, 101, 105, 119.
  - SNR > 3: sequences 85-91 and 93-97.
- **Ground truth.** The dataset's target-centre masks (`masks_centroid/`).
- **Scorer.** [`tools/nudt_score.py`](tools/nudt_score.py) is a line-by-line Python port of the DTUM evaluation code
  (`ShootingRules.py` and its pooling).
  - A target is found if any output pixel lies within 1 px (a 3 x 3 window) of a target pixel.
  - An output pixel is a false alarm if it lies more than 4 px (outside a 9 x 9 window) from every target pixel.
  - Counts are summed over all frames of a subset before dividing.
  - The port reproduces DTUM's published counts exactly: the per-sequence target counts and the threshold-0 result
    lines (hits, targets, false pixels) of all 20 test sequences. The check is
    [`tools/test_nudt_score.py`](tools/test_nudt_score.py).
- **Comparison.** The 24 published methods in Table 2 of the DeepPro paper (arXiv:2506.12766): 8 classical methods,
  11 single-frame deep networks and 5 multi-frame deep networks.
- **AUC** needs a continuous score map. The tracker's output is binary, so AUC is not reported.

## Protocol

Every setting was chosen on training sequences and written down before the single test run.

1. **Frame adapter** ([`tools/adapter.py`](tools/adapter.py)).
   - Subtract the sequence's median frame. The backgrounds are static, so this keeps the bright target and removes the
     scene.
   - Divide by the sequence's noise level (3-sigma-clipped standard deviation of the residual, at least 0.5 grey).
   - Multiply by a constant c and clip to 8-bit. c = min(20 / median target peak, 120 / 99th-percentile target peak),
     with peaks in noise units measured on the 80 training sequences, which gives c = 0.4545. This keeps targets
     below grey 128, because the tracker doubles intensities.
   - Write a full-frame ROI mask and an empty wall mask, so no channel-wall rules apply.
2. **Tuning set.** 20 of the 80 training sequences, picked by a fixed rule
   ([`tools/nudt_train_stats.py`](tools/nudt_train_stats.py)): 7 hard-like sequences (target present in fewer than 100
   frames, or median target mask area <= 23 px) and 13 others, each group evenly spaced by sequence number. The set
   is 1, 4, 7, 14, 17, 21, 27, 28, 34, 40, 41, 49, 52, 55, 63, 68, 70, 75, 83, 84.
3. **Target scales.** A calibration run with first guesses from training ground truth measured the target from the
   tracker's confident matches:

   | Scale | NUDT target | Paramecium video |
   |---|---|---|
   | A0, blob area | 18.0 px² | 38 px² |
   | L, body length (sqrt of A0) | 4.24 px | 6.16 px |
   | B0, brightness (doubled grey) | 18.0 | 26 |
   | v0, median speed | 1.07 px/frame | 6.48 px/frame |
   | v0_p95, 95th-percentile speed | 2.18 px/frame | 14.37 px/frame |

4. **Rescaling** ([`tools/p3lite.py`](tools/p3lite.py)). Only settings that are already config fields change:
   - area fields x A0 / A0_home;
   - distance fields x max(L / L_home, v0_p95 / v0_p95_home);
   - brightness fields x k x B0 / B0_home, where k is the one brightness factor that is tuned.

   Frame counts, ratios and weights keep their paramecium values. The minimum blob area is 2 px. The detector's
   tiny-blob ellipse filter is off, because an ellipse fit needs at least 5 outline points.
5. **Grid.** k in {0.5, 0.75, 1.0} with ghost cleaning on, then the best k with ghost cleaning off.
6. **Freeze rule, written in advance.** Highest Pd with Fa <= 3; if no setting meets the cap, the lowest Fa.
7. **Test.** One run on the 20 test sequences with the frozen setting.
   - Each tracked point that is a real detection is exported as the 8-connected blob, at the detector threshold, that
     contains it ([`tools/exporters.py`](tools/exporters.py)).
   - The exported binary masks are scored with the ported scorer.

Grid on the 20 tuning sequences:

| Run | k | Ghost cleaning | V5 Pd | V5 Fa | V7 Pd | V7 Fa |
|---|---|---|---|---|---|---|
| G1 | 0.5 | on | 62.47 | 38.21 | 81.79 | 79.75 |
| G2 | 0.75 | on | 61.11 | 33.53 | 77.89 | 69.43 |
| **G3 (frozen)** | **1.0** | **on** | **48.74** | **5.69** | **69.58** | **34.41** |
| G4 | 1.0 | off | 69.58 | 28.57 | 69.58 | 34.65 |

No setting reached Fa <= 3 for either version, so the rule took the lowest Fa: G3 for both.

Caveats, explained in the result READMEs:

- The setting used training labels (target statistics and a small grid). The classical baselines ran with default
  parameters; the deep baselines were trained on all 80 training sequences.
- The tracker is offline: it sees all 100 frames of a sequence.
- Exporting whole threshold blobs raises Fa. As a post-hoc diagnostic only (V5), exporting a 3 x 3 square per tracked
  point gives Pd 43.48 / Fa 5.60 on SNR <= 3 and Pd 53.90 / Fa 2.23 on all 20.

## The two tracker copies

| Folder | Version | Base variant | Overrides on top of the rescaled fields | Unit tests |
|---|---|---|---|---|
| [`code/`](code/) | V5 | `t2_final` | none | 89 |
| [`code_v7/`](code_v7/) | V7 | `r5_final_strong` | `offline_dim_cfg.track_residual = false` | 125 |

Both are copies of the tracker with a **port mode** added in `run_experiments.py`. The main tracker folders
([`../paramecium_tracker_v4_to_v6/`](../paramecium_tracker_v4_to_v6/) and
[`../paramecium_tracker_v7/`](../paramecium_tracker_v7/)) do not have port mode.

V7 runs with the residual dim-track stage off, as in the reported V7 run on the paramecium video. V7's other new
settings are switches, frame counts or quantities measured in body lengths, so they keep their paramecium values.

### What port mode does

- It is on when the environment variable `PORT_SPEC` points to a `port_spec.json`. Without it, the code runs in home
  mode, as on the paramecium video.
- It requires `TRACK_FRAMES`, `TRACK_RAW_FRAMES`, `DETECTOR_CONFIG` and `RUNS_DIR`. It refuses `FRAME_CACHE_DIR` and
  `LOAD_ONLINE`, and it runs only the variant `port`.
- It builds the variant `port` from the base variant named in the spec. It replaces only the fields the spec names
  (`cfg`, `ghost_cfg`, `stitch_cfg`, `rev_cfg`, and in `code_v7/` also `cluster_cfg` and `offline_dim_cfg`). An unknown
  field name is an error.
- It uses the frozen scales L and v0 from the spec instead of estimating them from the sequence.
- It checks that frames, raw frames, ROI mask and wall mask have the same shape.
- If a sequence has no confirmed detections, it writes empty output tables instead of stopping.

Guards for empty inputs (port mode only, or no effect on the paramecium video):

- Both copies: `ghost_trim.trim_ghosts` returns early on an empty table; an empty seed-reverse result keeps its
  columns; the reverse ghost trim is skipped when reverse tracking found no points.
- `code_v7/` adds two:
  1. Column types are restored after a stage concatenates with an empty table (pandas 3 turns the columns into
     objects otherwise).
  2. The ghost model (the background-vs-real HMM of ghost cleaning) is skipped when a sequence has too few samples to
     fit it.

### Checks on the paramecium video (frames 0-499)

- **V5.** The copy in home mode gives the same files as a reference run of the unmodified code. Port mode with the
  paramecium scales gives the same tables.
- **V7.** The copy in home mode gives exactly the same output as the unmodified V7 code. Only the source hash in
  `config_resolved.json` and a gzip header differ. Port mode with the paramecium scales gives the same run minus the
  residual dim-track stage (off by design): the 31 other output files are identical, and the point table is identical
  after removing the 96 residual tracks.

## Setup

### Python environment

The batch runners ([`tools/run_batch.py`](tools/run_batch.py) and [`tools/v7_port.py`](tools/v7_port.py)) start the
tracker with this folder's `.venv` Python if it exists (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python`
elsewhere), otherwise with the Python that runs them. Python 3.12.

```bash
cd new_modality_benchmark
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1 (PowerShell), source .venv/Scripts/activate (Git Bash)
python -m pip install -r ../requirements.txt tifffile==2026.11.26 matplotlib==3.11.2
```

- These are the package versions of the reported runs.
- `matplotlib` is needed only by the figure scripts.

Keep the environment active when running the tools.

### Data

Download NUDT-MIRSDT through the links in the DTUM repository README:
<https://github.com/TinaLRJ/Multi-frame-infrared-small-target-detection-DTUM>. The zip is about 1 GB
(1,027,614,117 bytes).

The tools use fixed paths relative to this folder; there is no environment variable for the data location.
`data/`, `runs/` and `.venv/` are not in git; `results/` holds six tracked working files (Known gaps 2).

```text
new_modality_benchmark/
  data/
    nudt/Sequence<N>/images/00001.png ... 00100.png   frames (from tools/extract_nudt.py)
    nudt/Sequence<N>/masks/                           full target masks
    nudt/Sequence<N>/masks_centroid/                  target-centre masks (the ground truth used for scoring)
    dtum_ref/train.txt                                list of the 80 training sequences (nudt_train_stats.py)
    dtum_ref/roc.txt                                  DTUM's published per-sequence result lines (test_nudt_score.py)
    adapted/nudt/n<N>/                                adapted frames n<N>_<i>.png, _roi_cropped/, adapter_meta.json
  results/
    nudt_train_stats.json                             tuning list and adapter constant c
    prepare_data.json                                 first-guess scales for the calibration config
    nudt_scale_calib.json                             measured scales, input to the config writers
  runs/                                               run outputs (see Outputs)
  .venv/
```

`results/` here is a working folder for intermediate files. The published tables are in
[`../results/nudt_mirsdt/`](../results/nudt_mirsdt/).

Unpack the zip (run from this folder):

```bash
python tools/extract_nudt.py path/to/NUDT-MIRSDT.zip data/nudt
```

It writes `images/`, `masks/` and `masks_centroid/` for every sequence and copies the zip's `train.txt` and
`test.txt` to `data/nudt/`. Add any third argument to also test the zip's checksums.

`nudt_train_stats.py` reads the training list from `data/dtum_ref/train.txt`, not from `data/nudt/`, so place a copy
there. `data/dtum_ref/roc.txt` holds DTUM's published per-sequence result lines; only the scorer check
`test_nudt_score.py` reads it.

The run records of the reported NUDT runs (`runs/nudt/`, `runs/nudt_v7/`) are GitHub Release assets of this
repository.

## Running

Run every command from `new_modality_benchmark/` with the environment active.

### Rescore a finished run

The scorer needs only the dataset and a folder of exported masks:

```bash
python tools/nudt_score.py --data data/nudt --pred runs/nudt/TEST_FROZEN/_pred --seqs test --out rescore.json
```

It prints the pooled Pd and Fa for all 20 test sequences (`all`), the SNR <= 3 subset (`snr_le3`) and the SNR > 3
subset (`snr_gt3`). `--seqs` also takes comma-separated sequence numbers. A missing mask file counts as an empty
output.

### Frozen test runs

```bash
# V5: code/ with configs/nudt/FROZEN -> runs/nudt/TEST_FROZEN/
python tools/run_eval.py nudt FROZEN test TEST_FROZEN

# V7: code_v7/ with configs/nudt_v7/FROZEN -> runs/nudt_v7/TEST_FROZEN/
python tools/v7_port.py run FROZEN test TEST_FROZEN
```

Arguments:

```text
run_eval.py   <dataset> <config label> <set> <run label> [workers]
v7_port.py run          <config label> <set> <run label> [workers]
```

| Argument | Meaning |
|---|---|
| `dataset` | `nudt` (reads `configs/nudt/`) |
| `config label` | a folder under `configs/nudt/` (V5) or `configs/nudt_v7/` (V7) |
| `set` | `tuning` (the 20 training sequences), `test` (the 20 test sequences) or comma-separated sequence numbers |
| `run label` | output folder name under `runs/nudt/` (V5) or `runs/nudt_v7/` (V7) |
| `workers` | parallel tracker processes, default 10 |

Each command starts one tracker process per sequence (time limit 30 minutes each), then exports and scores the
results and writes `eval.json`. It exits with status 1 if any sequence fails, and prints the end of that sequence's
log. The reported test runs took 11.2 s (V5) and 15.6 s (V7) of wall time for 2,000 frames, on a CPU with 16 logical
cores.

`v7_port.py` sets the V7 environment for each process: `RECORD_SHAPE=1`, `PATCH_SCALE_FREE=1`, `FAST2=1`, and
`SCENE_SCALE_JSON` = the config's `scene_scale_v7.json` (the frozen L and v0).

### Tuning runs

```bash
python tools/run_eval.py nudt calib tuning calib                 # V5 calibration run (first-guess scales)
python tools/run_eval.py nudt G_k1.0_gh1 tuning G_k1.0_gh1       # one V5 grid point
python tools/v7_port.py run G_k1.0_gh1 tuning G_k1.0_gh1         # one V7 grid point
```

The table builders expect the run labels to equal the config labels (`calib`, `G_k0.5_gh1`, `G_k0.75_gh1`,
`G_k1.0_gh1`, `G_k1.0_gh0`). The calibration run's `eval.json` holds the measured target scales in its `scale` field.

### Rebuilding the configs

The configs are already in [`configs/`](configs/). To rebuild one:

```bash
python tools/make_configs.py nudt calib first_guess 1.0 1                       # V5, scales from results/prepare_data.json
python tools/make_configs.py nudt G_k1.0_gh1 results/nudt_scale_calib.json 1.0 1    # V5
python tools/v7_port.py make G_k1.0_gh1 results/nudt_scale_calib.json 1.0 1         # V7
```

Arguments: `<label> <scales JSON> <k> <ghost cleaning 0|1>`. The scales JSON needs top-level keys `A0`, `L`, `B0`,
`v0` and `v0_p95`.

### Tests and checks

```bash
cd code
python -m unittest discover -s . -p "test_*.py"     # 89 tests
cd ../code_v7
python -m unittest discover -s . -p "test_*.py"     # 125 tests
cd ..
python tools/test_nudt_score.py    # scorer vs DTUM's published lines; needs data/nudt and data/dtum_ref/roc.txt
python tools/smoke.py              # blank sequence and one synthetic moving spot through the V5 runner; no data needed, exits 1 on failure
```

Source digests of the two tracker copies, as recorded in [`results/frozen_src_digest.txt`](results/frozen_src_digest.txt)
(sha256 over `src/*.py` + `run_experiments.py` with LF line endings, the same method as `src_digest()`):

```bash
python -c "import hashlib,pathlib,sys; d=pathlib.Path(sys.argv[1]); h=hashlib.sha256(); [h.update(f.name.encode()+b'\0'+f.read_bytes().replace(b'\r\n',b'\n')) for f in sorted((d/'src').glob('*.py'))+[d/'run_experiments.py']]; print(h.hexdigest())" code
```

The files `tools/test_*.py` are plain scripts, not unittest modules: run them directly, not through unittest
discovery.

## Outputs

One run folder per command, `runs/nudt/<run label>/` (V5) or `runs/nudt_v7/<run label>/` (V7):

| Path | Contents |
|---|---|
| `n<N>/run.log` | Tracker log of sequence N |
| `n<N>/comparison.csv` | Tracker summary of the sequence (tracks, points, timing) |
| `n<N>/port/` | Tracker tables: `all_track_points.csv`, `online_points.csv.gz`, `track_statistics.csv`, `ghost_segments.csv`, `scene_scale.json` and others |
| `_pred/Sequence<N>/00001.png ... 00100.png` | Exported binary masks, the input to the scorer |
| `batch_timing.json` | Exit code and seconds per sequence, wall time, summed process time |
| `eval.json` | `cfg`, `batch`, `scale` (target scales pooled over the run) and `eval` |

`eval` holds `pooled` (all sequences of the run), `snr_le3` (test set only), `per_sequence` (false pixels, hits,
targets, image pixels), `exported_px`, and `coverage_2px` (share of targets with a tracked point within 2 px). In
`pooled` and `snr_le3`, `Pd_x1e2` is Pd in % and `Fa_x1e5` is Fa per 100,000 pixels.

## configs/

| Folder | Contents |
|---|---|
| `nudt/calib/` | V5 calibration config: first-guess scales, k 1.0, ghost cleaning on |
| `nudt/G_k<k>_gh<0/1>/` | V5 grid points: measured scales, brightness factor k, ghost cleaning off (0) or on (1) |
| `nudt/FROZEN/` | V5 frozen setting; the same files as `G_k1.0_gh1/` |
| `nudt_v7/G_k<k>_gh<0/1>/` | V7 grid points; same rescaled fields as V5, plus `scene_scale_v7.json` (frozen L and v0) |
| `nudt_v7/FROZEN/` | V7 frozen setting; the same files as `G_k1.0_gh1/`, plus `frozen.json` (which grid run was frozen, and the rule) |
| `nudt_v7/home/` | `scene_scale_r5_v4.json`: paramecium-video scales, used as `SCENE_SCALE_JSON` in the V7 home-mode check |
| `nudt_v7/home_roundtrip/` | V7 port config built from the paramecium scales, for the port-mode check on the paramecium video |

Every config folder has:

- `detector.json`: the full detector settings (the V5 and V7 frozen detectors are identical);
- `port_spec.json`: base variant, ghost cleaning on/off, the rescaled fields, the frozen L and v0, and a `provenance`
  block with the scales, k and the three factors (area, distance, brightness).

## tools/

Scripts whose names start with `_` use paths relative to the working directory; run them from this folder. The
others locate this folder from their own file location (`extract_nudt.py` takes its paths as arguments).

| File | Purpose |
|---|---|
| **Data and settings** | |
| `extract_nudt.py` | Unpack frames and masks from the NUDT-MIRSDT zip into `data/nudt/` |
| `nudt_train_stats.py` | Training-only statistics: tuning-set rule, adapter constant c, centroid alignment; writes `results/nudt_train_stats.json` |
| `adapter.py` | Frame adapter: median background, noise normalisation, 8-bit output, full-frame ROI and wall masks |
| `prepare_data.py` | Adapt the tuning and test sequences into `data/adapted/nudt/`; write first-guess scales to `results/prepare_data.json` |
| `p3lite.py` | Rescaling rule: paramecium scales to dataset scales; builds `detector.json` and `port_spec.json` |
| `make_configs.py` | Command-line config writer for V5 (`configs/nudt/<label>/`) |
| **Running and scoring** | |
| `run_batch.py` | V5 batch driver: one `code/` process per sequence, in parallel, with a time limit and a timing log |
| `run_eval.py` | V5: run a config on a sequence set, then export, score and write `eval.json` |
| `v7_port.py` | V7: config writer (`make`) and batch runner with scoring (`run`) for `code_v7/` |
| `exporters.py` | Turn tracked points into binary masks for the scorer |
| `evaluate.py` | Export, score, 2-px coverage and pooled target scales for a run |
| `nudt_score.py` | The scorer (port of DTUM's `ShootingRules.py` and pooling), with a command line |
| **Checks** | |
| `test_nudt_score.py` | Scorer check against DTUM's published threshold-0 lines; also scores the ground truth fed back as output |
| `test_p3lite.py` | Round trip: the paramecium scales reproduce the paramecium detector file and the `t2_final` settings |
| `smoke.py` | Blank and one-spot synthetic sequences through the V5 runner |
| `compare_runs.py` | Compare two run folders file by file (tables to a tolerance of 1e-9) |
| `v7_home_w1.sh` | V7 check on frames 0-499 of the paramecium video, in home mode or port mode |
| **Tables and figures** | |
| `fill_results.py` | Fill our row into the comparison template and compute ranks |
| `make_figures.py` | Pd-vs-Fa figure and test-frame overlays |
| `make_nudt_package.py` | Build the V5 result tables and figures (published in `../results/nudt_mirsdt/`) |
| `make_nudt_v7_package.py` | Build the V7 result tables and figure (published in `../results/nudt_mirsdt/V7/`) |
| **Diagnostics (not results)** | |
| `diag_sensitivity.py` | Post-hoc diagnostic: score a 3 x 3 square per tracked point instead of the threshold blob |
| `_diag_det.py` | Per tuning sequence: share of targets found by the detector alone vs by the tracker |
| `_diag_nudt.py` | Per-sequence table of a run: Pd, Fa, false pixels next to the target vs elsewhere |
| `_diag_stage.py` | Per sequence: coverage after online tracking vs final, ghost and duplicate removals |
| `_nudt_report_data.py` | Per-sequence numbers of the V5 test run |
| `_probe_nudt.py` | Training-set probe: temporal vs spatial background, target peak over noise, frame-to-frame change |
| `_timings.py` | Sum `batch_timing.json` over all runs |

Several tools also contain branches for a second dataset (the ISBI 2012 particle tracking challenge). That test is
not reported; of its helpers only `isbi_score.py` and `isbi_rebuild.py` are kept, because other tools import them.

## Known gaps

1. `tools/isbi_score.py` and `tools/isbi_rebuild.py` belong to the ISBI 2012 test, which is not reported. They are kept
   only because `exporters.py` and `evaluate.py` import them; the NUDT commands do not call them.
2. `results/` in this folder holds the working files the tools read (`nudt_train_stats.json`, `prepare_data.json`,
   `nudt_scale_calib.json`, `nudt_gt_counts.json`, `results_nudt_mirsdt.csv`, `frozen_src_digest.txt`). The published
   tables are in [`../results/nudt_mirsdt/`](../results/nudt_mirsdt/).
3. The batch runners use `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` inside this folder if one exists,
   otherwise the Python that runs them.
4. `v7_home_w1.sh` reads the paramecium frames from a folder outside this repository (variable `H`).
   `test_p3lite.py` needs a reference paramecium run in `runs/home/W1_ref/t2_final/`. `compare_runs.py` needs both
   folder arguments; its default reference path does not exist.
5. `make_nudt_package.py` and `make_nudt_v7_package.py` write to `NUDT_result/` in this folder; the published copy of
   those tables is [`../results/nudt_mirsdt/`](../results/nudt_mirsdt/).

## Related folders

- [`../paramecium_tracker_v4_to_v6/`](../paramecium_tracker_v4_to_v6/): the V4-V6 tracker (V5 = alias `v5`), without
  port mode.
- [`../paramecium_tracker_v7/`](../paramecium_tracker_v7/): the V7 tracker (alias `v7`), without port mode.
- [`../results/nudt_mirsdt/`](../results/nudt_mirsdt/): published tables and figures of this test.
