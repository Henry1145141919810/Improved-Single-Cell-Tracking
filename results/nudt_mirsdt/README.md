# NUDT-MIRSDT infrared benchmark: process and result

The paramecium tracker was run, unchanged except for rescaled settings, on the NUDT-MIRSDT infrared small-target benchmark. Its result was placed in the published comparison table of 24 methods.

## 1. At a glance

| | SNR <= 3 (8 hard sequences) | All 20 test sequences |
|---|---|---|
| Ours: Pd (higher is better) | **45.94** (243 of 529 targets) | **55.00** (951 of 1,729) |
| Ours: Fa (lower is better) | **117.30** | **48.41** |
| Our rank among 25 rows, Pd | 8th | 16th |
| Our rank among 25 rows, Fa | 23rd | 22nd |

- **Detection on the hard subset** is our strength. Ours is above all 11 single-frame deep networks and 6 of the 8 classical methods; only SRSTT, 4D-TR and the 5 multi-frame deep networks are higher.
- **False alarms** are our weakness. 87% of the false pixels (55,788 of 64,051) come from false tracks on changing background clutter in three hard sequences (119, 101, 76). The rest are edges of correctly found target blobs.
- **On the 12 easier sequences**, our false-alarm rate is 2.94 at Pd 59.00. That subset is not a published column.

## 2. Benchmark and metrics

- **Data:**
  - The NUDT-MIRSDT test set: 20 sequences x 100 frames of thermal infrared video (161-261 x 233-379 px, 8-bit).
  - Backgrounds are real and static. One synthetic target moves through each sequence (0 or 1 per frame, moving about 1 px/frame).
  - The hard subset is the 8 sequences with SNR <= 3, where the target is at most about 3 times the background's normal variation: 47, 56, 59, 76, 92, 101, 105, 119.
- **Ground truth:** the dataset's target-centre masks (`masks_centroid/`), as used by the published evaluation.
- **Pd (x1e-2):** targets found / all targets x 100. A target is found if any output pixel lies within 1 px of its centre.
- **Fa (x1e-5):** false-alarm pixels per 100,000 image pixels. An output pixel is false if it lies more than 4 px from every target centre. It counts pixels, not objects. In this test, Fa 117 is about 77 false pixels per frame; Fa 3 is about 2.
- **Reading them:** read Pd and Fa together. Flagging everything gives Pd 100 with a huge Fa; flagging nothing gives Fa 0 with Pd 0. Good methods have high Pd and low Fa.
- **AUC:** needs a continuous score map. Our output is binary, so it is n/a.

## 3. Process

Every setting was chosen on training data and written down before the single test run.

1. **Downloads.** The NUDT-MIRSDT zip (1,027,614,117 bytes, complete) and DTUM's scoring code.
2. **Scorer.** A line-by-line port of DTUM's `ShootingRules.py`, with DTUM's pooling.
   - It reproduces DTUM's published per-sequence target counts (529 / 1,729) and pixel totals (52,604,700 / 132,309,100).
   - It also reproduces DTUM's threshold-0 lines (hits, targets, false pixels) for all 20 test sequences exactly.
   - Feeding the ground truth back in gives Pd 100, Fa 0.
3. **Tracker code frozen.** `t2_final` was copied to `code/` (source digest `d89bc759...`). The only additions are a "port mode" and guards for empty inputs; the home paramecium run is unchanged (checked file for file).
4. **Frame adapter.**
   - Each frame minus the sequence's median frame keeps the bright target and removes the static background.
   - The result is divided by the sequence's noise level (3-sigma-clipped standard deviation, floor 0.5 grey) and multiplied by c = 0.4545. c was set on training targets so that they stay below grey 128.
5. **Tuning set.** 20 of the 80 training sequences, fixed by a rule before any run: 7 hard-like (small target or target missing in some frames) and 13 others, evenly spaced. The set is 1, 4, 7, 14, 17, 21, 27, 28, 34, 40, 41, 49, 52, 55, 63, 68, 70, 75, 83, 84.
6. **Calibration.**
   - A first run, with size, brightness and speed guessed from training ground truth, measured the target's scales: cleaned blob area A0 18.0 px^2, brightness B0 18.0, speed v0 1.07 px/frame (95th percentile 2.18).
   - The home video's values are A0 38, B0 26, v0 6.5.
7. **Rescaling.** Only settings that are already config fields were rescaled:
   - area by 18 / 38;
   - distances by the larger of the body-size and speed ratios;
   - brightness thresholds by k x 18 / 26, where k is the tuning knob.

   The minimum blob area is 2 px. The detector's tiny-blob ellipse filter is off, because the ellipse fit needs at least 5 outline points. There are no wall rules.
8. **Grid (section 5).** Brightness knob k in {0.5, 0.75, 1.0} with ghost trimming on, plus the best k with ghost trimming off.
9. **Freeze.** Rule fixed in advance: highest Pd with Fa <= 3.0, else the lowest Fa. No run met the cap, so G3 (k 1.0, ghost trimming on) was frozen and written down.
10. **Test run.** Once, on the 20 test sequences.
    - Each tracked point is exported as the connected blob that contains it, at the detection threshold (rule fixed in the plan).
    - The exported masks are scored with the ported scorer.
11. **Check.** The scorer, the export (0 pixel differences), the frame mapping and every number here were re-derived with separate code; no error was found. The pre-freeze tuning runs were re-run on the frozen code with byte-identical outputs.

## 4. Outcome

### 4.1 Full table

Published rows: DeepPro, arXiv 2506.12766, Table 2. Pd x1e-2 (higher is better); Fa x1e-5 (lower is better).

| Group | Method | SNR<=3 Pd | SNR<=3 Fa | All 20 Pd | All 20 Fa | All 20 AUC |
|---|---|---|---|---|---|---|
| classical | MSLSTIPT | 4.16 | 21.70 | 18.97 | 15.37 | 0.9404 |
| classical | IMNN-LWEC | 0.00 | 7.22 | 26.43 | 10.74 | 0.6734 |
| classical | SRSTT | 69.94 | 6.12 | 90.63 | 3.35 | 0.9989 |
| classical | 4DST-BTMD | 41.58 | 23.45 | 44.77 | 74.95 | 0.8488 |
| classical | STRL-LBCM | 5.48 | 85.53 | 19.03 | 34.05 | 0.5972 |
| classical | 4D-TR | 55.77 | 2.55 | 55.70 | 3.19 | 0.9946 |
| classical | 4D-TT | 24.95 | 1.67 | 30.89 | 3.21 | 0.8287 |
| classical | NFTDGSTV | 1.51 | 32.31 | 13.77 | 35.32 | 0.8613 |
| single-frame deep | ACM | 7.75 | 22.88 | 51.53 | 17.52 | 0.9298 |
| single-frame deep | ALCNet | 3.97 | 37.10 | 52.57 | 25.50 | 0.8435 |
| single-frame deep | Res-UNet | 15.83 | 30.32 | 63.27 | 40.83 | 0.9198 |
| single-frame deep | DNA-Net | 23.74 | 19.23 | 67.38 | 15.07 | 0.8843 |
| single-frame deep | ISNet | 17.96 | 8.53 | 65.99 | 19.25 | 0.9123 |
| single-frame deep | UIUNet | 15.12 | 17.46 | 61.25 | 14.42 | 0.9436 |
| single-frame deep | AGPCNet | 31.76 | 176.38 | 55.47 | 85.56 | 0.9443 |
| single-frame deep | MSHNet | 2.46 | 78.07 | 36.78 | 41.91 | 0.7966 |
| single-frame deep | SCTransNet | 23.63 | 122.24 | 62.81 | 74.20 | 0.9320 |
| single-frame deep | RPCANet | 30.06 | 81.21 | 61.13 | 41.28 | 0.8694 |
| single-frame deep | ILNet | 17.39 | 55.89 | 57.90 | 34.09 | 0.7572 |
| multi-frame deep | Res-UNet+DTUM | 91.68 | 2.37 | 97.46 | 3.00 | 0.9967 |
| multi-frame deep | STDMANet | 92.82 | 2.88 | 96.59 | 3.40 | 0.9908 |
| multi-frame deep | Res-U+RFR | 79.39 | 4.15 | 93.35 | 1.95 | 0.9657 |
| multi-frame deep | DQAligner | 81.29 | 0.37 | 94.22 | 0.15 | 0.9419 |
| multi-frame deep | DeepPro | 95.84 | 0.52 | 98.50 | 0.72 | 0.9973 |
| **ours (no learned weights)** | **Ours** | **45.94** | **117.30** | **55.00** | **48.41** | n/a |

### 4.2 Our rank

| Column | Among all 25 | Within classical (8 + ours) | Within single-frame deep (11 + ours) | Within multi-frame deep (5 + ours) |
|---|---|---|---|---|
| SNR<=3 Pd | 8th | 3rd (below SRSTT, 4D-TR) | 1st | 6th (last) |
| SNR<=3 Fa | 23rd | 9th (last) | 10th | 6th (last) |
| All 20 Pd | 16th | 3rd (below SRSTT, 4D-TR) | 9th | 6th (last) |
| All 20 Fa | 22nd | 8th (only 4DST-BTMD higher) | 10th | 6th (last) |

### 4.3 Our counts

| Subset | Targets found / total | Pd | False px: total | on true-target blobs | separate false tracks | Image px | Fa |
|---|---|---|---|---|---|---|---|
| SNR <= 3 (published column) | 243 / 529 | 45.94 | 61,705 | 5,917 | 55,788 | 52,604,700 | 117.30 |
| SNR > 3 (not published) | 708 / 1,200 | 59.00 | 2,346 | 2,346 | 0 | 79,704,400 | 2.94 |
| All 20 (published column) | 951 / 1,729 | 55.00 | 64,051 | 8,263 | 55,788 | 132,309,100 | 48.41 |

### 4.4 Per test sequence

| Seq | Subset | Found / targets | Pd | False px (on true blob / separate) | Fa | Our tracks | Online s | Process s |
|---|---|---|---|---|---|---|---|---|
| 47 | SNR<=3 | 68 / 79 | 86.08 | 162 (162 / 0) | 1.98 | 1 | 1.5 | 4.3 |
| 56 | SNR<=3 | 18 / 41 | 43.90 | 28 (28 / 0) | 0.54 | 1 | 2.2 | 5.1 |
| 59 | SNR<=3 | 49 / 67 | 73.13 | 177 (177 / 0) | 2.82 | 1 | 1.1 | 3.9 |
| 76 | SNR<=3 | 0 / 56 | 0.00 | 683 (0 / 683) | 18.21 | 2 | 1.6 | 4.6 |
| 92 | SNR<=3 | 30 / 100 | 30.00 | 0 | 0.00 | 1 | 2.3 | 5.0 |
| 101 | SNR<=3 | 0 / 90 | 0.00 | 9,301 (0 / 9,301) | 140.82 | 4 | 2.2 | 5.2 |
| 105 | SNR<=3 | 53 / 53 | 100.00 | 810 (810 / 0) | 12.95 | 1 | 1.6 | 4.3 |
| 119 | SNR<=3 | 25 / 43 | 58.14 | 50,544 (4,740 / 45,804) | 542.12 | 18 | 4.6 | 9.0 |
| 85 | SNR>3 | 100 / 100 | 100.00 | 46 (46 / 0) | 0.77 | 1 | 1.4 | 4.2 |
| 86 | SNR>3 | 100 / 100 | 100.00 | 1,428 (1,428 / 0) | 17.48 | 1 | 1.9 | 4.6 |
| 87 | SNR>3 | 92 / 100 | 92.00 | 254 (254 / 0) | 3.44 | 1 | 1.0 | 4.3 |
| 88 | SNR>3 | 53 / 100 | 53.00 | 55 (55 / 0) | 0.78 | 1 | 1.1 | 4.3 |
| 89 | SNR>3 | 100 / 100 | 100.00 | 58 (58 / 0) | 1.29 | 1 | 1.2 | 4.2 |
| 90 | SNR>3 | 72 / 100 | 72.00 | 174 (174 / 0) | 2.87 | 1 | 1.0 | 4.1 |
| 91 | SNR>3 | 91 / 100 | 91.00 | 269 (269 / 0) | 3.21 | 1 | 1.3 | 4.3 |
| 93 | SNR>3 | 0 / 100 | 0.00 | 0 | 0.00 | 0 | 1.0 | 3.8 |
| 94 | SNR>3 | 0 / 100 | 0.00 | 0 | 0.00 | 0 | 0.9 | 3.7 |
| 95 | SNR>3 | 0 / 100 | 0.00 | 0 | 0.00 | 0 | 0.8 | 3.5 |
| 96 | SNR>3 | 0 / 100 | 0.00 | 0 | 0.00 | 0 | 0.8 | 3.6 |
| 97 | SNR>3 | 100 / 100 | 100.00 | 62 (62 / 0) | 0.81 | 1 | 0.7 | 2.9 |

### 4.5 What the per-sequence results show

- **Works:** 11 sequences have a single clean track on the target at Pd 53-100: 47, 59, 105, 85-91 and 97.
- **Partial:** in 56 and 92 the one track covers only part of the target's path (Pd 44 and 30).
- **Clutter:** 119 (18 false tracks), 101 (4) and 76 (2) follow changing background clutter. These three produce every separate false pixel. In 101 and 76 the real target is also missed.
- **Too faint:**
  - In 93-96 the target is only 2-5 grey levels above the static background after subtraction, below the frozen thresholds, so there is no output.
  - NUDT's "SNR" measures contrast against local spatial clutter, so these four count as easy sequences.
- **Large targets:** where the target's blob reaches more than 4 px from its centre (86: 1,428 px; 105: 810 px), those pixels count as false alarms even though the target is found.

Figures: `figures/nudt_pd_vs_fa.png` (Pd vs Fa against all 24 published rows) and `figures/nudt_overlays.png` (a hit, clutter, and a miss).

## 5. Tuning grid (20 training sequences)

| Run | k | Ghost trimming | Pd | Fa | Found / targets | False px | Targets with an output point within 2 px |
|---|---|---|---|---|---|---|---|
| Calibration (first-guess scales) | 1.0 | on | 63.11 | 35.13 | 1,199 / 1,900 | 45,405 | 55.8% |
| G1 | 0.5 | on | 62.47 | 38.21 | 1,187 / 1,900 | 49,389 | 55.1% |
| G2 | 0.75 | on | 61.11 | 33.53 | 1,161 / 1,900 | 43,333 | 53.8% |
| **G3 (frozen)** | **1.0** | **on** | **48.74** | **5.69** | **926 / 1,900** | **7,359** | **42.5%** |
| G4 | 1.0 | off | 69.58 | 28.57 | 1,322 / 1,900 | 36,932 | 61.9% |

No run reached Fa <= 3.0, so the rule took the lowest Fa (G3). The plan's 80% coverage check was not met by any run. Following the plan's fallback, polarity, gain and minimum blob area were rechecked on training data; the misses are faint targets, not a setup error.

## 6. Runtime

Windows 11, 16 logical cores, 31 GB RAM, CPU only. One tracker process per sequence, 10 in parallel.

| Run | Frames | Wall | CPU (sum over processes) | CPU per frame |
|---|---|---|---|---|
| Calibration (tuning) | 2,000 | 19.7 s | 104.2 s | 52 ms |
| G1 (tuning) | 2,000 | 21.0 s | 94.5 s | 47 ms |
| G2 (tuning) | 2,000 | 17.3 s | 95.7 s | 48 ms |
| G3 (tuning) | 2,000 | 10.3 s | 74.7 s | 37 ms |
| G4 (tuning) | 2,000 | 11.9 s | 72.1 s | 36 ms |
| **Test run (frozen G3)** | **2,000** | **11.2 s** | **88.9 s** | **44 ms** |
| **Total** | 12,000 | **91.4 s** | **530.1 s (8.8 min)** | - |

On the test run, each sequence took 2.9-9.0 s for the whole process, including Python start-up and the offline stages. The online tracking pass took 0.7-4.6 s per 100 frames (7-46 ms per frame). Export plus scoring of the 2,000 test frames took about 13 s.

## 7. Caveats

- **Tuning used labels.** Our setting was chosen with ground truth on 20 training sequences (no learned weights). The classical baselines ran with default parameters; the deep baselines were trained on all 80 training sequences.
- **Offline vs causal.** Our runs see all 100 frames. Res-UNet+DTUM is causal (current plus 4 earlier frames); DeepPro uses 40-frame windows.
- **Export rule.** The rule, fixed in the plan, writes whole threshold blobs, which total 2.17 times the tracker's own detection area. As a post-hoc diagnostic only, not a result, exporting a 3x3 square per tracked point gives Pd 43.48 / Fa 5.60 on SNR <= 3 and Pd 53.90 / Fa 2.23 on all 20.
- **Home values kept.** Most ghost-trimming fields kept their paramecium values (for example a "still" speed of 1.5 px/frame), as did the output filter's minimum of 5 real points. Ghost trimming removes some slow real targets: on training sequence 40 it cut correct detections from 96% to 41% of frames.
- **No changes after scoring.** No setting or export rule was changed after the test run.

## 8. Files in this folder

- `table_main_published_plus_ours.csv`: section 4.1, with our ranks.
- `table_per_sequence.csv`: section 4.4, plus pooled rows.
- `table_tuning_grid.csv`: section 5.
- `table_runtime.csv`: section 6.
- `figures/`: the two NUDT figures.

Source records:
- `run_records/nudt_v5_test/` in the release asset `run_records.zip`: raw outputs, masks, `eval.json`, `batch_timing.json`.
- [`new_modality_benchmark/configs/nudt/FROZEN/`](../../new_modality_benchmark/configs/nudt/FROZEN/): the frozen settings.
- [`new_modality_benchmark/STATUS.md`](../../new_modality_benchmark/STATUS.md): the timeline; the setting was written there before the test run.
- [`new_modality_benchmark/tools/`](../../new_modality_benchmark/tools/): the scorer, adapter, exporter and table builders (`make_nudt_package.py` writes these tables).
