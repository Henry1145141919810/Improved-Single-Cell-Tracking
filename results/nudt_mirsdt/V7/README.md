# NUDT-MIRSDT with V7: result

The final tracker V7 (`r5_final_strong`) was run on the NUDT-MIRSDT test set with the same protocol as the V5 run in
`../README.md`: the same rescaled settings, tuning set, grid and freeze rule, frozen before a single test run. The V5
result is unchanged.

## 1. At a glance

| | SNR <= 3 (8 hard sequences) | All 20 test sequences |
|---|---|---|
| V7: Pd (higher is better) | **47.45** (251 of 529 targets) | **60.73** (1,050 of 1,729) |
| V7: Fa (lower is better) | **128.72** | **53.20** |
| V7 rank among 25 rows (24 published + V7), Pd / Fa | 8th / 24th | 13th / 22nd |
| V5, for reference: Pd / Fa (rank) | 45.94 (8th) / 117.30 (23rd) | 55.00 (16th) / 48.41 (22nd) |

- On the 12 easier sequences V7 reaches Pd 66.58 at Fa 3.35 (V5: 59.00 at 2.94). That subset is not a published column.
- **Detection on the hard subset** is still above all 11 single-frame deep networks and 6 of the 8 classical methods.
  Only SRSTT, 4D-TR and the 5 multi-frame deep networks are higher.
- **Gains** come from more complete tracks on the target. Pd rises in 56 (44 to 71), 88 (53 to 100), 90 (72 to 99),
  87 (92 to 100) and 91 (91 to 100).
- **Losses** are more false tracks on clutter. Separate false pixels rise from 55,788 to 62,089: in 92 (0 to 2,143),
  101 (9,301 to 10,876), 119 (45,804 to 47,813; 33 tracks instead of 18), 56 and 85.
- **Unchanged:** 93-96 are still too faint (no output), and the target in 76 and 101 is still missed.

## 2. Protocol

Full record: [`new_modality_benchmark/STATUS.md`](../../../new_modality_benchmark/STATUS.md), section "V7 on NUDT-MIRSDT".
- **Code:** [`new_modality_benchmark/code_v7/`](../../../new_modality_benchmark/code_v7/), the shipped V7 code plus the same port mode as the V5 run. V5 needed guards for empty
  inputs; V7 needed two more: numeric dtypes restored after empty concatenations, and the ghost model skipped when a
  sequence has too few samples.
- **Home-video checks:** in home mode the code reproduces the shipped V7 exactly on frames 0-499. In port mode with
  home scales it reproduces the same run, apart from the residual stage, which is switched off by design.
- **Settings:**
  - P3-lite rescaling unchanged. The detector and every rescaled field are identical to the V5 G3 setting.
  - V7's new settings are switches, frame counts or quantities in body lengths, so they keep their home values.
  - Base variant `r5_final_strong`, with the residual dim-track stage off, as in the reported V7 result.
  - Environment as in round 5: RECORD_SHAPE=1, PATCH_SCALE_FREE=1, and SCENE_SCALE_JSON pointing to the frozen L.
- **On 1-target sequences** the dim-cell model has too few samples, so it builds no bridges. The ghost model, reverse
  tracking and soft stitching run as at home.
- **Tuning grid (20 training sequences):**

| Run | k | Ghost cleaning | Pd | Fa |
|---|---|---|---|---|
| G1 | 0.5 | on | 81.79 | 79.75 |
| G2 | 0.75 | on | 77.89 | 69.43 |
| **G3 (frozen)** | **1.0** | **on** | **69.58** | **34.41** |
| G4 | 1.0 | off | 69.58 | 34.65 |

- **Freeze:** no run reached Fa <= 3.0, so the rule took the lowest Fa (G3).
- **Runtime:** the test run took 15.6 s wall and 107.9 s CPU for 2,000 frames (54 ms CPU per frame). V5 took 11.2 s
  wall and 88.9 s CPU.

## 3. Caveats

These are the same as for V5:
- Our settings used training labels (target statistics and a small grid).
- Our runs see all 100 frames of a sequence.
- The export writes whole threshold blobs, which raises Fa.

## 4. Files

| File | Content |
|---|---|
| `table_main_published_plus_v5_v7.csv` | The 24 published rows plus V5 and V7, with ranks |
| `table_per_sequence_v7.csv` | Per test sequence, plus pooled rows |
| `table_tuning_grid_v7.csv` | The tuning grid |
| `table_runtime_v7.csv` | Runtimes |
| `figures/nudt_pd_vs_fa_v5_v7.png` | Pd vs Fa against the published rows, both of our rows |
| `run_records/nudt_v7_test/` (release asset `run_records.zip`) | Raw outputs, masks, `eval.json`, `batch_timing.json` |
| [`new_modality_benchmark/configs/nudt_v7/FROZEN/`](../../../new_modality_benchmark/configs/nudt_v7/FROZEN/) | Frozen settings |
| [`new_modality_benchmark/tools/make_nudt_v7_package.py`](../../../new_modality_benchmark/tools/make_nudt_v7_package.py) | Rebuilds this folder |
