# 99-run robustness study (report Section 6.5, Results C; Table 9; Figure 6)

Before (V5) vs after (V7) the dimensionless formulation, on the full 2,067-frame video, with no retuning.

| File | Content |
|---|---|
| `results_all_suites.csv` | One row per run (99 runs): suite, system, perturbed axis, factor, track structure, layer-1 join count, Jaccard index and span drift |
| `fig_dimensionless_robustness_ab.pdf` / `.png` | The three-panel figure (report Figure 6) |
| `run_dimensionless_robustness_ab.py` | Script that ran the three suites and drew the figure |
| `robustness_report_zh.md` | Full per-run tables and notes (in Chinese) |

Suites:
1. `S1_param_perturb`: cost gate, spatial/scale parameters, and both jointly changed by ±10/20/30%, on identical pre-stitch fragments.
2. `S2_resolution_rescale`: coordinates, areas and masks rescaled by 0.7-1.3×.
3. `S3A_ghost_brightness`, `S3B_ghost_bright_and_scale`: ghost pruning under brightness drift, and brightness plus magnification drift, of 0.7-1.3×.

System names in the CSV map to the report as follows:

| CSV `system` | Report (Table 9) |
|---|---|
| `Before_PixelHard` | V5 (pixel stitcher / fixed pixel constants) |
| `After_DimlessV5` | V7 (dimensionless, multi-round stitcher) |
| `After_DimlessV5_AutoLV` | V7 as implemented (auto L, v0; pixel wall buffers) |
| `After_DimlessV5_FullDimless` | V7 fully dimensionless (all lengths ∝ L, v0) |
| `Before_GhostRules` | V5 fixed grey/area ghost rules |
| `After_GhostDimless` | V7 self-calibrated, dimensionless ghost features |

Jaccard in suites 1-2 is computed on the layer-1 join set; in suite 3 on the set of removed ghost points. Span drift is relative to each system's nominal (1.0×) run.

Running the script needs the V4-V6 code base ([`paramecium_tracker_v4_to_v6/`](../../paramecium_tracker_v4_to_v6/)), the background-subtracted frames, and the online- and offline-stage outputs of the hardened V7 ablation run (`r5_s9_s4_hold`). Their locations are set through the environment variables `HANDOFF_REPO`, `FRAMES_DIR`, `ONLINE_DIR` and `BASE_DIR` (see the top of the script). The ablation run outputs are not included in this repository.
