# STATUS: new-modality benchmark

**Only the NUDT-MIRSDT result of this test is reported. The ISBI 2012 runs below are kept as a record but are not reported. Write-up: [../results/nudt_mirsdt/README.md](../results/nudt_mirsdt/README.md).**

## Done
- S2 downloads: NUDT zip (1,027,614,117 B, size matches the zip listing), figshare vesicle/receptor/microtubule npz (191.7 / 183.5 / 187.0 MB), 12 low-density GT XMLs (all start with `<?xml`, 293-563 KB), MoTT jar, DTUM ShootingRules/loader/test.txt/train.txt/roc.txt.
- S1 Python: `.venv` (Python 3.12.14; numpy 2.5.5, opencv-python-headless 5.1.0.95 (5.1.0 pin not on index), pandas 3.1.1, scipy 1.18.1, scikit-image 0.26.0, scikit-learn 1.9.1, tifffile).

- Zenodo SIMULATED-test.zip (100.2 MB) -> data/zenodo_train (3 low-density SNR-7 realisations + GT); portable JRE Temurin 17.0.21.1.
- S3: code copied to code/ (src digest e214641c...; the 11/29 round-4 code, t2_final switches). Home W1 (frames 0-499) reference: runs/home/W1_ref/t2_final (259 s; 157 links).
- N1 scorer tools/nudt_score.py: 529 / 1,729 targets, per-sequence counts, pixel totals 52,604,700 / 132,309,100, and DTUM's published threshold-0 lines (hits, targets, false pixels) for all 20 test sequences reproduced exactly (tools/test_nudt_score.py). GT centroid masks as output: Pd 100, Fa 0; full masks as output: Fa 2.37.
- I1 ISBI rebuild (tools/isbi_rebuild.py): all 12 x 100 frames matched exactly once; the 234 low-density frames named in the deepBlink CSVs agree. Deviation from the planned "equal point set": deepBlink labels omit 1-3 GT spots in 226 of 1,200 frames, so the rule is "every deepBlink spot within 1e-3 px of a GT spot, GT has at most 3 more, unique match".
- I3 jar wrapper tools/isbi_score.py: GT vs itself 1/1/1/1 FP 0; 0.5 px shift alpha 0.900; swapped x/y alpha 0.011; empty 0; duplicate t: writer refuses, the jar itself fails silently and the wrapper raises; stress 6,872 tracks 0.5 s.

## Frozen decisions (training data only, before any tracker run)
- NUDT tuning subset (rule in results/nudt_train_stats.json): 1, 4, 7, 14, 17, 21, 27, 28, 34, 40, 41, 49, 52, 55, 63, 68, 70, 75, 83, 84 (hard-like picked: 4, 17, 28, 40, 52, 68, 84; seq 17 has no target at all).
- Adapter background: NUDT temporal median (backgrounds are static: mean abs frame difference 0.0-0.9 grey); ISBI temporal median (RECEPTOR training: peak/sigma 14.0 temporal vs 13.6 best spatial).
- Adapter gain: g = c / sigma_seq; c = min(20 / median training target peak in sigma units, 120 / p99). NUDT c = 0.4545.
- Coordinates: NUDT centroid masks and ISBI GT (x = col, y = row) sit on brightness centroids (median offsets <= 0.03 px). Exported test points: median offset 0 for round spots, but MICROTUBULE points lag the GT by a median 2.24 px along the motion (found after scoring; post-hoc diagnostic, nothing changed).

## Port (A1-A7) done
- A1 adapter tools/adapter.py; A2 port mode in code/run_experiments.py (PORT_SPEC; env guard; FRAME_CACHE_DIR / LOAD_ONLINE refused; shape check via the tracker's raw reader; ghost-off empty ghost_segments.csv; frozen L / v0; empty-output guards).
- Empty-input fixes found on first contact (port mode only, or no-ops on home data): empty seed-reverse result gets its columns; reverse ghost trim skipped when no reverse points; ghost_trim.trim_ghosts returns early on an empty table.
- A3 tools/p3lite.py: round trip PASS (home scales reproduce the home detector JSON and all t2_final fields).
- A4: 89 unit tests pass; home W1 on the modified copy = reference (all files identical); port mode with home scales on W1 = reference (all tables identical).
- A5 exporters, A6 run_batch.py, A7 smoke (blank: 0 points; one spot: 1 track, 100 frames, max error 0.42 px) PASS.
- Tiny-ellipse detector filter off for both datasets (the fit needs >= 5 contour points, so 1-4 px blobs could never pass; the NUDT 1-2 px minimum area needs it off).

## NUDT (N2-N4)
- Calibration (first guess A0 13.76, B0 13.3, v0 1.0, k 1): Pd 63.1, Fa 35.1, 2-px coverage 55.8%. Measured: A0 18.0, L 4.24, B0 18.0, v0 1.07, v0_p95 2.18 (results/nudt_scale_calib.json).
- Grid on the 20 tuning sequences (measured scales): G1 k0.5 ghost on Pd 62.5 / Fa 38.2; G2 k0.75 on 61.1 / 33.5; G3 k1.0 on 48.7 / 5.7; G4 k1.0 off 69.6 / 28.6.
- 80% coverage gate not met by any setting (best 61.9%, detector-only 68.6% at k0.5). Rechecked per the fallback: polarity right (bright), gain by the fixed rule, minimum area 2. Misses are faint targets (peak 2-8 sigma: seqs 34, 49, 52, 83) and ghost trimming of slow real targets (online coverage seq 40 96% -> 41% after trimming). Clutter seq 34 gives 20-29k of the false pixels.
- **FROZEN NUDT setting (rule: highest Pd with Fa <= 3.0, else lowest Fa; none <= 3.0): G3 = k 1.0, ghost trimming on, configs/nudt/G_k1.0_gh1.** Written before the test run.

## NUDT test (N5) done
- Frozen code digest d89bc759... (results/frozen_src_digest.txt). runs/nudt/TEST_FROZEN/eval.json.
- All 20: Pd 55.00, Fa 48.41 (951 / 1,729 targets; 64,051 false px). SNR<=3: Pd 45.94, Fa 117.30 (243 / 529; 61,705 false px).
- Seq 119 clutter: 18 false tracks, 50,544 false px; seq 101: 9,301. Seqs 93-96 (SNR > 3 group) give no output: their targets are 2-5 grey in the temporal residual, below the frozen thresholds.

## ISBI (I1-I4)
- Calibration (first guess A0 11, B0 26, v0 2.82, k 1, ghost on): mean alpha 0.321 / beta 0.197; 2-px coverage ves 81%, rec 95%, mic 30%. Measured: A0 11.0, L 3.32, B0 28.0, v0 2.64, v0_p95 6.66 (results/isbi_scale_calib.json). Median (dx, dy) of exported points vs GT: (0.0, 0.0).
- Median training-GT track length 10 frames (1,704 tracks).
- Grid (mean of the 3 training realisations): G1 k0.5 on beta 0.188; G2 k0.75 on 0.210; G3 k1.0 on 0.206; G4 k0.75 off 0.213; G5 = G4 + stitch max_gap 10: alpha 0.457, beta 0.355, JSC 0.465, JSC_theta 0.491.
- **FROZEN ISBI setting (rule: highest mean beta): G5 = k 0.75, ghost trimming off, stitch max_gap 10, configs/isbi/G_k0.75_gh0_mg10.** Written before any test run.

## ISBI test (I5-I7) done
- Dry run ves1 (SNR 1): 0 detections, 4 s. Final 12 sequences: 55 s wall, 278 s CPU, no failures.
- Mean of 12: alpha 0.154, beta 0.119, JSC 0.165, JSC_theta 0.173. SNR 7: ves 0.535/0.441, rec 0.604/0.496, mic 0.239/0.151; SNR 4: ves 0.262/0.197, rec 0.067/0.050, mic 0.147/0.091; SNR 2 and 1: no output (0). Last on 10 of 12 sequences; 12th of 13 on RECEPTOR SNR 4 and 7 (only M7 Liang lower). GT point totals match the published TP + FN.
- Record: run with run_batch.run_batch(codes ordered SNR 7, 4, 2, 1; configs/isbi/FROZEN; runs/isbi/TEST_FROZEN; 12 workers), then evaluate.isbi_eval -> runs/isbi/TEST_FROZEN/eval.json (per_sequence / mean layout, unlike the NUDT eval.json).

## Write-up done
- Tables, figures and per-sequence results: [../results/nudt_mirsdt/](../results/nudt_mirsdt/README.md).
- Final home W1 regression on the frozen code (digest d89bc759...): all tables identical to the reference.

## Re-derivation check
- No bug that changes a number. Re-derived independently: NUDT scorer and pooling, exports (0 pixel differences), frame mapping, all 12 jar scores, ISBI coordinates/t, GT identity with the published counts, CSV rows, frozen digests on all 32 test runs.
- Changes after the check: ISBI rank wording (12th of 13 on RECEPTOR SNR 4 / 7); NA / TL markers kept in the filled ISBI CSV; disclosures added (ghost fields and out_min_real at home values, cont_area_floor, integer rounding, NUDT export footprint 2.17x the tracker's detection area with a post-hoc 3x3 diagnostic, MICROTUBULE lag).
- NUDT calib, G2 and G3 tuning ran on the pre-guard digest 45361a07; re-run on frozen d89bc759: 60/60 sequence outputs byte-identical (runs/nudt_rerun_frozen).
- Port-mode self-test on home W1 repeated on frozen d89bc759 (runs/home/W1_portself_frozen): all tables equal to the reference.

## Not done (optional)
- I3b RMSE re-pairing (ISBI RMSE stays n/a).

## Notes
- NUDT scorer: Fa denominator = sum of m*n over frames (actual image size, not the 512 padding).
- NUDT temporal residual noise is often exactly 0 (sigma floor 0.5 applies).

## V7 on NUDT-MIRSDT (12/03): protocol, written before any NUDT run of V7
- Purpose: report the final tracker V7 (`r5_final_strong`, round-5 code, as shipped) on the same benchmark, next to the V5 result above (kept unchanged).
- Code: `code_v7/` = the shipped V7 code + `data/detection_ui_config.json` (same SHA-256 as the round-4 copy) + the same port-mode patch as `code/` (PORT_SPEC, guards for empty inputs; `ghost_trim.py` empty-table guard) + port-spec overrides allowed for `cluster_cfg` and `offline_dim_cfg`. Tools: `tools/v7_port.py` (config writer and batch runner), `tools/v7_home_w1.sh`.
- Home regression (W1, frames 0-499): unmodified V7 code vs `code_v7/` in home mode = identical outputs (only the source hash in config_resolved.json and a gzip header differ). Port mode with home scales on W1: see below.
- Settings: P3-lite unchanged (same rescaled fields and factors as V5: area x A0 ratio, distance x max(L, v0_p95) ratio, brightness x k x B0 ratio; everything else at home values). V7's new fields are switches, frame counts or quantities in body lengths, so they keep home values. Base variant `r5_final_strong`; override `offline_dim_cfg.track_residual = false`, because the reported V7 result ran the dim-gap bridge (Tier-2A) but not the residual dim-track stage (Tier-2B). Environment as in round 5: RECORD_SHAPE=1, PATCH_SCALE_FREE=1, SCENE_SCALE_JSON = a file with the frozen L, FAST2=1.
- Scales: reuse the measured NUDT scales (`results/nudt_scale_calib.json`: A0 18.0, L 4.243, B0 18.0, v0 1.071, v0_p95 2.175); they are properties of the training data.
- Tuning set, grid and freeze rule exactly as for V5: the same 20 training sequences; k in {0.5, 0.75, 1.0} with ghost cleaning on, then the best k with ghost cleaning off; freeze = highest Pd with Fa <= 3.0, else the lowest Fa. The frozen setting is written here before the single test run.
- Port guards added during tuning (port mode only; home mode unchanged; 125/125 unit tests pass): (1) after reverse attach, restore forward dtypes when reverse tracking found no points, and restore numeric dtypes at stage boundaries (`_port_numeric`), because pandas 3 turns columns into objects when a stage concatenates with an empty frame (6 tuning sequences crashed in the summary otherwise); (2) skip the HMM ghost model in a sequence with too few samples to fit it (seq 83 at k 0.5). Port mode with home scales on W1 = the home run minus the residual dim-track stage (switched off by design): all 31 other output files identical, point table identical after removing the 96 residual tracks.
- Smoke (training seqs 1, 40, k 1.0): runs end to end; the dim-cell model has too few samples on 1-target sequences (AUC reported 0.0, no bridges).
- Grid on the 20 tuning sequences (final port code): G1 k0.5 ghost on Pd 81.79 / Fa 79.75; G2 k0.75 on 77.89 / 69.43; G3 k1.0 on 69.58 / 34.41; G4 k1.0 off 69.58 / 34.65.
- **FROZEN V7 NUDT setting (rule: highest Pd with Fa <= 3.0, else lowest Fa; none <= 3.0): G3 = k 1.0, ghost cleaning on, configs/nudt_v7/FROZEN (= G_k1.0_gh1).** Written before the test run.
- V7 NUDT test (frozen G3, once): SNR<=3 Pd 47.45 / Fa 128.72 (251 / 529; ranks 8th / 24th of 25); all 20 Pd 60.73 / Fa 53.20 (1,050 / 1,729; ranks 13th / 22nd). 15.6 s wall, 107.9 s CPU, no failures. Write-up: ../results/nudt_mirsdt/V7/README.md (tables rebuilt by tools/make_nudt_v7_package.py).
- Second check of the V7 test counts: a separate implementation of the scoring rules (scipy labelling and dilation instead of the ported loops) gives exactly 251 / 529 and 1,050 / 1,729 targets and 67,714 / 70,382 false pixels.
