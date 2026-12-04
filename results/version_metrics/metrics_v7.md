# V7 metrics (working notes)

Working notes behind the tables in [docs/results.md](../../docs/results.md). Paths in these notes refer to the project's working folders; the point tables they name are in `run_records.zip` in the release.

V7 = the final mainline of 2026-12-02, strong variant `r5_final_strong` (file `run_records/v7_r5_final_strong/strong_25ge90_final.csv.gz`): the r5_v4 online tracker plus the new offline stages (HMM ghost cleaning with healthy-tail guard, seed reverse tracking, layer-1 global soft stitching, layer-2 self-calibrated dim-cell bridging). It is built on V5, not on V6: it has no wall-direction check. 'V7 strict' is the delivered `r5_final` (`strict_21ge90_final.csv.gz`). All V7 points have point_type local_detection, so the 747 / 912 bridge points count as real points. Scorer: `design/analysis/score_arms.py` (real points, tracks >= 6 points, gold tolerance 1.5 px unless stated). Video: 2,067 frames at 15 fps. `metrics_v7.json` holds everything below.

## 1. All versions

| Metric | Fiji / TrackMate | V1 | V2 | V3 (build V70) | V4 rs69 | V5 t2_final | V6 t4_reversal | V7 strong (r5_final_strong) | V7 strict (r5_final) |
|---|---|---|---|---|---|---|---|---|---|
| Short-track filter | >= 6 pts | >= 6 pts | >= 5 pts | none stated | >= 6 pts | >= 6 pts | >= 6 pts | >= 6 pts | >= 6 pts |
| Tracks (>= 6 pts) | 3,218 | 3,027 | 1,705 | 630 | 340 | 346 | 395 | **290** | 322 |
| Mean span (frames) | 31.1 | 52.1 | 89.1 | 338.8 | 558.3 | 549.0 | 476.1 | **651.0** | 580.3 |
| Median span (frames) | 19 | 33 | 49 | 194 | 360.5 | 340.0 | 306.0 | **456.5** | 378.5 |
| Longest track (frames) | 542 | 622 | 878 | **2,067** | **2,067** | **2,067** | **2,067** | **2,067** | **2,067** |
| Tracks >= 400 frames | 2 | 5 | 43 | **181** | 162 | 159 | 167 | 155 | 153 |
| >= 60 % of video, by span | 0 | 0 | 0 | 27 | 43 | 43 | 31 | **54** | 48 |
| >= 80 %, by span | — | — | — | — | 27 | 27 | 19 | **32** | 29 |
| >= 90 %, by span | — | — | — | — | 20 | 19 | 11 | **28** | 25 |
| >= 60 %, by real points | — | — | — | — | 35 | 35 | 24 | **46** | 45 |
| >= 80 %, by real points | — | — | — | — | 15 | 16 | 12 | **29** | 28 |
| >= 90 %, by real points | — | — | — | — | 8 | 7 | 7 | **25** | 21 |
| Jumps > 25 px/frame | — | 41 | 642 | 192 | 116 | **113** | **113** | 115 | 116 |
| Cells tracked per frame | 45.8 | 65.4 | 59.8 | **85.7** | 80.9 | 80.9 | 80.9 | 83.5 | 83.5 |
| Tracks spanning all 2,067 frames | — | 0 | 0 | 3 | 11 | 12 | 6 | **15** | 11 |
| Gold: same cell kept together | not scored | not scored | not scored | not scored | **51/55** | **51/55** | 50/55 | 32/43 | 30/43 |
| Gold: different cells kept apart | not scored | not scored | not scored | not scored | 1/17 | 3/17 | **11/17** | 5/9 | 5/9 |
| Gold: identity right / scored | not scored | not scored | not scored | not scored | 52/72 | 54/72 | **61/72** | 37/52 | 35/52 |
| Gold: wrong joins / diff scored | not scored | not scored | not scored | not scored | 16/17 | 14/17 | **6/17** | 4/9 | 4/9 |
| Gold: claims n/a (not findable) | not scored | not scored | not scored | not scored | 0 | 0 | 0 | 20 | 20 |
| Gold: balanced accuracy | not scored | not scored | not scored | not scored | 0.493 | 0.552 | **0.778** | n/a (0.650 raw, 9 diff) | n/a (0.627 raw, 9 diff) |
| Ghosts: noise removed / real kept | not scored | not scored | not scored | not scored | **11/18** / 10/15 | **11/18** / 10/15 | **11/18** / 10/15 | 6/18 / **13/15** | 6/18 / **13/15** |
| Ghost stretches right | not scored | not scored | not scored | not scored | **21/33** | **21/33** | **21/33** | 19/33 | 19/33 |

Bold = best in the row. Rules: tracks_ge6: fewest tracks = least fragmented (about 80 cells in view); not by itself proof of correct joins; ge400: V3's 181 includes appearance-blind rescue points (56.5 % of its real points); best among V4-V7: V6 167; jumps_gt25: best among V4-V7 only: the midterm does not say which steps it counted; cells_per_frame: V3's 85.7 includes appearance-blind rescue points; among V4-V7, V7 is highest (83.5), counting its 747 / 912 bridge points; gold_same: rate; V7 denominators are smaller (claims V7 cannot be found in are n/a); gold_diff: rate; identity: rate; wrong_joins: rate; gold_ba: defined only with >= 10 'diff' claims scored (project rule).

Sources: Fiji, V1 (midterm Fiji table, >= 6 pts), V2, V3 (midterm section 6.4, >= 5 pts / none stated) and V4-V6 as in `metrics_versions.md` (V1's jumps and 'spanning all frames' are section-6.4 values with the >= 5 filter; V2 / V3 'spanning all frames' is the midterm's 'unbroken for all 2,067 frames'); V4-V7 rescored here (`score_arms_v7_all.json`), V4-V6 identical to `metrics_versions.json`. V7 'n/a' balanced accuracy: the project rule needs >= 10 'diff' claims scored and V7 has 9; the raw value 0.5 x (32/43 + 5/9) is shown for reference only. Numbers in the delivered table's style (all 299 tracks, no >= 6 filter) are in section 3: mean span 631.6, median 415.0.

**Where V7 is best.** Structure: fewest tracks (290), longest mean / median span (651.0 / 456.5), most tracks covering >= 60 / 80 / 90 % of the video by span (54 / 32 / 28) and by real points (46 / 29 / 25), most tracks spanning all frames (15), more cells per frame than V4-V6 (83.5 vs 80.9). **Where it is not.** Tracks >= 400 frames (155 vs V6 167); jumps (115 vs 113); identity on the gold set: same cell kept together 32/43 vs V5 51/55, different cells kept apart 5/9 vs V6 11/17, and 20 of 72 claims cannot be scored because V7 has no point within 1.5 px of one side (its online tracker is r5_v4, not V5's; for 16 of the 20 there is no V7 point within 6 px). Ghosts (labels on V5-era online points): removes fewer labelled noise stretches (6/18 vs 11/18) and keeps more labelled real ones (13/15 vs 10/15). Honest highlight: V7 = longest, most complete tracks; it does not improve identity over V5 and does not have V6's identity gain.

## 2. Identity on the human gold set: paired tests

Each test uses only the claims both versions can score. 'X right, Y wrong' = X gives the human answer and Y does not (for 'same' claims: Y broke the cell's track; for 'diff' claims: Y joined two different cells). Two-sided exact binomial (sign) test on the discordant claims.

| Test | Claims | Scored by both | Right: ref vs arm | Ref right, arm wrong | Arm right, ref wrong | p |
|---|---|---|---|---|---|---|
| V7 vs V5 | all | 52 | 42 vs 37 | 11 | 6 | 0.332 |
|  | same | 43 | 41 vs 32 | 10 | 1 | 0.012 |
|  | diff | 9 | 1 vs 5 | 1 | 5 | 0.219 |
| V7 vs V6 | all | 52 | 44 vs 37 | 12 | 5 | 0.143 |
|  | same | 43 | 40 vs 32 | 9 | 1 | 0.021 |
|  | diff | 9 | 4 vs 5 | 3 | 4 | 1.0 |
| V7strict vs V5 | all | 52 | 42 vs 35 | 13 | 6 | 0.167 |
|  | same | 43 | 41 vs 30 | 12 | 1 | 0.003 |
|  | diff | 9 | 1 vs 5 | 1 | 5 | 0.219 |
| V7strict vs V6 | all | 52 | 44 vs 35 | 14 | 5 | 0.064 |
|  | same | 43 | 40 vs 30 | 11 | 1 | 0.006 |
|  | diff | 9 | 4 vs 5 | 3 | 4 | 1.0 |
| V7 vs V5 (4px) | all | 55 | 43 vs 38 | 12 | 7 | 0.359 |
|  | same | 46 | 42 vs 33 | 11 | 2 | 0.022 |
|  | diff | 9 | 1 vs 5 | 1 | 5 | 0.219 |
| V7 vs V6 (4px) | all | 55 | 45 vs 38 | 13 | 6 | 0.167 |
|  | same | 46 | 41 vs 33 | 10 | 2 | 0.039 |
|  | diff | 9 | 4 vs 5 | 3 | 4 | 1.0 |
| V6 vs V5 | all | 72 | 54 vs 61 | 1 | 8 | 0.039 |
|  | same | 55 | 51 vs 50 | 1 | 0 | 1.0 |
|  | diff | 17 | 3 vs 11 | 0 | 8 | 0.008 |

Reading: V7 vs V5 — same: V5 right / V7 wrong 10, V7 right / V5 wrong 1 (p = 0.0117); diff: V5 right / V7 wrong 1, V7 right / V5 wrong 5 (p = 0.2188); all: V5 right / V7 wrong 11, V7 right / V5 wrong 6 (p = 0.3323). V7 vs V6 — same: V6 right / V7 wrong 9, V7 right / V6 wrong 1 (p = 0.0215); diff: V6 right / V7 wrong 3, V7 right / V6 wrong 4 (p = 1.0); all: V6 right / V7 wrong 12, V7 right / V6 wrong 5 (p = 0.1435). Neither V7 variant is significantly better than V5 or V6 on any subset; V5 and V6 are significantly better than V7 at keeping the same cell together (p 0.003-0.04 across V7 strong / strict and 1.5 / 4 px; no correction for multiple tests).

**Same 52 claims for everyone** (the claims V7 strong can score at 1.5 px): V4 rs69 same 41/43, diff 1/9, all 42/52, BA 0.532; V5 t2_final same 41/43, diff 1/9, all 42/52, BA 0.532; V6 t4_reversal same 40/43, diff 4/9, all 44/52, BA 0.687; V7 strong (r5_final_strong) same 32/43, diff 5/9, all 37/52, BA 0.65; V7 strict (r5_final) same 30/43, diff 5/9, all 35/52, BA 0.627.

**The 20 claims V7 cannot score** (no V7 point within 1.5 px of a side): 12 same, 8 diff. V5 is right on 10/12 of those same and 2/8 of those diff claims; V6 on 10/12 and 7/8. At 4 px, 3 of the same and 0 of the diff claims become scorable. For 16 of the 20 (8 same, 8 diff) one side has no V7 point within 6 px at all: V7 has no detection of that cell at that moment (lost or removed), not a small shift of position. The 9 diff claims V7 can score are the harder ones for V5 and V6 (V5 1/9, V6 4/9 there); V6's 11/17 includes 7/8 on the claims V7 cannot be scored on. On the shared 9, V7 5/9 vs V6 4/9 (not significant).

At 4 px (V7 4 px vs V5 / V6 4 px): V7 strong same 33/46, diff 5/9; the paired results are in the table above (rows marked 4px). Gold claims sit at V5-era points, so V5 and V6 score the same at 1.5 and 4 px.

In-sample caveat: the gold set was built from V5 / V6-era errors, and V6's rule was designed on it; V7 was not tuned on it.

## 3. The delivered results table (comparison_tier2a.csv)

Final rows, recomputed from the shipped point files with the delivered table's definitions (all tracks, no short-track filter; '>= x % real' = real-point count >= x % of 2,067; span = last - first + 1; interior ends = tracks ending before frame 2,066; jumps = steps > 25 px/frame between consecutive points of a track; bridges = rows of `*_bridges.csv`, bridge points = match_stage offline_dim_bridge):

| Column | Strong: delivered | Strong: ours | Match | Strict: delivered | Strict: ours | Match |
|---|---|---|---|---|---|---|
| tracks | 299 | 299 | yes | 336 | 336 | yes |
| ge_90pct_real | 25 | 25 | yes | 21 | 21 | yes |
| ge_80pct_real | 29 | 29 | yes | 28 | 28 | yes |
| ge_60pct_real | 46 | 46 | yes | 45 | 45 | yes |
| mean_real_span | 631.6 | 631.6 | yes | 556.3 | 556.3 | yes |
| median_real_span | 415.0 | 415.0 | yes | 324.0 | 324.0 | yes |
| interior_ends | 217 | 217 | yes | 254 | 254 | yes |
| jumps_gt_25px_per_frame | 115 | 115 | yes | 116 | 116 | yes |
| bridges | 21 | 21 | yes | 36 | 36 | yes |
| bridge_pts | 747 | 747 | yes | 912 | 912 | yes |

By span instead of real points, the same tracks give >= 90 / 80 / 60 %: strong 28 / 32 / 54, strict 25 / 29 / 48. (the delivered `src/metrics.py` counts by span; the comparison table counts by real points.)

Layer-1 rows (before dim bridging) are not shipped as files. Rebuilt here by removing the bridge points and cutting each final track where a bridge was:

| Column | Strong L1: delivered | Rebuilt | Match | Strict L1: delivered | Rebuilt | Match |
|---|---|---|---|---|---|---|
| tracks | 320 | 320 | yes | 372 | 370 | NO |
| ge_90pct_real | 22 | 22 | yes | 19 | 19 | yes |
| ge_80pct_real | 26 | 26 | yes | 24 | 25 | NO |
| ge_60pct_real | 43 | 43 | yes | 40 | 41 | NO |
| mean_real_span | 587.3 | 587.3 | yes | 499.5 | 502.1 | NO |
| median_real_span | 383.0 | 383.0 | yes | 299.5 | 299.0 | NO |
| interior_ends | 238 | 238 | yes | 290 | 288 | NO |
| jumps_gt_25px_per_frame | 115 | 115 | yes | 116 | 116 | yes |

Strong layer-1 row (F2) reproduced exactly: all 21 bridges sit between two kept segments and each bridge's src point count equals n_src. Strict (F1) only approximately: 34 cuts for 36 bridges and 32 n_src matches (7 strict bridges are one-sided fwd / bwd walks), so removing bridge points cannot recover layer 1 exactly there.

What cannot be checked from the package: the r5_v4 baseline row (380 tracks, 14 / 16 / 25, 116 jumps; the run is not shipped; it is the delivered 'v4' = run r5_v4, not this repository's V4 rs69 or V5 t2_final); the residual dim tracks of layer 2B ('430+ tracks, 8,500+ points, longest 143 frames'; not in the shipped CSVs, whose match_stage values contain no residual-track stage); the dim model's AUC 0.995 (no run log shipped; in `src/offline_dim_rescue.py` it is `roc_auc_score` on the same samples the two Gaussian mixtures were fitted on, i.e. a training AUC, with negatives drawn from background blobs at least 4 body lengths from any track). Text-vs-CSV mismatches in the delivered docs: 01 line 107-108 give layer-1 strict / strong 364 / 319 tracks and 116 jumps; the CSV has 372 / 320 tracks and 116 / 115 jumps. The percentages +79 % / +84 % are against r5_v4 (14 -> 25, 25 -> 46).

Against this repository's versions, by real points (>= 90 / 80 / 60 %): V5 7 / 16 / 35, V6 7 / 12 / 24, V7 25 / 29 / 46; jumps V5 / V6 113, V7 115 (the delivered "116 -> 115, fewer jumps" is against r5_v4).

'零误并' (zero wrong joins) is not supported: on the gold set V7 strong and V7 strict each join 4 of the 9 scorable 'different cells' claims.

## 4. ML comparison: V7 next to YOLO26s + ByteTrack

|  | Tracks >= 6 | Mean span | Median span | Tracks >= 400 | >= 60 % (span) | Gold same | Gold diff | Gold tol / n/a | Jumps > 25 |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26s + ByteTrack (T2, tuned) | 1,616 | 117.2 | 66.0 | 77 | 3 | 13/41 | 9/9 | 4.0 px / 22 | 84 |
| Ours V7 strong, gold at 4 px (YOLO's tolerance) | 290 | 651.0 | 456.5 | 155 | 54 | 33/46 | 5/9 | 4.0 px / 17 | 115 |
| Ours V7 strong, gold at 1.5 px | — | — | — | — | — | 32/43 | 5/9 | 1.5 px / 20 | — |
| Ours V5 t2_final | 346 | 549.0 | 340.0 | 159 | 43 | 51/55 | 3/17 | 1.5 px / 0 | 113 |
| Ours V6 t4_reversal | 395 | 476.1 | 306.0 | 167 | 31 | 50/55 | 11/17 | 1.5 px / 0 | 113 |

Mean span ratio V7 / YOLO + ByteTrack = 5.55x (V5 4.68x, V6 4.06x); YOLO + ByteTrack makes 5.57x as many tracks. YOLO is scored at 4 px (its points are its own detections), so the 4 px V7 column is the like-for-like one; both leave claims unscorable (YOLO 22 n/a, 8 of them 'diff'; V7 17 n/a at 4 px, 8 of them 'diff'). Source for YOLO: ParameciumTracking_Handoff_20261127/design/07_ML_baseline_results.md lines 64-66, 171-182 (= design/ml_baseline/results.json armD_T2, via data/metrics_versions.json).

## 5. V7 modules (strong variant)

| match_stage | points | share % | group | V6 points | V7 - V6 |
|---|---|---|---|---|---|
| mutual_match | 76,378 | 44.27 | detect | 76,106 | 272 |
| dynamic_continuation | 75,631 | 43.83 | local | 72,601 | 3,030 |
| pos_split | 13,139 | 7.61 | split | 12,192 | 947 |
| reverse_track | 3,761 | 2.18 | reverse | 3,573 | 188 |
| backtrack_free | 1,327 | 0.77 | rescue | 1,125 | 202 |
| offline_dim_bridge | 747 | 0.43 | bridge | 0 | 747 |
| new_free_seed | 457 | 0.26 | detect | 491 | -34 |
| dipole_continuation | 435 | 0.25 | rescue | 429 | 6 |
| rsplit_dim_continuation | 275 | 0.16 | local | 267 | 8 |
| dim_seed | 237 | 0.14 | detect | 215 | 22 |
| coast_reacquire | 139 | 0.08 | rescue | 150 | -11 |
| fast_reacquire | 21 | 0.01 | rescue | 23 | -2 |

| Module group | points | share % |
|---|---|---|
| full-frame detection + mutual match | 77,072 | 44.67 |
| history-guided local re-detection | 75,906 | 43.99 |
| split of touching cells | 13,139 | 7.61 |
| reverse tracking | 3,761 | 2.18 |
| rescue (coast / dipole / event recovery) | 1,922 | 1.11 |
| dim-cell bridging (layer 2) | 747 | 0.43 |

Total 172,547 real points (V6 167,172). V7's online tracker (r5_v4) differs from V5 / V6's, so stage counts differ throughout, not only by the 747 bridge points.

**Layer-1 stitch joins** (changes of original_track_id inside a final track, bridge points removed): 507 joins in 188 of 299 final tracks; gap median 13.0 frames, mean 22.39, 75th / 90th percentile 32.0 / 61.8, max 90; 56 joins with gap 1 (adjacent frames), 129 with gap > 30. V6: 596 joins (median 15.5, mean 25.93, max 90); V5: 646. 827 fragments -> 299 final tracks. No stitch-link list is shipped, so join modes (wall / open / reverse) cannot be attributed.

**Layer-2 dim bridges**: 21 bridges, 747 bridge points (= sum of n_hits 747; per-bridge counts match the point file: True). Via: {'mid_lock': 20, 'fwd': 1}; 20/21 with a two-way multi-frame lock (the delivered "20/21"). Gap median 25.0 frames, mean 45.57, max 143; lock frames median 19.0, max 88; hit ratio min / median [0.63, 0.83]; is_amb flagged 0. Gold claims at a bridged junction: 1 (T1_L25 same missed). That claim sits in a three-cell contact at frames 731-733: V7 puts side b (frame 781, a bridge point) in the bridged track 231, while side a's points are 1.3-1.6 px from V7 tracks 112 / 102 and 6-8 px from track 231. So it neither confirms nor refutes the bridge; no other bridge is covered by the gold set.

| src -> tgt | via | gap | hits | hit ratio | lock frames | final track points / span |
|---|---|---|---|---|---|---|
| 0 -> 955 | mid_lock | 32 | 31 | 1.0 | 26 | 924 / 997 |
| 6 -> 947 | mid_lock | 23 | 22 | 1.0 | 18 | 448 / 503 |
| 53 -> 981 | mid_lock | 16 | 15 | 1.0 | 14 | 1891 / 2067 |
| 57 -> 999 | mid_lock | 6 | 5 | 1.0 | 5 | 1997 / 2039 |
| 87 -> 938 | mid_lock | 54 | 40 | 0.750 | 32 | 428 / 572 |
| 112 -> 646 | mid_lock | 22 | 14 | 0.670 | 14 | 1866 / 1972 |
| 186 -> 314 | mid_lock | 95 | 70 | 0.740 | 42 | 613 / 679 |
| 202 -> 960 | mid_lock | 45 | 28 | 0.640 | 16 | 39 / 56 |
| 231 -> 445 | mid_lock | 116 | 95 | 0.830 | 88 | 1259 / 1666 |
| 258 -> 640 | mid_lock | 94 | 86 | 0.920 | 75 | 1024 / 1097 |
| 294 -> 381 | mid_lock | 96 | 74 | 0.780 | 54 | 554 / 622 |
| 336 -> 383 | fwd | 7 | 5 | 0.830 | 0 | 588 / 637 |
| 381 -> 923 | mid_lock | 20 | 15 | 0.790 | 15 | 554 / 622 |
| 459 -> 1000 | mid_lock | 55 | 34 | 0.630 | 34 | 278 / 360 |
| 551 -> 1007 | mid_lock | 23 | 19 | 0.860 | 18 | 561 / 680 |
| 599 -> 1021 | mid_lock | 25 | 20 | 0.830 | 17 | 696 / 797 |
| 632 -> 1023 | mid_lock | 23 | 22 | 1.0 | 20 | 992 / 1181 |
| 918 -> 632 | mid_lock | 143 | 98 | 0.690 | 36 | 992 / 1181 |
| 944 -> 532 | mid_lock | 17 | 12 | 0.750 | 10 | 1576 / 1714 |
| 1014 -> 1015 | mid_lock | 18 | 17 | 1.0 | 14 | 107 / 108 |
| 1015 -> 1016 | mid_lock | 27 | 25 | 0.960 | 23 | 107 / 108 |

the delivered '1,891 frames combined' (53 -> 981) and '1,866 frames' (112 -> 646) are point counts (sum_n = src + tgt + bridge points) of the layer-1 tracks joined, not frames; the final tracks are listed above (a final track can contain more than one bridge).

## 6. Notes on naming and claims

1. Naming clash: in the pipeline document (section 4), 'v7 full chain' (r5_v7 / r5_v7_strong: new online + new offline, 307 tracks, 20 >= 90 % by points, 123 jumps) is a different run that was NOT delivered. This repository's V7 is the delivered 'v4 online + new strong offline stitch' version (r5_final_strong, 299 tracks). When someone says 'v7', check which one is meant.
2. the delivered 'v4' / 'old baseline' (380 tracks, 14 >= 90 %) is run r5_v4, not this repository's V4 (rs69_fix_stitch) and not V5 (t2_final).
3. V7 descends from V5 (t2_final), not V6: it has no wall-direction check. Do not present V7 as V6 plus offline stages.
4. On the gold set V7 does not improve identity over V5 or V6. Paired against V5, V5 is right and V7 wrong on 10 'same' claims, V7 right and V5 wrong on 1 (p = 0.0117): V7 breaks more same-cell junctions. On 'diff' claims V7 is right where V5 is wrong 5 times, V5 right where V7 wrong once (p = 0.22, not significant).
5. V7's identity numbers are on fewer claims (52 of 72 at 1.5 px). For 16 of the 20 unscorable claims one side has no V7 point within 6 px (V7 has no detection of that cell there, lost or removed), so 'its points moved' understates it. On the 52 shared claims: V5 42/52, V6 44/52, V7 strong 37/52, V7 strict 35/52.
6. The R05 bridge (231 -> 445, 116-frame gap, 88-frame lock) is the only bridge touched by a gold claim (T1_L25, 'same'), and V7 scores 'missed' there. The claim sits in a three-cell contact and does not settle whether the bridge followed the right cell; look at the clip before calling R05 'high confidence'.
7. '零误并' (zero wrong joins) is not supported: 4 of 9 scorable 'diff' claims are joined by V7 strong, and also by V7 strict.
8. AUC 0.995 is a training AUC of the dim-cell model against easy background negatives, and no run log is shipped; '430+ residual dim tracks' are not in the shipped point files. Neither can be checked; do not put them on a slide as verified.
9. V7 has more points (172,547 vs 167,172) and more cells per frame (83.5 vs 80.9): the online tracker differs (r5_v4) and 747 bridge points are added. 'Cells per frame' is not a correctness measure.
10. Coverage numbers come in two definitions: by span (score_arms, ML table: V7 28 / 32 / 54 for >= 90 / 80 / 60 %) and by real points (the delivered table: 25 / 29 / 46). State which one is used.
11. Mean span: 651.0 over the 290 tracks with >= 6 points (score_arms, comparable to V4-V6 and ML) vs 631.6 over all 299 tracks (the delivered table).

## 7. Files

- `data/metrics_v7.json`: everything above.
- `data/score_arms_v7.json`: scorer output given for V7 (verified identical on rerun).
- `data/score_arms_v7_all.json`, `data/score_arms_v7_claims.csv`: rerun with V4 and 4 px reference arms, and per-claim results.
- `scripts/make_metrics_v7.py`: rebuilds these files (`--rescore` reruns the scorer in `ml_env`).
