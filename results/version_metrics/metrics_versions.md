# Metrics of all versions (working notes)

Working notes behind the tables in [docs/results.md](../../docs/results.md). Paths in these notes refer to the project's working folders; the point tables they name are in `run_records.zip` in the release.

Every number below was recomputed or re-read from its source; `metrics_versions.json` holds the same data with line numbers. V4-V6 were scored with the project scorer `design/analysis/score_arms.py` (real points only, tracks >= 6 points, gold tolerance 1.5 px). Video: 2,067 frames at 15 fps.

## 1. Baselines and iterations

| Metric | Fiji / TrackMate | V1 | V2 | V3 | V4 rs69 | V5 t2_final | **V6 t4_reversal** |
|---|---|---|---|---|---|---|---|
| Short-track filter | >= 6 pts | >= 6 pts | >= 5 pts | none stated | >= 6 pts | >= 6 pts | >= 6 pts |
| Tracks | 3,218 | 3,027 | 1,705 | 630 | 340 | 346 | 395 |
| Mean span (frames) | 31.1 | 52.1 | 89.1 | 338.8 | 558.3 | 549.0 | 476.1 |
| Median span (frames) | 19 | 33 | 49 | 194 | 360.5 | 340.0 | 306.0 |
| Longest track (frames) | 542 | 622 | 878 | 2,067 | 2,067 | 2,067 | 2,067 |
| Tracks >= 400 frames | 2 | 5 | 43 | 181 | 162 | 159 | 167 |
| Tracks >= 60 % of video (span) | 0 | 0 | 0 | 27 | 43 | 43 | 31 |
| Tracks >= 80 % / >= 90 % | — | — | — | — | 27 / 20 | 27 / 19 | 19 / 11 |
| Tracks spanning all 2,067 frames | — | 0 (6.4) | 0 | 3 | 11 | 12 | 6 |
| Cells tracked per frame | 45.8 | 65.4 | 59.8 | 85.7 | 80.9 | 80.9 | 80.9 |
| Jumps > 25 px/frame | — | 41 (6.4) | 642 | 192 | 116 | 113 | 113 |
| Gold: identity balanced accuracy | not scored | not scored | not scored | not scored | 0.493 | 0.552 | 0.778 |

Sources: Fiji and V1 from the midterm's Fiji table (lines 340-348, tracks with <= 5 points removed); V2, V3 from section 6.4 (lines 1122-1137, tracks with < 5 points removed, V3 = build V70); V1's 'spanning all frames' and jumps are section-6.4 values (>= 5 filter). V4-V6 from `score_arms_v4_v5_v6.json`. Midterm spans count real observations only; so do V4-V6. Midterm V4 preliminary (lines 1287-1293, different, earlier run): mean span 470.0, 281 tracks >= 400, 32 >= 60 %, 561 jumps, 585 tracks.

**Where V6 is best, and where it is not.** V6 has by far the best identity score on the human gold set (balanced accuracy 0.778 vs 0.552 for V5 and 0.493 for V4; different cells kept apart 11/17 vs 3/17 and 1/17), and the most tracks >= 400 frames among V4-V6 (167). It is not best on mean span (476.1 vs 549.0 / 558.3) or tracks >= 60 % (31 vs 43 / 43): the wall-direction check deliberately cuts 70 wall joins, 8 of the 9 human-labelled ones among them being wrong joins of two different cells (design/05 section 3). V3 has more tracks >= 400 frames (181) and more cells per frame (85.7), but 56.5 % of its points come from appearance-blind rescue. Honest highlight: V6 = longest tracks that are also correct.

## 2. Identity on the human gold set (V4-V6)

|  | V4 rs69 | V5 t2_final | **V6 t4_reversal** |
|---|---|---|---|
| Same cell kept together | 51/55 | 51/55 | 50/55 |
| Different cells kept apart | 1/17 | 3/17 | 11/17 |
| Claims right (of 72) | 52/72 | 54/72 | 61/72 |
| Balanced accuracy | 0.493 | 0.552 | 0.778 |
| Balanced accuracy, bootstrap 95 % | [0.44, 0.57] | [0.46, 0.66] | [0.65, 0.89] |
| 'Diff' rate, Wilson 95 % | [0.01, 0.27] | [0.06, 0.41] | [0.41, 0.83] |
| Ghosts: noise removed / real kept | 11/18 / 10/15 | 11/18 / 10/15 | 11/18 / 10/15 |
| Sign test vs V5 (V5-only / arm-only right, p) | 3 / 1, p = 0.625 | — | 1 / 8, p = 0.0391 |

Reference rules on the same 72 claims: "link if gap <= w frames" scores 0.5-0.673 (best w = 8); link nothing / everything = 0.500. Only V6 is above the best rule. Caveat: V6's rule was designed from the errors in these same labels (design/05 section 2), so 0.778 is in-sample; the blind round-4 review (`design/review_R4`) is the held-out check. Ghost results are identical for V4-V6 (the ghost module did not change).

## 3. V4-V6 full structure

| Metric | V4 | V5 | V6 |
|---|---|---|---|
| tracks_ge6 | 340 | 346 | 395 |
| tracks_all | 349 | 355 | 405 |
| real_points | 167,188 | 167,172 | 167,172 |
| mean_span | 558.3 | 549.0 | 476.1 |
| mean_span_pct_of_video | 27.0 | 26.6 | 23.0 |
| median_span | 360.5 | 340.0 | 306.0 |
| longest | 2,067 | 2,067 | 2,067 |
| ge400 | 162 | 159 | 167 |
| ge60_span | 43 | 43 | 31 |
| ge80_span | 27 | 27 | 19 |
| ge90_span | 20 | 19 | 11 |
| ge60_points | 35 | 35 | 24 |
| ge80_points | 15 | 16 | 12 |
| ge90_points | 8 | 7 | 7 |
| tracks_span_all_frames | 11 | 12 | 6 |
| tracks_point_in_every_frame | 0 | 0 | 0 |
| cells_per_frame | 80.9 | 80.9 | 80.9 |
| jumps_gt25 | 116 | 113 | 113 |

## 4. V6 points by module (match_stage)

| match_stage | points | share % | module group |
|---|---|---|---|
| mutual_match | 76,106 | 45.53 | detect |
| dynamic_continuation | 72,601 | 43.43 | local |
| pos_split | 12,192 | 7.29 | split |
| reverse_track | 3,573 | 2.14 | reverse |
| backtrack_free | 1,125 | 0.67 | rescue |
| new_free_seed | 491 | 0.29 | detect |
| dipole_continuation | 429 | 0.26 | rescue |
| rsplit_dim_continuation | 267 | 0.16 | local |
| dim_seed | 215 | 0.13 | detect |
| coast_reacquire | 150 | 0.09 | rescue |
| fast_reacquire | 23 | 0.01 | rescue |

| Module group (render_lib) | points | share % |
|---|---|---|
| full-frame detection + mutual match | 76,812 | 45.95 |
| history-guided local re-detection | 72,868 | 43.59 |
| split of touching cells | 12,192 | 7.29 |
| reverse tracking | 3,573 | 2.14 |
| rescue (coast / dipole / event recovery) | 1,727 | 1.03 |

Total 167,172 real points. V5 has exactly the same stage counts (V6 only changes stitching); V4 differs only in pos_split (12,218) and reverse_track (3,563).

## 5. Modern ML trackers (same video, same scorer)

| Arm | Tracks >= 6 | Mean span | Tracks >= 400 | >= 60 % | Spanning all frames | Jumps > 25 | Gold same | Gold diff | Gold BA |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26s + ByteTrack (T2, tuned) | 1,616 | 117.2 | 77 | 3 | 0 | 84 | 13/41 | 9/9 | — |
| ByteTrack (T2) on our detections | 1,219 | 143.5 | 90 | 3 | 1 | 77 | 12/52 | 11/12 | 0.574 |
| Trackastra (C1) on our detections | 2,909 | 56.6 | 22 | 0 | 0 | 138 | 8/55 | 16/17 | 0.543 |
| Ours cut at every gap (dt=1 reference) | 2,874 | 57.2 | 23 | 0 | 0 | 112 | 5/55 | 17/17 | 0.545 |
| Ours V5 (t2_final) | 346 | 549.0 | 159 | 43 | 12 | 113 | 51/55 | 3/17 | 0.552 |
| Ours V6 (t4_reversal, newest) | 395 | 476.1 | 167 | 31 | 6 | 113 | 50/55 | 11/17 | 0.778 |

YOLO26s detector on held-out frames 1860-2066: recall 0.925, precision 0.896. Gold BA is not shown for YOLO (only 9 'diff' claims scored, 22 of 72 n/a at 4 px; n/a-as-unlinked upper bound 0.618) or for Trackastra (a frame-to-frame linker can only join the 10 gap <= 1 claims, which forces 0.44-0.57; computed 0.543). The ML trackers keep different cells apart well because they rarely join anything across a gap; ours keeps the same cell together.

## 6. New modality: NUDT-MIRSDT infrared (published table + ours)

| Group | Method | SNR<=3 Pd | SNR<=3 Fa | All 20 Pd | All 20 Fa | AUC |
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
| ours | **Ours (V5 code, t2_final switches)** | 45.94 | 117.30 | 55.00 | 48.41 | n/a |

Our rank of 25 (recomputed): SNR<=3 Pd 8, SNR<=3 Fa 23, all-20 Pd 16, all-20 Fa 22. Pd x1e-2 (higher better), Fa x1e-5 (lower better). Published rows: DeepPro, arXiv 2506.12766, Table 2. Counts: SNR<=3 243 / 529 targets, all 20 951 / 1,729.

**Does V6 change NUDT?** No. The direction check only examines links of mode `wall_tangent` or `perimeter` (`src/stitching.py` `reversal_mask`). The NUDT adapter writes an empty wall mask (`tools/adapter.py`), so no endpoint is near a wall and every candidate is `open`, `reverse_join` or `flex_overlap`: across all 101 NUDT `stitch_links.csv` files there are 0 wall or perimeter links (test run: 8 open + 5 reverse_join). With nothing flagged, the repair pass re-solves only endpoints the first Hungarian solve already left free, with the same costs, so it adds nothing (barring an exact cost tie with the gate). The NUDT code's `stitching.py` is byte-identical to the handoff's. So the NUDT result stands for V6 as well as V5; it was not rerun with V6 switches.

## 7. Cross-checks

- V5 and V6: every structure number, gold count and BA equals `design/ml_baseline/results.json` / `full_table.csv` (differences: none / none).
- V5 and V6 coverage by points equals design/05: 35/16/7 and 24/12/7.
- V4 gold equals design/05: 52/72, diff joined 16, same missed 4, ghosts 21/33.
- V4 structure equals design/00 line 46 / Q1: 349 tracks, 167,188 real points, 116 jumps, by points 35/15/8, by span 43/27/20.
- V6 stage counts equal the published counts (76,106 mutual_match ... 23 fast_reacquire; 167,172 points; 405 tracks).
- Every midterm number was checked against its source line by the script (`verified_on_line` in the JSON).

## 8. Is rs69_fix_stitch the V4 line?

Yes, with high confidence (about 90 %) for the algorithm line; it is certainly not the run behind the midterm's preliminary V4 numbers. The midterm's V4 (section 6.5) is bidirectional high-similarity matching with a cost-ratio test of 0.8 and weights distance 0.40 / area 0.15 / brightness 0.15, dynamic continuation instead of rescue, overlap splitting with a Canny check, backward search and wall-perimeter stitching. rs69_fix_stitch runs exactly these (HANDOFF section 零 step 3 `mutual_shape_assign`; `src/mutual_matcher.py` w_distance 0.40, w_area 0.15, w_intensity 0.15; `mutual={"ratio": 0.8}`; `canny_merge_log.csv`, `backtrack_*`, `stitch_links.csv` in its folder; 76,106 mutual_match points), plus the fixes the midterm listed as 'tested, none merged yet' (ghost trimming) and later additions (dipole continuation, reverse tracking, episode swap, duplicate-ride cleanup). It is the 11/26 snapshot named as the handoff's strongest baseline; the midterm was written before it. Call it 'V4 (handoff build)' if a label is needed.

## 9. Inconsistencies between sources

1. `baseline/comparison.csv` row `rs69_fix_stitch` (364 tracks, >=60/80/90 % by points 35/16/9, mean span 520.0, 637 links) is an older stitch than the folder (349 tracks, 35/15/8, 652 links); design/00 line 24 says so. HANDOFF_交接与重构指南.md line 187 mixes the two (349 tracks with 35/16/9). Use the folder: this file.
2. Two definitions of 'tracks covering >=60 % of the video': by span (score_arms, design/07, ML table: V4 43, V5 43, V6 31) and by real-point count (design/00, design/05 'by point count': V4 35, V5 35, V6 24). Slides use span; say so in the footnote.
3. design/07 Terms say 'Span = last - first frame'; score_arms.py computes last - first + 1 (a full-video track has span 2,067). The midterm (line 1180) says 'first to last real observation frame' and its longest V3 track is 2,067, i.e. also +1.
4. Midterm V4 'preliminary' (lines 1266-1300: mean span 470.0, 281 tracks >= 400 frames, 32 tracks >= 60 %, 561 jumps; 585 tracks, line 1368) is an earlier in-development run with ghost tracks, not rs69_fix_stitch (mean span 558.3, 162, 43, 116 jumps, 349 tracks). Do not put 470 next to the rs69 numbers as the same V4.
5. V1 appears with two short-track filters in the midterm: >= 6 points in the Fiji table (3,027 tracks, mean span 52.1, median 33, 65.4 cells/frame, lines 341-348) and >= 5 points in section 6.4 / the V1 table (3,209 tracks, 49.6, 30, 65.9 cells/frame, lines 395-398, 1122-1133). V4-V6 use >= 6 points, so the Fiji-table V1 column is the like-for-like one; V2 and V3 exist only with the >= 5 filter (V3: none stated).
6. Midterm 'tracks unbroken for all 2,067 frames' (V3: 3, line 1131): V4-V6 have 0 tracks with a real point in every frame, but 11 / 12 / 6 tracks whose span covers all 2,067 frames. The midterm count most likely used span (V3's longest is 2,067 by span); the wording 'unbroken' overstates it.
7. Cells tracked per frame is not comparable across the midterm and V4-V6: V3's 85.7 includes appearance-blind rescue points (56.5 % of its real points, line 1169) that V4 onward removed; V4-V6 give 80.9.
8. Jumps > 25 px/frame: the midterm (V1 41, V2 642, V3 192, V4 prelim 561) does not state which points and tracks are counted; score_arms counts every real step of every track, including tracks < 6 points (V4 116, V5 113, V6 113; design/05 splits 113 as 109 inside fragments + 4 at seams).
9. ML write-up (design/07): detector recall/precision is 0.925 / 0.896 on held-out frames 1860-2066 (section 1, gate G1) but 0.922 / 0.885 over all frames in the full table; runtime 'ours ~21 min CPU' (section 2) vs '~20-22 min' (full table). Use the held-out pair on slides.
10. design/07 calls t2_final (V5) 'our current best / mainline' and t4_reversal (V6) 'our candidate, tuned on gold'; V6 was then the newest version. Its headline 'ours: 549 frames, 43 tracks' is V5, not V6.
11. NUDT README section 3 says 't2_final was copied to code/' (digest d89bc759); STATUS.md line 12 says the copied code is the 11/29 round-4 code (src digest e214641c, the same digest as t4_reversal's config_resolved.json) run with t2_final switches, and d89bc759 is that code after the port additions. So NUDT ran V6's code base with V6's direction check switched off (reversal_min_speed 0.0 in its config_resolved).
12. Gold set size: design/05 section 1 lists 73 claims (55 same, 18 diff); R3B_B10 (a diff claim, not findable in the mainline runs) is dropped for every column, giving 72 (55 / 17).

## 10. Files

- `data/metrics_versions.json`: everything above, with source lines.
- `data/score_arms_v4_v5_v6.json`, `data/score_arms_v4_v5_v6_claims.csv`: raw scorer output and per-claim results.
- `scripts/make_metrics_versions.py`: rebuilds both files (`--rescore` reruns the scorer in `ml_env`).
