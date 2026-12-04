## Table A: external baselines vs ours (TBD columns: not filled here)

| Metric | Fiji / TrackMate | Simple baseline | Arm D: YOLO26s + ByteTrack T2 (headline) | Arm D T1 (stock) | Ours: t2_final | Ours: t4_reversal (tuned on gold) |
|---|---|---|---|---|---|---|
| Detections per frame (detector output before linking) | TBD | TBD | 84.2 | 84.2 | 83.5 | 83.5 |
| Points matched to ours, 1:1 within 4 px (recall / precision) | TBD | TBD | 0.922 / 0.885 | 0.922 / 0.885 | — | — |
| Cells tracked per frame | TBD | TBD | 81.2 | 70.6 | 80.9 | 80.9 |
| Tracks (≥6 points) / all | TBD | TBD | 1,616 / 2,214 | 2,945 / 4,738 | 346 / 355 | 395 / 405 |
| Mean / median span (frames) | TBD | TBD | 117.2 / 66 | 55.4 / 33 | 549.0 / 340 | 476.1 / 306 |
| Longest track (frames) | TBD | TBD | 1,572 | 1,719 | 2,067 | 2,067 |
| Tracks ≥400 frames | TBD | TBD | 77 | 15 | 159 | 167 |
| Tracks ≥60 / 80 / 90% of video | TBD | TBD | 3 / 0 / 0 | 2 / 1 / 0 | 43 / 27 / 19 | 31 / 19 / 11 |
| Jumps >25 px/frame | TBD | TBD | 84 | 3 | 113 | 113 |
| Gold "same" kept together | TBD | TBD | 13/41 [0.20, 0.47] | 6/35 [0.08, 0.33] | 51/55 [0.83, 0.97] | 50/55 [0.80, 0.96] |
| Gold "diff" kept apart | TBD | TBD | 9/9 [0.70, 1.00] | 7/7 [0.65, 1.00] | 3/17 [0.06, 0.41] | 11/17 [0.41, 0.83] |
| Gold balanced accuracy (bootstrap 95%) | TBD | TBD | n/a (<10 diff scored) | n/a (<10 diff scored) | 0.552 [0.46, 0.66] | 0.778 [0.65, 0.89] |
| Gold BA with n/a as unlinked | TBD | TBD | 0.618 (upper bound: 8 n/a diff claims count as kept apart) | 0.555 (upper bound: 10 n/a diff claims count as kept apart) | 0.552 | 0.778 |
| Gold tolerance (px) · n/a links (same + diff) | TBD | TBD | 4.0 · 22 (at 6 px: 21) | 4.0 · 30 (at 6 px: 29) | 1.5 · 0 | 1.5 · 0 |
| Sign test vs t2_final (t2-only right / arm-only right, p) | TBD | TBD | 28 / 10, p=0.0051 | 28 / 7, p=0.0005 | — | 1 / 8, p=0.0391 |
| Ghosts: noise removed · real kept³ (tracker output) | TBD | TBD | 12/18 · 11/15 | 14/18 · 10/15 | 11/18 · 10/15 | 11/18 · 10/15 |
| Labels needed | TBD | TBD | 27,345 pseudo-label boxes (from t2_final) | 27,345 pseudo-label boxes (from t2_final) | none (hand-set rules) | none (hand-set rules) |
| Runtime | TBD | TBD | 12.3 min training (GPU, idle machine) + 1.7 min detection (GPU, 2 other python processes running) + 11.9 s tracking (CPU, 8 other python processes running) | 12.3 min training (GPU, idle machine) + 1.7 min detection (GPU, 2 other python processes running) + 7.6 s tracking (CPU, 2 other python processes running) | ~20–22 min (CPU, earlier record) | ~20–22 min (CPU, earlier record) |

¹ Ours: online detections including track-guided ones (172,592 points); the final output keeps 80.9 per frame. YOLO: in-ROI boxes with conf ≥ 0.25 after merging exact duplicates.
² On identical detections (ours) ByteTrack gives 15 (T1) and 77 (T2) jumps (Table B): the row mostly reflects linker settings.
³ References: remove everything = 18/18 · 0/15; keep everything = 0/18 · 15/15. Scored on each run's output points.

Gold gap-rule references: gap<=1 → 0.514, gap<=4 → 0.594, gap<=31 → 0.554, gap<=46 → 0.572; over all w: 0.50–0.673 (best w = 8). Link nothing / everything → 0.500.

## Table B: controls

| Metric | ByteTrack T2 on our detections | ByteTrack T1 on our detections | Arm L: Trackastra C1 (headline) | Δt=1 reference | Ours: t2_final |
|---|---|---|---|---|---|
| Points output (of 167,172) | 163,466 | 156,777 | 167,172 | 167,172 | 167,172 |
| Tracks (≥6 points) / all | 1,219 / 1,411 | 2,057 / 2,974 | 2,909 / 4,026 | 2,874 / 4,100 | 346 / 355 |
| Mean / median span | 143.5 / 86 | 81.2 / 47 | 56.6 / 32 | 57.2 / 31 | 549.0 / 340 |
| Longest / ≥400 frames / ≥60% | 2,067 / 90 / 3 | 1,668 / 34 / 1 | 819 / 22 / 0 | 879 / 23 / 0 | 2,067 / 159 / 43 |
| Cells tracked per frame | 78.9 | 75.0 | 79.7 | 79.6 | 80.9 |
| Jumps >25 px/frame | 77 | 15 | 138 | 112 | 113 |
| Δt=1 links shared with t2_final / contradicting | 0.9677 / 1,103 | 0.9186 / 997 | 0.9883 / 1,749 | 1.0000 / 0 | 1.0000 / 0 |
| Gold same · diff · BA | 12/52 · 11/12 · 0.574 | 8/50 · 11/12 · 0.538 | only the gap ≤1 row tests a Δt=1 linker | 5/55 · 17/17 · 0.545 | 51/55 · 3/17 · 0.552 |
| Gold gap ≤1 stratum (diff · same) | 0/0 · 6/7 | 0/0 · 4/6 | 1/2 · 6/8 | 2/2 · 4/8 | 2/2 · 6/8 |

Trackastra C2 (img/20), footnote by the pre-set rule (track count differs by 0.4%, Δt=1 agreement by 0.05 points, both < 2%): tracks 2,907 / 4,044, mean span 56.6, longest 1,249, ≥60% 1, jumps 128, Δt=1 agreement 0.9878 / 1,813 contradicting.

## Gold claims by gap stratum (diff right/scored · same right/scored)

| Arm | gap<=1 | gap 2-4 | gap 5-30 | gap>30 |
|---|---|---|---|---|
| Ours: t2_final | 2/2 · 6/8 | 0/1 · 12/12 | 1/9 · 26/28 | 0/5 · 7/7 |
| Ours: t4_reversal (tuned on gold) | 2/2 · 6/8 | 0/1 · 12/12 | 5/9 · 26/28 | 4/5 · 6/7 |
| Δt=1 reference | 2/2 · 4/8 | 1/1 · 1/12 | 9/9 · 0/28 | 5/5 · 0/7 |
| Arm L: Trackastra C1 (headline) | 1/2 · 6/8 | 1/1 · 1/12 | 9/9 · 1/28 | 5/5 · 0/7 |
| ByteTrack T1 on our detections | 0/0 · 4/6 | 1/1 · 2/11 | 6/7 · 2/26 | 4/4 · 0/7 |
| ByteTrack T2 on our detections | 0/0 · 6/7 | 1/1 · 2/11 | 6/7 · 4/27 | 4/4 · 0/7 |
| Arm D T1 (stock) | 0/0 · 1/1 | 0/0 · 3/7 | 5/5 · 2/22 | 2/2 · 0/5 |
| Arm D: YOLO26s + ByteTrack T2 (headline) | 0/0 · 2/3 | 0/0 · 4/10 | 5/5 · 7/23 | 4/4 · 0/5 |
| v7 | 0/0 · 5/5 | 1/1 · 6/8 | 3/7 · 19/25 | 1/1 · 2/5 |

Gate G1 (val block 1860–2066): recall 0.925, precision 0.896, dets/frame 85.2 (ours 82.5), median centre error 0.64 px, close pairs both found 27/199, PASS = True. Median predicted box side 22.0 px.
Detector alignment check (all frames, conf ≥ 0.25): recall at 4 px for frame shift −1/0/+1 = 0.317/0.922/0.313; median dx 0.43, dy 0.01 px.
