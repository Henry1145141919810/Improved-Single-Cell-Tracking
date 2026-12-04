# ML baseline results

Two existing ML trackers were run on the same data as our tracker: the full 2,067-frame chunk (5845×647, background-subtracted). This was the external ML baseline requested at the TA meeting, next to Fiji / TrackMate.
- **YOLO26s + ByteTrack:** a complete detect-and-track pipeline.
- **Trackastra:** a pretrained learned linker, run on our own detections.

The Fiji / TrackMate and simple-baseline (V1) columns are left as TBD in these tables; their structure values, from the midterm report, are in [docs/results.md](../../docs/results.md), and their gold rows are not scored.

**V7 added (12/03).** The final tracker V7 (`r5_final_strong`) is now a column in the main and full tables. Its points are the delivered V7 point table (`run_records/v7_r5_final_strong/` in the release), scored with the same scorer at 1.5 px. The controls in section 3 still use V5 (`t2_final`) points, because every control arm was built on them.

All runs took place on 2026-12-01, with every setting fixed beforehand. Hardware: GPU = RTX 5080 16 GB, CPU = Ryzen 7 9800X3D.

---

## 1. Results at a glance

1. **Detection: a learned detector can match ours on this video.**
   - YOLO26s, trained on our own detections as labels, finds **92.5%** of our cells at **89.6%** precision on held-out frames (1860–2066).
   - It gives 84.2 detections per frame, against our 83.5.
   - Its weak spot is cells under 8 px apart: both cells are found in only 27 of 199 such pairs.
2. **Track length: the ML trackers give much shorter tracks.**
   - YOLO + ByteTrack: mean span **117** frames, **3** tracks covering ≥60% of the video.
   - Ours: **549** frames and **43** tracks.
3. **The difference comes from linking, not detection.** ByteTrack given *our* detections still gives a mean span of 144 frames and 3 tracks ≥60%.
4. **A learned linker agrees with our frame-to-frame matching.**
   - Trackastra makes **98.8%** of our consecutive-frame links.
   - It does not bridge gaps (by design), so its tracks are as short as ours cut at every gap: mean span 57 against 57.
5. **Identity: a trade-off, not a winner.** Gold-set counts below are right/scored, as in the tables.
   - Ours keeps the same cell together across gaps far more often: 51/55 "same cell" claims, against YOLO + ByteTrack's 13/41.
   - The ML tracker wrongly joins different cells less often: it keeps 9/9 "different cells" claims apart, against our 3/17.
   - The pre-registered pooled test favours ours (28 vs 10 discordant claims, p = 0.005).
   - The split shows the trade-off: "same" 28 vs 2 (p < 0.0001); "different" 0 vs 8 (p = 0.008).
   - The gold set therefore cannot say which tracker has better identity overall.

## 2. Main table

<!-- main_table -->
| | Fiji / TrackMate | Simple baseline (V1) | YOLO26s + ByteTrack | Trackastra on our detections | Ours V5 (t2_final) | **Ours V7 (final)** |
|---|---|---|---|---|---|---|
| What it is | TBD | TBD | YOLO26s detector trained on our labels + ByteTrack | pretrained Trackastra linker on our detections | our tracker, V5 | our final tracker, V7 (round 5) |
| Detections per frame | TBD | TBD | 84.2 | 80.9 (ours) | 83.5 | 83.5 |
| Detection recall / precision against our points | TBD | TBD | 0.925 / 0.896 (held-out frames) | — | — | 0.963 / 0.933 (against V5) |
| Tracks (≥6 points) | TBD | TBD | 1,616 | 2,909 | 346 | 290 |
| Mean / median track span (frames) | TBD | TBD | 117 / 66 | 57 / 32 | 549 / 340 | 651 / 456 |
| Tracks ≥400 frames | TBD | TBD | 77 | 22 | 159 | 155 |
| Tracks covering ≥60% of the video | TBD | TBD | 3 | 0 | 43 | 54 |
| Gold: same cell kept together | TBD | TBD | 13/41 | 8/55 | 51/55 | 32/43 |
| Gold: different cells kept apart | TBD | TBD | 9/9 | 16/17 | 3/17 | 5/9 |
| Training labels | TBD | TBD | 27,345 pseudo-labels from ours | none (pretrained) | none | none |
| Runtime | TBD | TBD | 14 min GPU + 12 s CPU | ≤2.3 min (machine busy) | ~21 min CPU | ~1 h 37 min CPU (other machine) |
<!-- /main_table -->

Notes:
- **Detections per frame.** Ours = online detections, including detections found by searching near a track (the final output keeps 80.9 per frame). YOLO = boxes with confidence ≥0.25 inside the channel mask.
- **Recall / precision** for YOLO is measured on held-out frames 1860–2066, matching our points one-to-one within 4 px. Over the whole video, training frames included, it is 0.922 / 0.885.
- **Gold rows** are right/scored. Claims with no output point within tolerance are not scored: 22 of 72 for YOLO, 20 for V7 (its online points moved; 96.3% of V5's points are within 4 px of a V7 point), 0 for V5 and Trackastra.
- **V7 runtime** is the record of the V7 run on a different machine (Ryzen 9 8940HX laptop, CPU only): the `r5_v4` run (online 2,571.9 s, reverse-copy tracking 2,535.8 s, about 1 h 30 min in all) plus two offline scripts (257.4 s and 131.1 s).
- **Runtime.** Trackastra's time was measured while another job was using the machine, so it is an upper bound. Ours (~21 min CPU) comes from the earlier record: online 654 s (`design/local_runs/round3/full_summary.csv`) plus about 9 min offline.

## 3. What drives the difference

<!-- control_table -->
| | YOLO26s + ByteTrack | ByteTrack on our detections | Ours (t2_final) | Trackastra on our detections | Ours cut at every gap (Δt=1 reference) |
|---|---|---|---|---|---|
| Detections | YOLO | ours | ours | ours | ours |
| Linker | ByteTrack | ByteTrack | ours | Trackastra | ours, frame-to-frame links only |
| Tracks (≥6 points) | 1,616 | 1,219 | 346 | 2,909 | 2,874 |
| Mean track span (frames) | 117 | 144 | 549 | 57 | 57 |
| Tracks ≥400 frames / ≥60% of video | 77 / 3 | 90 / 3 | 159 / 43 | 22 / 0 | 23 / 0 |
| Frame-to-frame links shared with ours / contradicting | — (other detections) | 96.8% / 1,103 | 100% / 0 | 98.8% / 1,749 | 100.0% / 0 |
| Jumps >25 px/frame | 84 | 77 | 113 | 138 | 112 |
<!-- /control_table -->

- **Left half: same linker, different detections.** Feeding ByteTrack our detections instead of YOLO's changes little (mean span 117 → 144; ≥60%: 3 → 3). Our long tracks come from how we link and stitch across gaps.
- **Right half: same detections, different frame-to-frame linker.** Trackastra lands on the "ours cut at every gap" reference: about 2,900 tracks, mean span 57.
  - It makes 98.8% of our frame-to-frame links and contradicts 1,749 of them. Who is right on those was not checked by eye.
  - It makes more >25 px/frame jumps than the reference (138 vs 112).

## 4. What the report can and cannot say

**Can say:**
- A YOLO26s detector trained on our labels finds 92.5% of our cells at 89.6% precision on held-out frames.
- With ByteTrack it gives 3 tracks covering ≥60% of the video, against our 43, and the same holds when ByteTrack gets our own detections. So the gap is in linking and stitching.
- A pretrained learned linker reproduces 98.8% of our frame-to-frame links.
- On the gold set, ours keeps more same-cell links across gaps and the ML trackers avoid more wrong joins. This is a trade-off; the split is a breakdown added after the pre-registered pooled test.

**Cannot say:**
- "Ours is more accurate on identity". The gold claims were sampled where our own tracker made joins, and the split shows a trade-off.
- That YOLO generalises: it was trained on our labels, on this one video.
- That Trackastra is a worse linker: it links consecutive frames only, by design.

## 5. Terms

- **Gold set.** Human judgements made earlier for our tracker.
  - 73 claims that the track pieces on either side of a junction are the same cell or different cells. One claim, R3B_B10, is dropped for every column, leaving 72: 55 "same", 17 "different".
  - 33 labelled ghost stretches: 18 noise, 15 real cells.
  - A claim is scored by finding each side's points in a tracker's output: 1.5 px for runs on our points, 4 px for YOLO, whose median offset from our points is 0.64 px.
  - **n/a** = a side has no output point within that tolerance.
- **Gap** = frames between the two sides of a claim.
- **Span** = last − first frame of a track + 1 (frames covered, inclusive).
- **Tracks (≥6 points)** = tracks with at least 6 points.
- **Jumps** = consecutive points of a track more than 25 px/frame apart.
- **ByteTrack T1 / T2.** T1 = stock settings. T2 (headline) = `fuse_score` off, `match_thresh` 0.9, `track_buffer` 45 frames (3 s at 15 fps), thresholds 0.25 / 0.1 / 0.3 for high / low / new tracks.
- **Trackastra C1 / C2.** Pretrained `general_2d` model. C1 (headline) = the stock intensity scaling, which on this chunk is pixel value ÷ 5. C2 = pixel value ÷ 20 (footnote; results within 0.5% of C1).
- **Δt=1 reference** = our tracks cut wherever a frame is missing. This is what any linker that only joins consecutive frames can reach on our points.
- **Balanced accuracy** = mean of the "same" rate and the "different" rate. It is not shown for YOLO (fewer than 10 "different" claims scored) or for Trackastra: a consecutive-frame linker can only join the 10 claims with gap ≤1, which forces it into 0.44–0.57.

## 6. How it was run

The settings, fixed before any run, are in `design/ml_baseline/config_frozen.json`.

**YOLO26s + ByteTrack**
- **Training.** YOLO26s was fine-tuned for 40 epochs on 3,112 tiles of 640 px (27,345 boxes taken from our detections) in 12.3 min.
  - Tiles near any gold-set item were left out (1,518 tiles).
  - Frames 1860–2066 were held out.
  - A fixed brightness gain (×255/20) was applied to training tiles and detection frames alike.
- **Detection.** One pass over all frames took 1.7 min. Training met its speed check (225 images/s) and detection met its quality check (recall ≥0.85, 67–100 detections per frame).
- **Tracking.** ByteTrack T1 and T2 ran offline on the saved detections. Each output point is the raw detection centre, not ByteTrack's smoothed position.

**Trackastra**
- Masks were built from our 167,172 points, and the whole video was linked in one pass.
- All correctness checks passed: every point exported exactly once, and frame-to-frame edges only.

**Deviation and verification**
- **One deviation from the fixed settings:**
  - The YOLO26 head output 560 exact duplicate boxes. They were merged, keeping the higher confidence, before any gold result was seen.
  - Without the merge, results barely change: 1,617 tracks instead of 1,616, 78 tracks ≥400 frames instead of 77, identical gold and ghost results.
  - Record: `design/local_runs/ml/sensitivity/`.
- **Verification:** every number was recomputed from the run files with separate code.

**Caveats**
- YOLO is trained and tested on the same single video, using our labels.
- 33% of candidate training tiles were dropped near gold items.
- Swaps between neighbouring cells outside the gold set are not measured.
- Timing: training ran on an idle machine; detection, YOLO T2 tracking and Trackastra overlapped another job.

## Appendix A: full table (every column and metric)

Also in `design/ml_baseline/full_table.csv`.

<!-- full_table -->
| Metric (full 2,067 frames) | Fiji / TrackMate | Simple baseline (V1) | YOLO26s + ByteTrack T2 (headline) | YOLO26s + ByteTrack T1 (stock) | ByteTrack T2 on our detections | ByteTrack T1 on our detections | Trackastra C1 on our detections (headline) | Trackastra C2 on our detections | Δt=1 reference (ours cut at every gap) | Ours: V5 t2_final | Ours: V6 t4_reversal (tuned on gold) | Ours: V7 r5_final_strong (final) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Role | TBD | TBD | external ML baseline | external ML baseline, stock tracker | control: linker on our detections | control: linker on our detections | learned linker test (Δt=1 only) | learned linker test, footnote setting | reference for the Δt=1 linker | our V5 (reference for the controls) | our V6, tuned on gold | our final tracker |
| Detector | TBD | TBD | YOLO26s trained on our labels | YOLO26s trained on our labels | ours (t2_final points) | ours (t2_final points) | ours (t2_final points) | ours (t2_final points) | ours (t2_final points) | ours | ours | ours, round-5 online |
| Linker | TBD | TBD | ByteTrack, tuned (T2) | ByteTrack, stock (T1) | ByteTrack, tuned (T2) | ByteTrack, stock (T1) | Trackastra general_2d, img/5 | Trackastra general_2d, img/20 | our links, cut at every gap | ours (online + stitching) | ours + wall direction check | ours + soft stitching + dim-cell bridging |
| Detections per frame (detector output) | TBD | TBD | 84.2 | 84.2 | 80.9 (our final points) | 80.9 (our final points) | 80.9 (our final points) | 80.9 (our final points) | 80.9 (our final points) | 83.5 (online) | 83.5 (online) | 83.5 (final output) |
| Detections matched to ours, 1:1 ≤4 px (recall / precision) | TBD | TBD | 0.922 / 0.885 | 0.922 / 0.885 | — (our points) | — (our points) | — (our points) | — (our points) | — (our points) | — (our points) | — (our points) | 0.963 / 0.933 (against V5's points) |
| Points in output | TBD | TBD | 169,082 | 149,671 | 163,466 | 156,777 | 167,172 | 167,172 | 167,172 | 167,172 | 167,172 | 172,547 |
| Cells tracked per frame (tracks ≥6 points) | TBD | TBD | 81.2 | 70.6 | 78.9 | 75.0 | 79.7 | 79.6 | 79.6 | 80.9 | 80.9 | 83.5 |
| Tracks ≥6 points / all | TBD | TBD | 1,616 / 2,214 | 2,945 / 4,738 | 1,219 / 1,411 | 2,057 / 2,974 | 2,909 / 4,026 | 2,907 / 4,044 | 2,874 / 4,100 | 346 / 355 | 395 / 405 | 290 / 299 |
| Mean / median span (frames) | TBD | TBD | 117.2 / 66 | 55.4 / 33 | 143.5 / 86 | 81.2 / 47 | 56.6 / 32 | 56.6 / 31 | 57.2 / 31 | 549.0 / 340 | 476.1 / 306 | 651.0 / 456 |
| Longest track (frames) | TBD | TBD | 1,572 | 1,719 | 2,067 | 1,668 | 819 | 1,249 | 879 | 2,067 | 2,067 | 2,067 |
| Tracks ≥400 frames | TBD | TBD | 77 | 15 | 90 | 34 | 22 | 20 | 23 | 159 | 167 | 155 |
| Tracks ≥60 / 80 / 90% of video | TBD | TBD | 3 / 0 / 0 | 2 / 1 / 0 | 3 / 2 / 1 | 1 / 1 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 43 / 27 / 19 | 31 / 19 / 11 | 54 / 32 / 28 |
| Jumps >25 px/frame (all points) | TBD | TBD | 84 | 3 | 77 | 15 | 138 | 128 | 112 | 113 | 113 | 115 |
| Δt=1 links shared with t2_final / contradicting | TBD | TBD | — (different points) | — (different points) | 0.9677 / 1,103 | 0.9186 / 997 | 0.9883 / 1,749 | 0.9878 / 1,813 | 1.0000 / 0 | 1.0000 / 0 | 1.0000 / 0 | — (different points) |
| Gold "same" kept together [Wilson 95%] | TBD | TBD | 13/41 [0.20, 0.47] | 6/35 [0.08, 0.33] | 12/52 [0.14, 0.36] | 8/50 [0.08, 0.29] | 8/55 [0.08, 0.26] | 8/55 [0.08, 0.26] | 5/55 [0.04, 0.20] | 51/55 [0.83, 0.97] | 50/55 [0.80, 0.96] | 32/43 [0.60, 0.85] |
| Gold "diff" kept apart [Wilson 95%] | TBD | TBD | 9/9 [0.70, 1.00] | 7/7 [0.65, 1.00] | 11/12 [0.65, 0.99] | 11/12 [0.65, 0.99] | 16/17 [0.73, 0.99] | 16/17 [0.73, 0.99] | 17/17 [0.82, 1.00] | 3/17 [0.06, 0.41] | 11/17 [0.41, 0.83] | 5/9 [0.27, 0.81] |
| Gold balanced accuracy [bootstrap 95%] | TBD | TBD | not shown (<10 diff scored) | not shown (<10 diff scored) | 0.574 [0.47, 0.66] | 0.538 [0.43, 0.62] | not shown: forced into 0.44–0.57 by construction | not shown: forced into 0.44–0.57 by construction | 0.545 [0.51, 0.59] | 0.552 [0.46, 0.66] | 0.778 [0.65, 0.89] | not shown (<10 diff scored) |
| Gold balanced accuracy, n/a as unlinked | TBD | TBD | 0.618 (upper bound: 8 n/a diff claims count as apart) | 0.555 (upper bound: 10 n/a diff claims count as apart) | 0.580 | 0.543 | 0.543 | 0.543 | 0.545 | 0.552 | 0.778 | 0.673 (upper bound: 8 n/a diff claims count as apart) |
| Gold tolerance · n/a claims | TBD | TBD | 4.0 px · 22 (6 px: 21) | 4.0 px · 30 (6 px: 29) | 1.5 px · 8 | 1.5 px · 10 | 1.5 px · 0 | 1.5 px · 0 | 1.5 px · 0 | 1.5 px · 0 | 1.5 px · 0 | 1.5 px · 20 |
| Gold gap ≤1 (diff · same) | TBD | TBD | 0/0 · 2/3 | 0/0 · 1/1 | 0/0 · 6/7 | 0/0 · 4/6 | 1/2 · 6/8 | 1/2 · 6/8 | 2/2 · 4/8 | 2/2 · 6/8 | 2/2 · 6/8 | 0/0 · 5/5 |
| Gold gap 2–4 (diff · same) | TBD | TBD | 0/0 · 4/10 | 0/0 · 3/7 | 1/1 · 2/11 | 1/1 · 2/11 | 1/1 · 1/12 | 1/1 · 1/12 | 1/1 · 1/12 | 0/1 · 12/12 | 0/1 · 12/12 | 1/1 · 6/8 |
| Gold gap 5–30 (diff · same) | TBD | TBD | 5/5 · 7/23 | 5/5 · 2/22 | 6/7 · 4/27 | 6/7 · 2/26 | 9/9 · 1/28 | 9/9 · 1/28 | 9/9 · 0/28 | 1/9 · 26/28 | 5/9 · 26/28 | 3/7 · 19/25 |
| Gold gap >30 (diff · same) | TBD | TBD | 4/4 · 0/5 | 2/2 · 0/5 | 4/4 · 0/7 | 4/4 · 0/7 | 5/5 · 0/7 | 5/5 · 0/7 | 5/5 · 0/7 | 0/5 · 7/7 | 4/5 · 6/7 | 1/1 · 2/5 |
| Sign test vs t2_final, pooled (t2-only / arm-only right) | TBD | TBD | 28 / 10, p = 0.0051 | 28 / 7, p = 0.0005 | 39 / 13, p = 0.0004 | 41 / 13, p = 0.0002 | 47 / 17, p = 0.0002 | 47 / 17, p = 0.0002 | 46 / 14, p < 0.0001 | — | 1 / 8, p = 0.0391 | 11 / 6, p = 0.3323 |
| Sign test, "same" claims | TBD | TBD | 28 / 2, p < 0.0001 | 28 / 1, p < 0.0001 | 38 / 2, p < 0.0001 | 40 / 2, p < 0.0001 | 46 / 3, p < 0.0001 | 46 / 3, p < 0.0001 | 46 / 0, p < 0.0001 | — | 1 / 0, p = 1.0000 | 10 / 1, p = 0.0117 |
| Sign test, "diff" claims | TBD | TBD | 0 / 8, p = 0.0078 | 0 / 6, p = 0.0312 | 1 / 11, p = 0.0063 | 1 / 11, p = 0.0063 | 1 / 14, p = 0.0010 | 1 / 14, p = 0.0010 | 0 / 14, p = 0.0001 | — | 0 / 8, p = 0.0078 | 1 / 5, p = 0.2188 |
| Ghosts: noise removed · real kept (output points) | TBD | TBD | 12/18 · 11/15 | 14/18 · 10/15 | 11/18 · 10/15 | 12/18 · 10/15 | 11/18 · 10/15 | 11/18 · 10/15 | 11/18 · 10/15 | 11/18 · 10/15 | 11/18 · 10/15 | 6/18 · 13/15 |
| Ghosts, detector level (YOLO boxes conf ≥0.25) | TBD | TBD | 11/18 · 12/15 | 11/18 · 12/15 | — | — | — | — | — | — | — | — |
| Training labels | TBD | TBD | 27,345 pseudo-label boxes from t2_final | 27,345 pseudo-label boxes from t2_final | none | none | none (pretrained) | none (pretrained) | none | none | none | none |
| Runtime | TBD | TBD | 12.3 min training (GPU, idle machine) + 1.7 min detection (GPU, 2 other python processes running) + 11.9 s tracking (CPU, 8 other python processes running) | 12.3 min training (GPU, idle machine) + 1.7 min detection (GPU, 2 other python processes running) + 7.6 s tracking (CPU, 2 other python processes running) | 6.9 s tracking (CPU, load not recorded) | 7.7 s tracking (CPU, load not recorded) | 2.3 min (CPU + ~20 s GPU; 8 other python processes running, upper bound) | 2.4 min (CPU + ~20 s GPU; 8 other python processes running, upper bound) | seconds (CPU) | ~20–22 min (CPU, earlier record) | ~20–22 min (CPU, earlier record) | ~1 h 37 min (CPU, teammate's laptop: r5_v4 run ~1 h 30 min + offline scripts 4.3 + 2.2 min) |
<!-- /full_table -->

Notes on the full table:
- **Balanced-accuracy upper bound.** For YOLO, "n/a as unlinked" counts unscored "different" claims as correct, so it is an upper bound.
- **Gold reference rules** on the same 72 claims:
  - "link if gap ≤ w" scores 0.514 (w = 1), 0.594 (w = 4), 0.554 (w = 31), 0.572 (w = 46), best 0.673 (w = 8);
  - link nothing / link everything → 0.500.
  - Ours (0.552) is within that range.
- **Trackastra C1, gap ≤1 row.** Its 6/8 "same" rests on one claim (R3A_A21) decided by the scorer's documented tie-break.
- **Trackastra C2's longest track** (1,249 frames) exceeds any gap-free run of our tracks (879). It must contain links that contradict ours: a possible identity switch, not checked by eye.
- **Ghost references:** remove everything = 18/18 · 0/15; keep everything = 0/18 · 15/15.

## Appendix B: files

| What | Where |
|---|---|
| Generated tables and every number | `design/ml_baseline/full_table.csv`, `full_table.md`, `results_tables.md`, `results.json` |
| Code, settings, folder index, rerun commands | `design/ml_baseline/` (`README.md`, `config_frozen.json`) |
| Run records | `design/local_runs/ml/`: `armD_train` and `armD_T1` / `armD_T2` (YOLO + ByteTrack), `btours_T1` / `btours_T2` (ByteTrack on our detections), `armL_C1` / `armL_C2` (Trackastra), `dt1_reference`, `sensitivity/` |
| Ours | `design/local_runs/round3/t2_final_record`, `design/local_runs/round4/t4_reversal` |
| Gold set | `design/gold/gold_links.csv`, `gold_ghosts.csv` |
| Detector crop sheet (for checking by eye) | `design/local_runs/ml/armD_train/detector_crop_sheet.png` |
