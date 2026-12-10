# Version history

Seven iterations on the same video. Each row of the summary links to what changed, why, and what it cost.
Numbers: [docs/results.md](results.md#all-versions).

Names follow the final report. The wall-direction diagnostic `t4_reversal`, called V6 in the slides and the demo video,
is **V5 + wall-dir** here (code alias `v6`). The report's **V6** is the layer-1 stage of the V7 run, and **V7\*** is the
hardened V7 finished after Final Project Day.

| Version | Variant name | Mean span | Tracks ≥ 60% | Code |
|---|---|---:|---:|---|
| V1–V3 | – | 52 / 89 / 339 | 0 / 0 / 27 | [earlier_versions](../earlier_versions/) (midterm-era code, not split by version) |
| [V4](#v4-finished-baseline-of-record) | `rs69_fix_stitch` (`v4`) | 558 | 43 | [paramecium_tracker_v4_to_v6](../paramecium_tracker_v4_to_v6/) |
| [V5](#v5-a-measurable-rebuild) | `t2_final` (`v5`) | 549 | 43 | [paramecium_tracker_v4_to_v6](../paramecium_tracker_v4_to_v6/) |
| [V5 + wall-dir](#v5--wall-dir-wall-direction-diagnostic) | `t4_reversal` (`v6`) | 476 | 31 | [paramecium_tracker_v4_to_v6](../paramecium_tracker_v4_to_v6/) |
| [V6](#v6-video-calibrated-scales-ghost-model-and-layer-1-stitching) | layer-1 stage of the V7 run | 606 | 52 | [paramecium_tracker_v7](../paramecium_tracker_v7/) (`archived_v7_run_scripts/`) |
| [V7](#v7-dim-cell-bridging-layer-2) | `r5_final_strong` (`v7`) | **651** | **54** | [paramecium_tracker_v7](../paramecium_tracker_v7/) |
| [V7\*](#v7-hardening-and-robustness-final) | hardened V7 | 611 | 48 | not yet in this repository |

## Up to the midterm: V1 → V4 (in development)

- **V1**: single-frame cues (threshold, area, shape) and frame-to-frame linking with a velocity prediction.
- **V2**: a self-verifying two-frame motion "dipole": a moving cell leaves a bright/dark pair in the frame
  difference, which confirms a detection.
- **V3**: track history decides where and how dimly to look: a local search around each track with a lowered
  threshold. Mean span 339; first tracks covering 60% of the video.
- **V4** (preliminary at the midterm): bidirectional high-similarity matching. It exposed a new failure mode,
  *ghost* tracks that keep running on noise after the real cell is lost:

<p align="center"><img src="media/en_fig_v4_ghost.png" width="760" alt="ghost tracks"></p>

What became of the midterm plan:

| Midterm plan | Outcome |
|---|---|
| Recursive median cleanup of blobs holding ≥ 2 track predictions | Built into the detection layer (V4 finished) |
| Overlap judgment and position-based Gaussian-mixture splitting | Position-prior splitting of merged blobs is part of the final online tracker; V7 first counts the cells in a blob by its total brightness |
| Ghost removal with an area condition | Ghost trimming in V4 finished; replaced by an HMM ghost model in V7 |
| Parallel timelines (keep several hypotheses, decide later) | Not built as such; event replay and offline repair with the whole video took its role |
| Human audit of 71 tracking events | Labelled; identity was then checked with blind reviews and the 72-claim gold set |

## V4 finished: baseline of record

V4's midterm design (mutual matching, dynamic continuation, overlap splitting with a shape check, backward search,
wall-perimeter stitching) plus ghost trimming and three later additions: dipole continuation (V2's motion signal,
reused only as a fallback for an isolated track that finds no match), reverse tracking, and duplicate-ride cleanup
(removing a second track that follows the same cell).

Result: mean span 558 frames, jumps 561 → 116, 43 tracks covering 60% of the video. On the gold set it keeps the same
cell together in 51/55 claims but keeps different cells apart in only 1/17.

## V5: a measurable rebuild

**Why.** V4 had grown by accretion: many interacting rules, hard thresholds and an offline replay that crashed. We
could not tell which rule caused which error.

**What changed.**

- Toolchain: a regression harness that reproduces all 32 output files of the V4 reference run, a fixed replay of the
  offline stages from saved online results, and an exact stitch-only replay that takes seconds instead of a 22-minute
  full run.
- Every stitching fix became a switch, off by default, kept only if it passed a rule fixed before it was run. Adopted:
  an own-speed gate (a join must agree with the cell's own recent speed; 0.17% false rejects on 65,191 high-confidence
  steps), a crossing check, true perimeter distance along walls, and a tail check on reverse-tracking joins.
- Rejected after measurement: a smooth wall weighting (dropped 25–45% of joins and many long tracks); unsupervised
  ghost clustering (23 vs 21 of 32 blind-labelled segments right, p = 0.80, so the old rules stayed); a copy of the forward tracker in
  the reverse pass (fewer long tracks on 500-frame windows, 9× slower); an orientation-cost variant (no fewer identity
  jumps in blind review, 4 vs 4).

**Result.** Mean span 549, 43 tracks covering 60%, jumps 116 → 113; gold 54/72 right (V4: 52/72). A blind review of 59
joins located the remaining errors: joins along a wall with a gap of at least 19 frames were wrong 7 of 16 times,
against 6 of 43 for all other joins.

## V5 + wall-dir: wall-direction diagnostic

**Why.** In a narrow channel a cell often slides along a wall, stops and turns back; the stitcher then joined the end of
one cell to the start of a different cell moving the other way.

**What changed.** A direction check on wall and perimeter joins: if both ends move at least 2 px per frame and their
directions in the local wall frame are nearly opposite (cosine below −0.8) with a displacement above 10 px, the join is
refused and only the freed ends are re-matched (70 joins dropped, 20 re-linked).

<p align="center"><img src="media/v6_reversal_check.gif" width="760" alt="V5 + wall-dir: wall-direction check"></p>

**Result.** Different cells kept apart 3/17 → **11/17**, all claims 54 → **61/72** (balanced accuracy 0.552 → 0.778),
same-cell claims almost unchanged (51 → 50/55). The cost: refusing joins shortens tracks (mean span 476, 31 tracks
covering 60%). Caveat: the rule was designed from errors in these labels, so the gain is in-sample.

## V6: video-calibrated scales, ghost model and layer-1 stitching

**Why.** V5 and V5 + wall-dir still broke tracks where cells crossed or faded for tens of frames; online rules with
fixed pixel and grey-level constants could not fix these without risking jumps to other cells. V5 + wall-dir showed
that hard refusals cost track length.

**What changed.** V6 is built on V5, not on V5 + wall-dir: it leaves out the hard wall-direction rule on purpose and
adds a continuous direction-reversal penalty inside the soft stitch instead. Distances and speeds are expressed in
units of the body length and typical speed measured from the video.

- Online: unsure pairs decided last in the frame; rotation-aligned appearance with an orientation cost; cells in a
  merged blob counted by brightness before splitting; damped velocities while waiting inside a blob; protection of
  earlier owners during replay.
- Offline: the HMM ghost model; a seeded reverse pass in which the forward tracks compete (3,761 points, about 42 min);
  layer 1, the soft global stitch.
- Tried and not adopted: a further batch of online changes (a soft cost for backward jumps, a joint loss for choosing
  which tracks share a merged blob, keeping blobs the detector had already split) fragmented the online tracks (final
  tracks covering 90% by real points: 25 → 20).

**Result (stage outputs, main tracks with at least 6 points).** The online pass, ghost model and reverse pass alone
double the tracks with ≥ 90% of frames detected (7 → 14) but, with V5-style stitching, shorten mean span (549 → 509).
Layer 1 then raises mean span to 606 (median 402), tracks covering 60% / 90% of the video to 52 / 25 and tracks with
≥ 90% of frames detected to 22, with jumps 115.

## V7: dim-cell bridging (layer 2)

**What changed.** Layer 2 fits a dim-cell model on faint frames of the confirmed tracks and walks each remaining gap
from both ends, adding real faint detections only where both walks lock onto the same cell.

<p align="center">
<img src="media/stitch_v7.png" width="49%" alt="layer 1 soft stitch">
<img src="media/dim_bridge_v7.png" width="49%" alt="layer 2 dim-cell bridge">
<br><sub>Left: layer 1 joins fragment A to a later fragment B. Right: layer 2 bridges 22 frames where the cell is too faint to detect (green).</sub>
</p>

**Result.** Mean span 606 → **651** (V5: 549), median 456.5, tracks covering 60% / 90% of the video **54/28** (V5:
43/19), 15 tracks spanning all 2,067 frames, jumps 115. On the gold set V7 keeps the same cell together in 32/43 claims and
different cells apart in 5/9; 20 claims cannot be scored. On the 33 labelled ghost stretches, the HMM removes fewer
noise stretches than V5's rules (6 vs 11 of 18) but keeps more real-cell stretches (13 vs 10 of 15).

On the 9 common "different" claims V7 joins different cells least often (4, not significantly fewer than the 5 of
V5 + wall-dir). Its cost is more breaks at same-cell junctions; V5 + wall-dir remains right most often on identity.

## V7\*: hardening and robustness (final)

**Why.** Dense overlaps still corrupted templates and swapped identities (0 of 10 and 0 of 21 audited overlap events
handled correctly), and the single-pass stitch committed ambiguous near-ties.

**What changed.** All modules run from one entry point (137 unit tests in the teammate's release). Three faults in
overlap splitting were fixed, a conservative hold suspends detections inside deeply fused blobs, and the layer-1
stitch became a five-tier multi-round elimination that accepts only unambiguous mutual-best pairs per round.

**Result.** Overlap events 8/10 and 21/21; 30 tracks covering 90% of the video, 159 tracks ≥ 400 frames, mean span 611
(the hardening costs some length against the single-entry-point V7: 675). Frame-by-frame audits found all 5 sampled
interior breaks to be genuine fades or correctly refused swaps; in 250 of 252 windows where a dim cell drifts through a
dense overlap, no unowned target is visible, so the remaining breaks are a limit of 2D imaging. In a 99-run robustness
study ([results/robustness_99run](../results/robustness_99run/)), V7's dimensionless stitcher halves the worst-case
span drift of V5's pixel stitcher under ±30% parameter changes, and its ghost features are unchanged by 0.7–1.3×
contrast and scale drift.

**Why V7\* is the final version.** It keeps long tracks and removes the dense-overlap and near-tie failures of the
single-pass versions, preferring a visible break to a silent identity swap.

## Next

- Find out why V7 breaks same-cell junctions: inspect the 10 claims V5 keeps and V7 loses; compare the hard
  wall-direction rule of V5 + wall-dir with V7's continuous penalty on the same claims.
- Express the remaining pixel wall buffers in units of the body length (the robustness study shows this makes
  link agreement under 0.7–1.3× rescaling rise to 92–97%).
- Measure identity out of sample: label the prepared blind review, and add gold claims at V7's own joins and bridges
  (only 1 of 21 bridges meets a current claim).
- Test V7's online changes one at a time, keeping only those that lengthen tracks without new errors.
- Speed: cache the online pass, and run reverse tracking only from tracks that start well after the first frame (today
  every track not starting at frame 0 is seeded).
- Infrared data: a clutter model learned from each sequence, like the dim-cell model.
