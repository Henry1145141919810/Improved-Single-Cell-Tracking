# Results

Every number on this page is on the same input: a 2,067-frame, 15 fps video of a narrow microfluidic channel,
5845 × 647 px after background subtraction, with about 80 paramecia in view. The files behind each table are in
[`results/`](../results/); point tables of the runs are in `run_records.zip` in the release.

- [How we measure](#how-we-measure)
- [Baselines vs our trackers](#baselines-vs-our-trackers)
- [All versions](#all-versions)
- [Identity on the gold set](#identity-on-the-gold-set)
- [Where V7's gain comes from](#where-v7s-gain-comes-from)
- [NUDT-MIRSDT infrared benchmark](#nudt-mirsdt-infrared-benchmark)
- [Runtime](#runtime)
- [References](#references)

## How we measure

Nobody has labelled all ~80 cells in 2,067 frames, so two kinds of evidence are used.

**Structure** (tracks with at least 6 points, real detections only):

| Metric | Definition |
|---|---|
| Span | last − first frame + 1 of a track's real detections |
| Mean / median span | over all tracks with ≥ 6 points |
| Tracks ≥ 60% / 90% of video | tracks whose span covers at least 60% / 90% of the 2,067 frames |
| By real points | the same, counting frames with a real detection instead of the span |
| Jumps | consecutive points of one track more than 25 px apart per frame (a sign of a wrong join) |
| Cells tracked per frame | mean number of track points per frame |

**Identity** (the gold set, [`results/gold_set/`](../results/gold_set/)):

- `gold_links.csv`: 72 human judgements of whether the track pieces on either side of a junction are the same cell
  (55 "same", 17 "different"). Sides are limited to 4 frames around the junction.
- `gold_ghosts.csv`: 33 labelled stretches where a tracker may be running on noise (18 noise, 15 real cells).
- A claim is scored only if a tracker has a point within 1.5 px of both sides of the junction (4 px for YOLO boxes),
  so denominators differ between trackers.
- *Balanced accuracy* = mean of the share of "same" claims kept together and the share of "different" claims kept
  apart; joining everything, or nothing, scores 0.5. It is reported only when at least 10 "different" claims are scored.
- The claims were sampled at joins made by V4/V5-era trackers (before V6 existed), so the gold set is a check of those
  joins, not a full ground truth.

The scorer is [`paramecium_tracker_v4_to_v6/design/analysis/score_arms.py`](../paramecium_tracker_v4_to_v6/design/analysis/score_arms.py);
the same code scores V4–V7 and the ML baselines.

## Baselines vs our trackers

| | Fiji / TrackMate | V1 | YOLO26s + ByteTrack | Trackastra on V5's detections | V5 | **V7 (final)** |
|---|---:|---:|---:|---:|---:|---:|
| Cells tracked per frame | 45.8 | 65.4 | 81.2 | 79.7 | 80.9 | 83.5 |
| Tracks (≥ 6 points) | 3,218 | 3,027 | 1,616 | 2,909 | 346 | 290 |
| Mean / median span (frames) | 31 / 19 | 52 / 33 | 117 / 66 | 57 / 32 | 549 / 340 | **651 / 456** |
| Tracks ≥ 400 frames | 2 | 5 | 77 | 22 | **159** | 155 |
| Tracks ≥ 60% of video | 0 | 0 | 3 | 0 | 43 | **54** |
| Gold: same cell kept together | – | – | 13/41 | 8/55 | **51/55** | 32/43 |
| Gold: different cells kept apart | – | – | **9/9** | 16/17 | 3/17 | 5/9 |
| Training labels | none | none | 27,345 boxes | pretrained | none | none |

- **Fiji / TrackMate**: LoG detection (radius 12.5 px), Simple LAP linking (20 px, gap closing up to 4 frames and
  40 px). Its round kernel responds weakly to elongated, dim and wall-hugging cells. Values from our midterm report.
- **V1**: single-frame rule detection plus frame-to-frame linking (velocity prediction, 20 px radius, up to 4 missed
  frames). Values from our midterm report.
- **YOLO26s + ByteTrack**: a YOLO26s detector fine-tuned for 40 epochs on 3,112 tiles with 27,345 boxes taken from
  V5's detections (frames 1860–2066 held out), then the ByteTrack tracker built into Ultralytics. On held-out frames
  it reproduces 92.5% of V5's detections at 89.6% precision.
- **Trackastra**: a pretrained transformer linker (`general_2d`) run on V5's detections.

What this shows:

- **Detection is not where the ML baseline falls behind.** Its weak spot is cells under 8 px apart (both cells found
  in 27 of 199 such pairs). Because the detector was trained on V5's detections, this comparison cannot rank detection.
- **Linking decides track length.** ByteTrack fed V5's own detections still keeps 3 tracks covering 60% of the video
  (mean span 144). Trackastra reproduces 98.8% of V5's consecutive-frame links but by design does not bridge gaps, so
  its tracks are as short as V5's tracks cut at every gap (mean span 57 in both).
- **Identity is a trade-off, not a win.** Our trackers keep the same cell together across gaps far more often; the ML
  trackers wrongly join different cells less often, mainly because they rarely join anything across a gap. The gold
  claims were sampled at our own joins, so the gold set cannot say which approach has better identity overall.

Full write-up of the ML baseline: [`results/ml_baseline/07_ML_baseline_results.md`](../results/ml_baseline/07_ML_baseline_results.md).

## All versions

<p align="center"><img src="media/fig_versions.png" width="820" alt="track length of every version"></p>

| | Fiji | V1 | V2 | V3 | V4 | V5 | V5 + wall-dir | V7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tracks (≥ 6 points) | 3,218 | 3,027 | 1,705 | 630 | 340 | 346 | 395 | 290 |
| Mean span (frames) | 31 | 52 | 89 | 339 | 558 | 549 | 476 | **651** |
| Median span (frames) | 19 | 33 | 49 | 194 | 360.5 | 340 | 306 | **456.5** |
| Tracks ≥ 60% / ≥ 90% of video (span) | 0 / 0 | 0 / 0 | 0 / 0 | 27 / – | 43 / 20 | 43 / 19 | 31 / 11 | **54 / 28** |
| Tracks ≥ 60% / ≥ 90% (real points) | – | – | – | – | 35 / 8 | 35 / 7 | 24 / 7 | **46 / 25** |
| Tracks spanning all 2,067 frames | – | 0 | 0 | 3 | 11 | 12 | 6 | **15** |
| Jumps > 25 px/frame | – | 41 | 642 | 192 | 116 | **113** | **113** | 115 |
| Gold: same kept together (of 43 common) | – | – | – | – | **41** | **41** | 40 | 32 |
| Gold: different kept apart (of 9 common) | – | – | – | – | 1 | 1 | 4 | **5** |
| Ghosts: noise cut / real kept (18 / 15) | – | – | – | – | 11 / 10 | 11 / 10 | 11 / 10 | 6 / 13 |

Bold: best among V4–V7. Fiji and V1–V3 from our midterm report (V1 jumps and "spanning all frames" and all V2 values
use its ≥ 5-point filter;
V3's filter is not stated there). V4–V7 rescored with one scorer. Source:
[`results/version_metrics/metrics_v7.md`](../results/version_metrics/metrics_v7.md).

## Identity on the gold set

**All 72 claims, each version scored where it can be:**

| | V4 | V5 | V5 + wall-dir | V7 |
|---|---:|---:|---:|---:|
| Same cell kept together | **51/55** | **51/55** | 50/55 | 32/43 |
| Different cells kept apart | 1/17 | 3/17 | **11/17** | 5/9 |
| Right / scored | 52/72 | 54/72 | **61/72** | 37/52 |
| Balanced accuracy | 0.493 | 0.552 | **0.778** | n/a (9 "different" scored) |

20 claims cannot be scored for V7 because it has no point within 1.5 px of one side (for 16 of them, no point within
6 px: V7 has no detection of that cell at that moment).

**Paired tests on the claims both versions can score** (two-sided exact sign test on the discordant claims):

| Reference | Other | Claims | Scored by both | Reference right, other wrong | Other right, reference wrong | p |
|---|---|---|---:|---:|---:|---:|
| V5 | V7 | same | 43 | 10 | 1 | 0.012 |
| V5 | V7 | different | 9 | 1 | 5 | 0.22 |
| V5 + wall-dir | V7 | same | 43 | 9 | 1 | 0.021 |
| V5 + wall-dir | V7 | different | 9 | 3 | 4 | 1.0 |
| V5 | V5 + wall-dir | different | 17 | 0 | 8 | 0.008 |

**Reading.** The wall-direction check of V5 + wall-dir fixes wrong joins of different cells (3/17 → 11/17) at almost no cost to
same-cell claims, but the rule was designed from errors in these labels, so the gain is in-sample (a held-out blind
review was prepared but not labelled). V7 joins different cells least often on the 9 common "different" claims (not
significant) and is worse than V5 and V5 + wall-dir at keeping the same cell together (p = 0.012 and 0.021, no correction for
multiple tests).

**One score hides the trade-off.** A trivial rule "join if the gap is at most 8 frames" (8 picked on the same claims)
scores a higher balanced accuracy (0.673) than V5 (0.552): a single identity score mostly measures how far a tracker
bridges. That is why "same" and "different" claims are always reported separately here.

## Hardening (V7\*)

After Final Project Day the V7 modules were run from one entry point (`r5_final_strong`, "V7 integrated") and
hardened step by step. Full video, main tracks with at least 6 points; Case A / B = audited dense-overlap events (10
continuity events; 21 swap or contamination events). These runs come from the teammate's hardened release, which is
not yet in this repository.

| Variant | Tracks | Mean span | ≥ 400 frames | ≥ 60% | ≥ 90% | ≥ 90% detected | Jumps | Case A | Case B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V7 integrated | 279 | **675** | 149 | **53** | **32** | **28** | **117** | 0/10 | 0/21 |
| + three overlap-split fixes | 291 | 647 | 152 | 52 | 29 | 21 | 124 | **8/10** | **21/21** |
| + conservative overlap hold | 294 | 642 | 156 | 51 | 28 | 19 | 120 | **8/10** | **21/21** |
| + multi-round elimination, strict tier | 327 | 573 | **162** | 46 | 25 | 19 | 119 | **8/10** | **21/21** |
| + multi-round elimination, tight tier (V7\*) | 309 | 611 | 159 | 48 | 30 | 21 | 119 | **8/10** | **21/21** |

V7\* adds 35 dim-cell bridges (644 points). Audits: all 5 sampled interior breaks of V7\* are genuine fades or correctly
refused swaps; in 250 of 252 windows where a dim cell drifts through a dense overlap (99.2%), no unowned target is
visible in the frame.

## Robustness: before (V5) and after (V7) the dimensionless formulation

99 full-video runs without retuning. Suites 1–2 compare the layer-1 stitchers on identical pre-stitch fragments
(Jaccard index of the join set; span drift relative to each system's nominal run); suite 3 compares the ghost rules
(Jaccard index of the removed-point set). Data and script: [results/robustness_99run](../results/robustness_99run/).

<p align="center"><img src="media/robustness_99run.png" width="900" alt="robustness study"></p>

| Suite | System | Min Jaccard ±20% | Min Jaccard ±30% | Max span / point drift |
|---|---|---:|---:|---:|
| 1. Cost gate ±10–30% | V5 (pixel) | 86.2% | 74.7% | −16.9% |
| | **V7 (dimensionless, multi-round)** | **93.0%** | **87.6%** | **−5.1%** |
| 1. Spatial / scale parameters | V5 (pixel radii) | 75.7% | 63.4% | −21.7% |
| | **V7 (L, v0, wall pool)** | **77.6%** | **67.9%** | **+13.1%** |
| 1. Joint (gate + scales) | V5 (pixel) | 59.3% | 49.4% | +35.8% / −31.9% |
| | **V7 (dimensionless, multi-round)** | **74.9%** | **65.8%** | **+18.3% / −12.4%** |
| 2. Rescaling 0.7–1.3× | V5 (fixed pixel constants) | 75.3% | 65.0% | +31.2% / −17.0% |
| | V7 as implemented (auto L, v0; pixel wall buffers) | 70.1% | 62.4% | +9.1% / −3.0% |
| | **V7 fully dimensionless** | **92.2%** | **92.2%** | **≤ 1.2%** |
| 3. Ghost pruning, brightness drift | V5 (fixed grey/area rules) | 70.1% | 57.8% | +61.8% / −38.5% |
| | **V7 (self-calibrated, dimensionless)** | **100.0%** | **100.0%** | **0.0%** |
| 3. Ghost pruning, brightness + scale drift | V5 (fixed grey/area rules) | 39.7% | 24.5% | +289.6% / −64.2% |
| | **V7 (self-calibrated, dimensionless)** | **100.0%** | **100.0%** | **0.0%** |

Nominal runs: V7 stitcher 344 tracks, mean span 546.7, 119 jumps; V5 360 tracks, mean span 520.6, 120 jumps.

## Where V7's gain comes from

The archived stage outputs of the V7 run (all output tracks counted; coverage by real detections, so values differ
slightly from the tables above). Source: [`results/v7_provenance/`](../results/v7_provenance/).

| Stage | Tracks | Mean span (frames) | Tracks with ≥ 90% of frames detected | Jumps |
|---|---:|---:|---:|---:|
| Online tracker + reverse pass + V5-style stitching | 380 | 500 | 14 | 116 |
| Stitching replaced by layer 1 (ghost clean-up, soft stitch) | 320 | 587 | 22 | 115 |
| + layer 2 (dim-cell bridges) = V7 | 299 | 632 | 25 | 115 |

With V5-style stitching, V7's online tracker gives fewer long tracks than V5 (29 vs 43 covering 60% of the video):
V7's gain comes from the two new offline layers. Running layer 2 after layer 1 matters: when short dim fragments
entered the global stitch first, they captured the ends of long tracks (tracks ≥ 90% fell from 22 to 14).

## NUDT-MIRSDT infrared benchmark

Does the tracker transfer to a different kind of video? NUDT-MIRSDT [6] has 20 test sequences of thermal-infrared
video with one small moving target each. We score with a line-by-line Python port of the dataset authors' evaluation
code, which reproduces their published counts exactly, and compare with the 24 published methods in Table 2 of
DeepPro [7].

**Protocol** (the same for both codes, frozen before each code's single test run):

1. A frame adapter subtracts the sequence median and divides by the noise level.
2. Area, distance and brightness settings are rescaled by target size, speed and brightness measured on the training
   sequences.
3. One brightness factor and ghost cleaning on/off are chosen on 20 of the 80 training sequences by a rule written in
   advance: highest Pd with Fa ≤ 3, otherwise lowest Fa.

| Method (group) | SNR ≤ 3: Pd ↑ | SNR ≤ 3: Fa ↓ | All 20: Pd ↑ | All 20: Fa ↓ |
|---|---:|---:|---:|---:|
| SRSTT (best classical) | 69.94 | 6.12 | 90.63 | 3.35 |
| AGPCNet (best single-frame deep) | 31.76 | 176.38 | 55.47 | 85.56 |
| DeepPro (best multi-frame deep) | 95.84 | 0.52 | 98.50 | 0.72 |
| Ours, V5 code (rank of 25) | 45.94 (8th) | 117.30 (23rd) | 55.00 (16th) | 48.41 (22nd) |
| **Ours, V7 code** (rank of 25) | **47.45 (8th)** | 128.72 (24th) | **60.73 (13th)** | 53.20 (22nd) |

Pd = share of targets found (%, higher is better); Fa = false-alarm pixels per 10⁵ pixels (lower is better);
SNR ≤ 3 = the 8 hardest test sequences. Published rows: the best of each group by SNR ≤ 3 Pd.

<p align="center"><img src="media/nudt_pd_vs_fa_v5_v7.png" width="820" alt="NUDT-MIRSDT Pd vs Fa"></p>

- On the hard subset, detection beats all 11 single-frame deep networks and 6 of 8 classical methods.
- False alarms are the weakness: with V5, 87% of false pixels come from false tracks on changing background clutter
  in three sequences. V7 makes target tracks more complete (Pd up in five sequences, e.g. 53 → 100 and 72 → 99) but
  also keeps more false tracks on clutter, so Fa rises slightly.
- Four very faint targets (2–5 grey levels after background subtraction) give no output with either code.
- Caveats: our settings used training labels (target statistics and a small grid), our runs see all 100 frames of a
  sequence, and the export writes whole threshold blobs, which raises Fa.

Per-sequence tables: [`results/nudt_mirsdt/`](../results/nudt_mirsdt/README.md) (V5) and
[`results/nudt_mirsdt/V7/`](../results/nudt_mirsdt/V7/README.md) (V7).

## Runtime

| Run | Time | Machine |
|---|---|---|
| V7, full video (archived run) | about 1 h 37 min: online + reverse run about 1 h 30 min (of which online 43 min and reverse tracking 42 min), offline layers about 6.5 min | laptop, AMD Ryzen 9 8940HX, CPU only |
| V5, full video | about 21 min | desktop CPU |
| V7, 150-frame sample | about 1 min | laptop CPU |

## References

1. J. Schindelin et al., "Fiji: an open-source platform for biological-image analysis," *Nature Methods* 9, 676–682, 2012.
2. D. Ershov et al., "TrackMate 7: integrating state-of-the-art segmentation algorithms into tracking pipelines," *Nature Methods* 19, 829–832, 2022.
3. Ultralytics, YOLO26 (software, `ultralytics` 8.4.222), https://docs.ultralytics.com/models/yolo26/.
4. Y. Zhang et al., "ByteTrack: multi-object tracking by associating every detection box," ECCV 2022, arXiv:2110.06864.
5. B. Gallusser and M. Weigert, "Trackastra: transformer-based cell tracking for live-cell microscopy," ECCV 2024, arXiv:2405.15700.
6. R. Li et al., "Direction-coded temporal U-shape module for multiframe infrared small target detection," *IEEE TNNLS*, 2023, doi:10.1109/TNNLS.2023.3331004. Dataset and evaluation code: https://github.com/TinaLRJ/Multi-frame-infrared-small-target-detection-DTUM.
7. R. Li et al., "Probing deep into temporal profile makes the infrared small target detector much better" (DeepPro), arXiv:2506.12766, 2025.
