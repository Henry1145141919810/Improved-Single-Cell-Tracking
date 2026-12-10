<h1 align="center">Tracking Dense, Dim Paramecia in a Microfluidic Channel</h1>

<p align="center">
<b>Long tracks for ~80 faint, touching cells — classical computer vision, no labelled training data, laptop CPU.</b>
</p>

<p align="center">
<a href="#demo">Demo</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#results">Results</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#reproducing-the-results">Reproduce</a> ·
<a href="#repository-layout">Layout</a> ·
<a href="#version-history">Versions</a> ·
<a href="#citation">Citation</a>
</p>

<p align="center">
<a href="https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking/actions/workflows/tests.yml"><img src="https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
<a href="https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking/actions/workflows/smoke.yml"><img src="https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking/actions/workflows/smoke.yml/badge.svg" alt="smoke test"></a>
<img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT license"></a>
<img src="https://img.shields.io/badge/training%20labels-none-success" alt="no training labels">
</p>

<p align="center">
<img src="docs/media/hero_v7.gif" width="900" alt="V7 tracks on part of the channel">
<br><sub>Final tracker (V7) on part of the channel. Each colour is one track with its recent path.</sub>
</p>

**The problem.** A 2,067-frame, 15 fps microscope video (5845 × 647 px after background subtraction) of about 80
paramecia swimming in a narrow microfluidic channel. Cells peak at a grey level of about 20 of 255, touch and cross
all the time, fade for tens of frames near the walls, and reverse direction at them. Fiji / TrackMate, the tool
experimentalists use, keeps a cell for 31 frames on average (about 2 s).

**What this repository does.** Seven tracker iterations, V1 to V7 (one line each in
[Version history](#version-history)), measured on the same video with one scorer and a human-labelled gold set. The
final tracker **V7** keeps a cell for **651 frames on average (43 s)**; **54** of its tracks cover at least 60% of the
video. A modern ML baseline (YOLO26s + ByteTrack) keeps 3.

**Version names.** This repository follows the final report. The post-midterm iterations are **V5** (modular
rebuild), **V6** (video-calibrated scales, HMM ghost model and layer-1 soft stitching; the layer-1 stage of the V7 run)
and **V7** (V6 + layer-2 dim-cell bridging). The wall-direction diagnostic `t4_reversal`, called V6 in the slides and
the demo video, is **V5 + wall-dir** here; its code alias `win_entry.py v6` is unchanged. A hardened V7 (**V7\***)
was finished after Final Project Day; its results are [below](#hardening-and-robustness), and its code is not yet in
this repository.

## Highlights

- **21× longer tracks than Fiji / TrackMate** (mean span 651 vs 31 frames), 5.6× longer than YOLO26s + ByteTrack (117).
- **54 tracks cover ≥ 60% of the video, 28 cover ≥ 90%, 15 span all 2,067 frames**, with no labelled training data.
- **Linking, not detection, decides track length.** ByteTrack fed our own detections still keeps only 3 tracks over 60%;
  our gain comes from how we link, wait through contacts and repair gaps offline.
- **Identity is a trade-off.** On the 52 gold claims that V4, V5, V5 + wall-dir and V7 can all be scored on, V7 keeps the same cell together
  less often than V5 and V5 + wall-dir (32 of 43 vs 41 and 40) and keeps different cells apart more often (5 of 9
  vs 1 and 4; not significant). V5 + wall-dir is right most often overall (details below).
- **Robust to parameter and scale changes.** In 99 full-video runs, V7's dimensionless stitcher halves the worst-case
  span drift of V5's pixel stitcher under ±30% joint parameter changes (35.8% → 18.3%), and V7's normalised ghost
  features are unchanged by 0.7–1.3× contrast and scale drift, where V5's fixed rules fall to 24.5% agreement.
- **Transfers to another modality.** On the NUDT-MIRSDT infrared small-target benchmark, V7 ranks 8th of 25 methods
  in detection on the 8 hardest test sequences (13th on all 20 sequences), with settings rescaled from training
  statistics; false alarms are its weakness (22nd).

## Demo

**Demo video (3 min 26 s, captions, no narration)** — what the problem is, why simple trackers fail, how V7 works, the
whole video with tracks, and the results.

**[Watch the demo video (MP4, 1080p, 58 MB)](https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking/releases/download/v1.0.0/CIS5810_Group28_Demo_Video.mp4)**

<sub>From the <a href="https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking/releases/tag/v1.0.0">v1.0.0 release</a>, together with the slides.</sub>

**Short clips** (all from the real video; contrast boosted for display):

<table>
<tr>
<td width="50%"><img src="docs/media/problem_reveal.gif" width="100%" alt="the data"></td>
<td width="50%"><img src="docs/media/baseline_vs_v7.gif" width="100%" alt="frame-to-frame linking vs V7"></td>
</tr>
<tr>
<td><b>The data.</b> A stored frame looks black (cells peak near grey 20 of 255). After background subtraction and a contrast stretch: dim, elongated cells, some touching, and wall residue.</td>
<td><b>Frame-to-frame linking vs V7</b>, same 6 s, same crop. Frame-to-frame linking hands out 57 IDs, V7 16. This window was hand-picked: over all windows of similar density, frame-to-frame linking hands out a median of 1.7× as many IDs as V7, not the 3.6× seen here.</td>
</tr>
<tr>
<td colspan="2"><img src="docs/media/ml_vs_v7.gif" width="100%" alt="YOLO26s + ByteTrack vs V7"><br><b>YOLO26s + ByteTrack vs V7</b> on one example window. Over the whole video, YOLO26s + ByteTrack keeps 3 tracks covering 60% of the video; V7 keeps 54.</td>
</tr>
</table>

## How it works

V7 runs in two passes over the background-subtracted video. Distances and speeds are scaled by the body length and
typical speed **measured from the video itself**, and only real detections are written out: predictions are used
internally but never delivered as track points.

```mermaid
flowchart LR
    R["Raw frames"] --> B["Background subtraction<br/>(chunked median)"]
    B --> D1
    subgraph P1["Pass 1 · online, frame by frame"]
        direction TB
        D1["1 · Detect<br/>strict seeds + local search"] --> D2["2 · Mutual matching"]
        D2 --> D3["3 · Split merged blobs, wait in contact"]
        D3 --> D4["4 · Event replay"]
    end
    D4 --> O5
    subgraph P2["Pass 2 · offline, whole video in view"]
        direction TB
        O5["5 · HMM ghost cleaning"] --> O6["6 · Reverse tracking"]
        O6 --> O7["7 · Soft global stitching"]
        O7 --> O8["8 · Dim-cell bridging"]
    end
    O8 --> T["Tracks<br/>(real detections only)"]
```

| Step | What it does |
|---|---|
| **1. Detect** | Strict thresholds start new tracks. Around each existing track a local search with a lower threshold re-finds a fading cell: 44% of V7's points come from it, and 93% of those are below the full-frame brightness gate. |
| **2. Mutual matching** | A track and a detection are paired only if each ranks the other first (cost on distance, area, brightness and rotation-aligned appearance). Unsure pairs are decided last, after the clear pairs in the frame. |
| **3. Split and wait** | Touching cells that merge into one blob are split so each keeps its own point (8% of points); the number of cells in a blob is first estimated from its total brightness. A track that loses its cell inside a blob waits nearby on a damped copy of its pre-contact velocity. |
| **4. Event replay** | Only when a track breaks unexpectedly, a short window is replayed from a saved state, protecting the earlier owner of a contested blob. |
| **5. Ghost cleaning** | An HMM calibrated on this video's background finds stretches where a track runs on noise after its cell is gone, and cuts them, while protecting healthy track tails. |
| **6. Reverse tracking** | From every track that does not start at frame 0, the same tracker runs backward in time, competing with the forward tracks for detections, to recover the missed start (3,761 points). |
| **7. Soft stitching** | One global assignment pairs track ends with later starts. Costs are continuous instead of hard gates: scaled by body length and each cell's own speed, measured along the wall near walls, with a penalty when the two ends move in opposite directions (507 joins, median gap 13 frames). |
| **8. Dim-cell bridging** | A dim-cell model learned from faint frames of this video's confirmed tracks walks each remaining gap from both ends and keeps a bridge only when both walks lock onto the same cell (21 bridges, 747 points, median gap 25 frames). |

<details open>
<summary><b>Each step on the real video</b></summary>

<table>
<tr>
<td width="50%"><img src="docs/media/step_detect_split.gif" width="100%" alt="steps 1 and 3: two touching cells in one blob are split so each track keeps its point"><br><b>Steps 1 + 3.</b> Two cells merge into one blob (frames 1101–1105); splitting keeps a point for each, and both tracks leave the contact with their own identity.</td>
<td width="50%"><img src="docs/media/step_association.gif" width="100%" alt="steps 1 and 2: local search keeps a fading cell"><br><b>Steps 1 + 2.</b> The cell fades to grey 10–16, below the full-frame threshold; the local search around its track keeps finding it for 25 frames.</td>
</tr>
<tr>
<td><img src="docs/media/step_contact.gif" width="100%" alt="step 3: a track waits through a contact"><br><b>Step 3.</b> A dim cell disappears into a bright one for three frames; its track waits on its pre-contact velocity and re-finds it 13 px from the prediction.</td>
<td><img src="docs/media/step_ghost.gif" width="100%" alt="step 5: a ghost track end is cut"><br><b>Step 5.</b> A track keeps running on noise after its cell is lost (a human-labelled ghost); the end is cut back. Shown with the V4–V6 rules on an earlier run; V7 does the same job with an HMM.</td>
</tr>
<tr>
<td><img src="docs/media/step_reverse.gif" width="100%" alt="step 6: reverse tracking recovers a missed start"><br><b>Step 6.</b> A track first found at frame 1296 is followed backward and gains 38 points (2.5 s) of its missed start.</td>
<td><img src="docs/media/step_stitch.gif" width="100%" alt="step 7: soft stitch joins two fragments"><br><b>Step 7.</b> Fragment A ends, fragment B starts 10 frames later 115 px ahead along A's heading; the soft stitch joins them.</td>
</tr>
<tr>
<td><img src="docs/media/step_dim_bridge.gif" width="100%" alt="step 8: dim-cell bridge across a faint gap"><br><b>Step 8.</b> A 22-point dim-cell bridge (green) across 22 frames where the cell is too faint to detect (grey 6; typical tracked point: 18).</td>
<td><img src="docs/media/v6_reversal_check.gif" width="100%" alt="V5 + wall-dir refuses a join"><br><b>V5 + wall-dir</b> (diagnostic, not in V7): a join of two ends moving in opposite directions along a wall is refused.</td>
</tr>
</table>

</details>

More detail, with the module that implements each step: [docs/method.md](docs/method.md).

## Results

All numbers are on the same 2,067-frame video. *Span* = last − first frame + 1 of a track's real detections; tracks
with at least 6 points. *Gold* = 72 human judgements of whether the pieces on either side of a junction are the same
cell; a claim is scored only if the tracker has a point within 1.5 px of both sides, so denominators differ.

<p align="center"><img src="docs/media/fig_versions.png" width="820" alt="track length of every version"></p>

**Baselines vs our trackers**

| | Fiji / TrackMate | V1 | YOLO26s + ByteTrack | Trackastra on V5's detections | V5 | **V7 (final)** |
|---|---:|---:|---:|---:|---:|---:|
| Cells tracked per frame | 45.8 | 65.4 | 81.2 | 79.7 | 80.9 | 83.5 |
| Tracks (≥ 6 points) | 3,218 | 3,027 | 1,616 | 2,909 | 346 | 290 |
| Mean / median span (frames) | 31 / 19 | 52 / 33 | 117 / 66 | 57 / 32 | 549 / 340 | **651 / 456** |
| Tracks ≥ 400 frames | 2 | 5 | 77 | 22 | **159** | 155 |
| Tracks ≥ 60% of the video | 0 | 0 | 3 | 0 | 43 | **54** |
| Gold: same cell kept together | – | – | 13/41 | 8/55 | **51/55** | 32/43 |
| Gold: different cells kept apart | – | – | **9/9** | 16/17 | 3/17 | 5/9 |
| Training labels | none | none | 27,345 boxes | pretrained | none | none |

Fiji and V1 from our midterm report (same video, same filter; gold not scored). The YOLO detector was fine-tuned on
tiles labelled with V5's detections, so this comparison measures linking, not detection.

**Identity.** On the 52 gold claims that V4, V5, V5 + wall-dir and V7 can all be scored on
(43 "same", 9 "different"):

| | V4 | V5 | V5 + wall-dir | V7 |
|---|---:|---:|---:|---:|
| Same cell kept together (of 43) | **41** | **41** | 40 | 32 |
| Different cells kept apart (of 9) | 1 | 1 | 4 | **5** |
| Right in total (of 52) | 42 | 42 | **44** | 37 |

Reading this table: V7 keeps different cells apart most often on these 9 claims, but not significantly (p = 0.22
against V5, 1.0 against V5 + wall-dir), and 8 of the 17 "different" claims cannot be scored for V7 at all (V5 +
wall-dir is right on 7 of them). V7 keeps the same cell together less often than V5: V5 is right and V7 wrong on 10 "same" claims, the reverse
on 1 (paired sign test p = 0.012). V5 + wall-dir's gain comes from a rule designed on these labels, so it is
in-sample.
V7, in its hardened form V7\*, is still the final tracker because its tracks are the longest and it avoids forced
joins in dense overlaps. Fixing its same-cell breaks is the first item of
future work ([docs/history.md](docs/history.md#next)).

### Hardening and robustness

**Hardened V7 (V7\*).** After Final Project Day the V7 modules were run from one entry point and hardened step by step
(full video, main tracks with at least 6 points; Case A / B = audited dense-overlap events: 10 continuity events and 21
swap or contamination events):

| Variant | Tracks | Mean span | ≥ 400 frames | ≥ 60% | ≥ 90% | ≥ 90% detected | Jumps | Case A / B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V7 integrated (`r5_final_strong`, one entry point) | 279 | **675** | 149 | **53** | **32** | **28** | **117** | 0/10 · 0/21 |
| + three overlap-split fixes | 291 | 647 | 152 | 52 | 29 | 21 | 124 | **8/10 · 21/21** |
| + conservative overlap hold | 294 | 642 | 156 | 51 | 28 | 19 | 120 | **8/10 · 21/21** |
| + multi-round elimination, strict tier | 327 | 573 | **162** | 46 | 25 | 19 | 119 | **8/10 · 21/21** |
| **+ multi-round elimination, tight tier = V7\*** | 309 | 611 | 159 | 48 | 30 | 21 | 119 | **8/10 · 21/21** |

The overlap fixes resolve 8 of 10 and 21 of 21 audited overlap events at some cost in length. Frame-by-frame audits of
V7\* found all 5 sampled interior breaks to be genuine fades or correctly refused swaps. In 250 of 252 windows where a
dim cell drifts through a dense overlap (99.2%), no unowned target is visible in the frame: the remaining breaks are a
limit of 2D imaging, not of the linker.

**Robustness before (V5) and after (V7) the dimensionless formulation**, 99 full-video runs, no retuning:

<p align="center"><img src="docs/media/robustness_99run.png" width="900" alt="robustness of V5 and V7 under parameter changes, rescaling and contrast drift"></p>

| Test | V5 | V7 |
|---|---:|---:|
| Joint ±30% change of gate and scales: join agreement (Jaccard) / mean-span drift | 49.4% / +35.8% … −31.9% | **65.8% / +18.3% … −12.4%** |
| 0.7–1.3× rescaling: mean-span drift (V7 as implemented / fully dimensionless) | +31.2% … −17.0% | **+9.1% … −3.0% / ≤ 1.2%** |
| Ghost pruning under 0.7–1.3× brightness + scale drift: agreement | 24.5% | **100.0%** |

Per-run data, the script and notes: [results/robustness_99run](results/robustness_99run/).

**Transfer: NUDT-MIRSDT infrared small targets.** Does the same code work on a different kind of video? We use the
20 thermal-infrared test sequences, each with one small moving target, scored with a line-by-line port of the dataset
authors' evaluation code. Results are ranked against the 24 published methods in Table 2 of the DeepPro paper
([references](docs/results.md#references)). SNR ≤ 3 = the 8 hardest test sequences.

| Method | SNR ≤ 3: Pd ↑ | SNR ≤ 3: Fa ↓ | All 20: Pd ↑ | All 20: Fa ↓ |
|---|---:|---:|---:|---:|
| SRSTT (best classical) | 69.94 | 6.12 | 90.63 | 3.35 |
| AGPCNet (best single-frame deep) | 31.76 | 176.38 | 55.47 | 85.56 |
| DeepPro (best multi-frame deep) | 95.84 | 0.52 | 98.50 | 0.72 |
| Ours, V5 code (rank of 25) | 45.94 (8th) | 117.30 (23rd) | 55.00 (16th) | 48.41 (22nd) |
| **Ours, V7 code** (rank of 25) | **47.45 (8th)** | 128.72 (24th) | **60.73 (13th)** | 53.20 (22nd) |

Pd = share of targets found (%, higher is better); Fa = false-alarm pixels per 10⁵ pixels (lower is better); rank of
25 = rank among the 24 published methods plus that row. Settings were rescaled to the new data and chosen on the
training sequences by a rule fixed in advance, then frozen before a single test run.

All tables, metric definitions and caveats: [docs/results.md](docs/results.md). The CSV/JSON behind every number:
[results/](results/).

## Quick start

Runs V7 on the first 150 frames (10 s of video) in about a minute on a laptop CPU.

```bash
git clone https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking.git
cd Improved-Single-Cell-Tracking
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# sample pack (61 MB): first 150 frames, background-subtracted + raw
gh release download v1.0.0 -p sample_150_frames.zip
python -c "import zipfile; zipfile.ZipFile('sample_150_frames.zip').extractall('paramecium_tracker_v7/data')"

cd paramecium_tracker_v7
python win_entry.py v7             # about 1 min; prints a summary table
python ../tools/render_tracks.py runs/v7/all_track_points.csv data/frames/chunk_only runs/v7/sample.mp4 --gif runs/v7/sample.gif --box 300,0,2200,647 --width 1000
```

Output lands in `paramecium_tracker_v7/runs/v7/` (`all_track_points.csv` with one row per tracked point, the render
`sample.mp4` / `sample.gif`, plus `track_statistics.csv`, `stitch_links.csv`, `ghost_segments.csv` and the other logs)
and one summary row in `paramecium_tracker_v7/runs/comparison.csv`. On the sample our run gives 96 tracks; 79 of them
have real detections in at least 60% of the 150 frames (`tracks_ge_60pct` in `comparison.csv`), and 84 do by span
(`tracks_ge_60pct_span`). The render looks like this:

<p align="center"><img src="docs/media/quickstart_v7_sample.gif" width="820" alt="V7 on the 150-frame sample"></p>

No `gh`? Download `sample_150_frames.zip` from the [release page](https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking/releases/tag/v1.0.0).
Tested with Python 3.12 on Windows 11; the unit tests also run on Ubuntu in CI.

## Reproducing the results

**Short answer:** the reported V5–V7 and ML-baseline tables can be re-scored in seconds from the archived point tables
in `run_records.zip` (release v1.0.0), without the 3.6 GB video; see
[reproduce.md §5](docs/reproduce.md#5-re-score-the-reported-runs-without-rerunning). The NUDT-MIRSDT outputs are in
the same file; Fiji and V1 come from our midterm report. Rerunning a tracker needs the full video, which is not
public (ask the authors).

| What | Command | Time (CPU) |
|---|---|---|
| V7, final tracker | `python win_entry.py v7` in `paramecium_tracker_v7/` | about 1.5 h |
| V4 / V5 / V5 + wall-dir | `python win_entry.py v5` (or `v4`, `v6` for V5 + wall-dir) in `paramecium_tracker_v4_to_v6/` | 20–25 min each |
| Unit tests (no data needed) | `python -m unittest discover -s . -p "test_*.py"` in either tracker folder | seconds (125 + 89 tests) |
| Structure and gold-set scores | `python score_arms.py v7=<run folder>` in `paramecium_tracker_v4_to_v6/design/analysis/` (needs the V5 reference run, [reproduce.md §4](docs/reproduce.md#4-score-a-run)) | seconds |
| ML baselines | see [paramecium_tracker_v4_to_v6/design/ml_baseline](paramecium_tracker_v4_to_v6/design/ml_baseline/README.md) | GPU recommended |
| NUDT-MIRSDT | see [new_modality_benchmark](new_modality_benchmark/README.md) | seconds per test run (dataset download about 1 GB) |

With the full video, place it as `data/frames/chunk_only/` and `data/raw_frames/160_degrees_WithSC/` in the tracker
folder, or point `TRACK_FRAMES` and `TRACK_RAW_FRAMES` at it.

**About V7's reported numbers.** They come from an archived run of the same pipeline in three steps: an online +
reverse run, then a layer-1 script and a layer-2 script, about 1 h 37 min in all. The two scripts are in
[paramecium_tracker_v7/archived_v7_run_scripts](paramecium_tracker_v7/archived_v7_run_scripts/).
`win_entry.py v7` merges the steps into one program with the same stages. The exact code of the archived online pass
was not recovered, so a fresh full `win_entry.py v7` run may not match the reported table point for point. Re-scoring
the archived point table does. Step-by-step guide: [docs/reproduce.md](docs/reproduce.md).

## Repository layout

```
├── paramecium_tracker_v7/       V7, the final tracker (win_entry.py v7), 125 unit tests
│   ├── src/                     detection, matching, splitting, ghost model, reverse tracking, stitching, dim bridging
│   ├── data/                    detector settings, ROI and wall masks, scene scale (frames go here, not in git)
│   └── archived_v7_run_scripts/ the offline scripts behind V7's reported numbers
├── paramecium_tracker_v4_to_v6/ V4, V5, V5 + wall-dir (win_entry.py v4|v5|v6), 89 unit tests
│   └── design/                  scorer and gold set (analysis/, gold/), ML baselines (ml_baseline/)
├── new_modality_benchmark/      NUDT-MIRSDT infrared test: ported V5 and V7 code, scorer, frozen configs
├── results/                     every table behind the report: version metrics, ML baseline, NUDT, gold set, V7 provenance, robustness study
├── tools/                       render_tracks.py (tracks → MP4/GIF), make_sample_data.py
├── presentation/                scripts for the demo clips, the demo video and the report figure
├── earlier_versions/            midterm-era code (interactive batch pipeline, V4 development)
└── docs/                        method, results, reproduction guide, version history, media
```

## Version history

| Version | Key idea | Mean span | Tracks ≥ 60% |
|---|---|---:|---:|
| Fiji / TrackMate | LoG detector + LAP linking (baseline) | 31 | 0 |
| V1 | single-frame rules + frame-to-frame linking | 52 | 0 |
| V2 | self-verifying two-frame motion "dipole" | 89 | 0 |
| V3 | track history decides where and how dimly to look | 339 | 27 |
| V4 | mutual matching, overlap splitting, ghost trimming, reverse tracking | 558 | 43 |
| V5 | modular rebuild with a regression harness; stitching fixes as switches | 549 | 43 |
| V5 + wall-dir | diagnostic: wall-direction check on stitch joins (best identity, shorter tracks; alias `v6`) | 476 | 31 |
| V6 | video-calibrated scales, patch appearance, HMM ghost model, layer-1 soft stitching | 606 | 52 |
| **V7** | V6 + layer-2 dim-cell bridging | **651** | **54** |
| V7\* | hardened V7: overlap fixes, conservative hold, multi-round elimination (30 tracks ≥ 90%) | 611 | 48 |

What each iteration changed, why, and what it cost: [docs/history.md](docs/history.md).

## Limitations

- **Identity at same-cell junctions.** V7 breaks more same-cell junctions than V5 and V5 + wall-dir (32/43 vs 41/43
  and 40/43 on common claims), and 20 of 72 gold claims cannot be scored for V7.
- **Hardened V7 code.** The V7\* results above come from the teammate's hardened release, which is not yet in this
  repository; `paramecium_tracker_v7/` holds V7 integrated.
- **The gold set is a check, not a ground truth.** Its claims were sampled at joins made by V4/V5-era trackers.
- **Runtime.** About 1.5 h per video on a laptop CPU, almost all in the online pass and reverse tracking.
- **Clutter.** On infrared data, false tracks on changing background clutter dominate the false alarms.

## Team

CIS 5810 (Computer Vision), University of Pennsylvania, Fall 2026 — Group 28.

| | Main contributions |
|---|---|
| **Arthur Lu** | V4 completion (dynamic-threshold continuation, ghost trimming, stitching fixes); V6–V7 architecture (HMM ghost model, overlap splitting and conservative hold, soft stitching and multi-round elimination, dim-cell bridging); robustness study, 2D limit test and audit videos |
| **Henry Huang** | V5 rebuild and regression harness, V5 + wall-dir, gold set and blind reviews, ML baselines, NUDT-MIRSDT benchmark, unified evaluation |

Problem framing, pipeline design, the presentation and the demo video were shared equally.

## Acknowledgements

Fiji / TrackMate (Baseline 1), Ultralytics YOLO26 and its ByteTrack implementation, and Trackastra (ML baselines);
the NUDT-MIRSDT dataset and evaluation code from the DTUM authors; published NUDT-MIRSDT results from DeepPro. Full
references in [docs/results.md](docs/results.md#references).

## Citation

```bibtex
@misc{huang2026paramecia,
  title  = {Tracking Dense, Dim Paramecia in a Microfluidic Channel},
  author = {Huang, Henry and Lu, Arthur},
  year   = {2026},
  note   = {CIS 5810 final project, University of Pennsylvania},
  url    = {https://github.com/Henry1145141919810/Improved-Single-Cell-Tracking}
}
```

GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff).

## License

Code: [MIT](LICENSE), except the scoring rule in `new_modality_benchmark/tools/nudt_score.py`, which follows DTUM's
`ShootingRules.py` (no upstream license) and is not covered by the MIT grant.

Data: the full 3.6 GB input video is not distributed. The 150-frame sample pack, the GIFs in `docs/media` and the demo
render are shared with the data owner's permission and are not covered by the MIT grant. The fine-tuned YOLO26s weights
in `run_records.zip` follow Ultralytics' AGPL-3.0 terms. NUDT-MIRSDT and the other third-party tools used for the
baselines keep their own terms.
