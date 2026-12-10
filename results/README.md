# Results

Small result tables and write-ups behind the final report and the demo. Large records (point tables of the runs,
ML-baseline records, NUDT runs) are GitHub Release assets; see [Run records](#run-records-release-asset) below.

## Version names in these files

The files use run names next to the version numbers:

| Version | Run name in the files | What it is |
|---|---|---|
| V1 | (midterm) | Single-frame detection and frame-to-frame linking, the midterm baseline; also called "simple baseline" |
| V2 | (midterm) | Two-frame motion dipole |
| V3 | build V70 (midterm) | History-guided local search |
| V4 | `rs69`, `rs69_fix_stitch` | V4 variant |
| V5 | `t2_final` | Modular rebuild with a regression harness; stitching fixes as switches |
| V5 + wall-dir (V6 in these files and the slides; alias `v6`) | `t4_reversal` | V5 plus a wall-direction check on stitch joins |
| V7 | `r5_final_strong`, "V7 strong" | The final tracker; `strong_25ge90_final.csv.gz` is its reported point table |
| V7 strict | `r5_final` | The strict branch of the same V7 run, shown for comparison |

Fiji / TrackMate is the lab's standard tool, used as an external baseline. V1 to V3 and Fiji values come from the
midterm report. V4 to V7 were rescored on the full 2,067-frame video.

## Folder map

| Path | Content | Backs, in the final report |
|---|---|---|
| [`version_metrics/metrics_versions.md`](version_metrics/metrics_versions.md), `.json` | Fiji / TrackMate and V1 to V6: track structure (tracks, spans, coverage, jumps), identity on the gold set for V4 to V6, V6 points by tracker stage, the ML trackers, NUDT with V5, cross-checks between sources | All-versions table |
| [`version_metrics/metrics_v7.md`](version_metrics/metrics_v7.md), `.json` | The same table with V7 strong and V7 strict added, paired tests on the gold set, V7 stage statistics, V7 next to YOLO26s + ByteTrack | All-versions table and figure (the figure takes section 1) |
| [`ml_baseline/07_ML_baseline_results.md`](ml_baseline/07_ML_baseline_results.md) | The ML-baseline write-up: results, main table, control table, terms, how it was run, full table | Table 1 (baselines) |
| [`ml_baseline/full_table.csv`](ml_baseline/full_table.csv), [`full_table.md`](ml_baseline/full_table.md) | Every column (12) and every metric of the ML comparison | Table 1 (baselines) |
| [`ml_baseline/results_tables.md`](ml_baseline/results_tables.md) | Table A (external baselines vs ours), Table B (controls), gold-set strata by gap length | Table 1 (baselines) |
| [`ml_baseline/results.json`](ml_baseline/results.json) | Every number behind those tables (`gap_rules`, `arms`, `detector`) | Table 1 (baselines) |
| [`nudt_mirsdt/`](nudt_mirsdt/) | NUDT-MIRSDT infrared small-target benchmark with V5: [`README.md`](nudt_mirsdt/README.md) (protocol and result), the published table plus ours, per-sequence results, tuning grid, runtime, `figures/` | NUDT table and figure |
| [`nudt_mirsdt/V7/`](nudt_mirsdt/V7/) | The same benchmark with V7: [`README.md`](nudt_mirsdt/V7/README.md), tables with V5 and V7, `figures/nudt_pd_vs_fa_v5_v7.png` | NUDT table and figure |
| [`gold_set/gold_links.csv`](gold_set/gold_links.csv), [`gold_ghosts.csv`](gold_set/gold_ghosts.csv) | The human-labelled gold set used for every identity and ghost score | Identity rows of the tables above |
| [`v7_provenance/`](v7_provenance/) | Resolved configuration and scene scale of the archived V7 online run, and stage tables from the online run to layer 1 to the final output | Stage table |
| [`robustness_99run/`](robustness_99run/) | The 99-run robustness study, before (V5) and after (V7) the dimensionless formulation: per-run CSV, figure, script, notes | Robustness table and figure |

The all-versions figure is drawn by
[`../presentation/report_figures/make_version_chart.py`](../presentation/report_figures/make_version_chart.py). The
two `version_metrics/` files are outputs of `make_metrics_versions.py` and `make_metrics_v7.py` in
[`../presentation/demo_clips_scripts/`](../presentation/demo_clips_scripts/).

## How the metrics are defined

Short version; the full definitions are in section 5 of `ml_baseline/07_ML_baseline_results.md` and at the top of
each `version_metrics/` file.

- **Span**: last frame minus first frame of a track, plus 1. Structure rows use tracks with at least 6 real points,
  unless a column says otherwise.
- **Coverage** (tracks covering at least 60 / 80 / 90% of the video): by span unless stated "by real points".
- **Jumps**: consecutive points of a track more than 25 px per frame apart.
- **Gold set, identity**: 72 claims that the track pieces on the two sides of a junction are the same cell (55) or
  different cells (17). "Same cell kept together" and "different cells kept apart" are right / scored. A claim with no
  output point within the tolerance (1.5 px for runs on our detections) is not scored.
- **Gold set, ghosts**: 33 labelled stretches, 18 noise and 15 real cells; "noise removed" and "real kept".

## gold_set

The two files are identical to [`../paramecium_tracker_v4_to_v6/design/gold/`](../paramecium_tracker_v4_to_v6/design/gold/).
They were collected by `design/analysis/build_gold.py` and are scored by `design/analysis/score_arms.py`, both in
[`../paramecium_tracker_v4_to_v6/design/analysis/`](../paramecium_tracker_v4_to_v6/design/analysis/). Points are stored
as positions, not track IDs, so any run can be scored against them.

`gold_links.csv` (73 rows, one identity claim each):

| Column | Meaning |
|---|---|
| `gold_id` | Claim ID; the prefix is the labelling round (`T1`, `R3A`, `R3B`) |
| `source` | Labelling round |
| `kind` | `stitch_link` (a join made by stitching) or `track_claim` |
| `label` | `same` or `diff` |
| `category` | Short category code from the labelling round (may be empty) |
| `a_points`, `b_points` | Up to 3 points on each side of the junction, as `frame:x:y;frame:x:y;...` |
| `a_frame`, `b_frame` | The last frame of side A and the first frame of side B |
| `note` | Free-text note from labelling, partly in Chinese |

The scorer drops claim `R3B_B10` (its points come from an older run), which leaves 72 claims: 55 `same`, 17 `diff`.

`gold_ghosts.csv` (33 rows, one labelled stretch of an online track each): `gold_id`, `source`, `label` (`noise` or
`real`), `detail` (a short label in Chinese: "not moving", "jumping around" or "real cell"), `category`,
`online_track_id`, `f0` and `f1` (first and last frame), and `points` in the same `frame:x:y;...` format.

## v7_provenance

The reported V7 output was made by an archived three-step run; the scripts for steps 2 and 3 are in
[`../paramecium_tracker_v7/archived_v7_run_scripts/`](../paramecium_tracker_v7/archived_v7_run_scripts/):

1. the online pass plus reverse tracking, run `r5_v4`;
2. layer 1 (`run_v6d_and_dim_v4.py`): ghost track ends re-cleaned with the HMM ghost model, soft global stitching in
   a strict branch (`F1_v6d_strict`) and a strong branch (`F2_v6d_strong`), and a first dim-gap rescue (`dim_v4`);
3. layer 2 (`run_tier2_selfcalib_bridge.py`): self-calibrated dim-cell bridging on the layer-1 tracks.

| File | Content |
|---|---|
| `online_run_config_resolved.json` | The `config_resolved.json` that `run_experiments.py` wrote for run `r5_v4`: variant, digest of the source code (`src_sha256`), the full tracker and detector settings, frames 0 to 2066, and the resolved variant spec |
| `scene_scale_r5_v4.json` | The scene scales measured in that run: cell area `A0` (39 px²), body length scale `L` (the square root of `A0`), brightness `B0` (26), speed `v0` (6.57 px per frame) and its 95th percentile. Identical to [`../paramecium_tracker_v7/data/scene_scale.json`](../paramecium_tracker_v7/data/scene_scale.json), which `win_entry.py v7` uses |
| `stage_comparison_online_run.csv` | One row, run `r5_v4`: track counts, coverage, spans, point counts by type, and counters of every online and reverse stage (380 tracks, 14 of them covering at least 90% of the video) |
| `stage_comparison_layer1.csv` | After layer 1: the strict and strong branches, each without and with the first dim-gap rescue (`+dim_v4`); written by step 2 as `comparison_v4.csv` |
| `stage_comparison_final.csv` | The layer-1 rows and the final rows after layer 2 (`+selfcalib_bridge`); written by step 3 as `comparison_tier2a.csv`. `F2_v6d_strong+selfcalib_bridge` is the reported V7 (299 tracks, 21 bridges, 747 bridge points); `F1_v6d_strict+selfcalib_bridge` is V7 strict |

The stage tables count all tracks, with no short-track filter, and measure coverage by real points
(`ge_90pct_real` = tracks whose real points cover at least 90% of the 2,067 frames). The `version_metrics/` files use
tracks with at least 6 points and coverage by span. That is why V7 has 299 tracks here and 290 there; section 6 of
`version_metrics/metrics_v7.md` lists both definitions.

## Run records (release asset)

The run records are a GitHub Release asset of this repository, not part of git. They contain:

| Record | Content |
|---|---|
| `v5_t2_final` | V5 point tables |
| `v6_t4_reversal` | V6 point tables |
| `v7_r5_final_strong` | V7 point tables, including `strong_25ge90_final.csv.gz`, the reported V7 point table |
| `ml_baseline` | ML-baseline run records, including the trained YOLO26s weights |
| `nudt_v5_test`, `nudt_v7_test`, `nudt_v7_tuning` | NUDT-MIRSDT runs: V5 test run, V7 test run, V7 tuning runs |

A point table has one row per tracked point, with at least `frame`, `track_id`, `x` and `y`, and usually per-point
fields such as `match_stage`, `point_type` and `original_track_id`. To draw a point table over the frames, use
[`../tools/render_tracks.py`](../tools/render_tracks.py).

## Paths inside these files

Several files here were written as working notes in the project's original folders and refer to paths there. In this
repository:

| Path in the files | Here |
|---|---|
| `design/07_ML_baseline_results.md` | `ml_baseline/` in this folder |
| `design/ml_baseline/` (code, `config_frozen.json`) | [`../paramecium_tracker_v4_to_v6/design/ml_baseline/`](../paramecium_tracker_v4_to_v6/design/ml_baseline/) |
| `design/analysis/` (scorer and analysis scripts) | [`../paramecium_tracker_v4_to_v6/design/analysis/`](../paramecium_tracker_v4_to_v6/design/analysis/) |
| `design/gold/` | `gold_set/` in this folder |
| `design/local_runs/...`, `baseline/...` (run records) | the run-records release asset |
| `ParameciumTracking_Handoff_20261127/...` | the working folder of the V4 to V6 tracker; its code is [`../paramecium_tracker_v4_to_v6/`](../paramecium_tracker_v4_to_v6/) |
| `03_.../strong_25ge90_final.csv.gz` and other Chinese-named V7 package folders | the V7 delivery; its code is [`../paramecium_tracker_v7/`](../paramecium_tracker_v7/), its point table is in the release asset |
| NUDT `STATUS.md`, `code/`, `code_v7/`, `configs/`, `tools/` ("parent folder", `../../`) | [`../new_modality_benchmark/`](../new_modality_benchmark/) |
| NUDT `runs/nudt/...`, `runs/nudt_v7/...` | the run-records release asset |

Other terms: "the delivered table" is the results table shipped with the V7
delivery (`stage_comparison_final.csv` here). In the ML-baseline files, "Arm D" is YOLO26s + ByteTrack, "Arm L" is
Trackastra, T1 / T2 and C1 / C2 are their settings, and the Fiji / TrackMate and simple-baseline columns are "TBD"
there; the report takes those structure rows from the midterm report.

## Related folders

- [`../presentation/`](../presentation/): scripts that produced `version_metrics/` and the report figure.
- [`../new_modality_benchmark/`](../new_modality_benchmark/): code and settings of the NUDT-MIRSDT runs.
- [`../paramecium_tracker_v4_to_v6/design/`](../paramecium_tracker_v4_to_v6/design/): scorer, gold-set builder and ML-baseline code.
