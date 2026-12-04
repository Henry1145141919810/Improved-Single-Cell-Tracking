# Demo video

`CIS5810_Group28_Demo_Video.mp4`: standalone, silent demo video for the CIS 5810 final project submission
(Group 28). On-screen captions explain every part, so it plays without narration.

- 3:26.5 (206.53 s, 6,196 frames), 1920×1080, 30 fps, H.264 High (`libx264`, CRF 18), `yuv420p`, `+faststart`,
  no audio, about 58 MB.
- A "DEMO VIDEO" badge and the current section name stay in the top-left corner throughout. Hand-picked clips carry
  an "Example window" tag at top right; the full-result section is tagged "Whole video · all 2,067 frames".
- Captions are 36–46 px on a dark band at the bottom, 1–2 lines, shown for 3.5–6 s each.

## Re-render

From the repository root (see [`../README.md`](../README.md) for the inputs and the clips to render first):

```bash
cd presentation
python demo_video/make_final_demo_video.py
```

Takes about a minute. It reads `numbers.json` and `captions.json`, writes the MP4 (to a `.partial.mp4` first, then
renames it), `timeline.json`, and one frame per segment in `preview/` taken from the encoded file, then prints
duration, resolution and codec. `--stills` renders the preview frames only (no video), for checking layout.

- `numbers.json`: every number on the result cards and in the captions (track length, identity gold set, NUDT).
  Captions refer to them as `{v7_mean_span}`, `{id_v6_diff_apart}`, `{nudt_rank}` and so on; seconds such as
  `{fiji_secs}` are derived from the frame counts at 15 fps.
- NUDT: both the `v5` and the `v7` blocks are filled in. Because all four `v7` Pd/Fa values are present, the card, its
  chip and takeaway 3 show the V7 values, labelled "Run with the V7 code". If any `v7` value is empty (`null`), they fall
  back to the `v5` block, labelled "Run with the V5 code".
- `captions.json`: segment order, durations, clip sources and playback speed, and all on-screen text. A segment with
  `"enabled": false` is skipped (for example Arthur's R03 clip, if time is short).

## Sections

| Start | Segment | What it shows |
|---|---|---|
| 0:00.0 | Title card | "Demo video", project title, course, group, names. Background: V7 tracks on part of the channel. |
| 0:04.5 | 1 · The problem (card) | 2,067 frames at 15 fps of a narrow microfluidic channel. |
| 0:06.5 | `problem_reveal.mp4` | Example window. The stored frame looks black (a cell is ~9 gray levels of 255); contrast-enhanced, the cells appear. |
| 0:16.9 | Channel overview | Example window rendered from the stored frames at real speed, contrast-enhanced: the whole 5,845 × 647 px strip in two halves, about 80 cells. States the goal. |
| 0:25.2 | 2 · Why simple trackers fail (card) | |
| 0:27.2 | `baseline_vs_ours_v7.mp4` | Example window: frame-to-frame linking (57 IDs) vs V7 (16 IDs); then the whole-video mean track of Fiji/TrackMate (31.1 frames) and V1 (52.1). |
| 0:40.4 | 3 · How V7 works (card) | |
| 0:42.4 | Pipeline card | Online pass (detect, split touching cells, mutual matching + local search, crossing handling) and offline pass (HMM ghost cleaning, reverse tracking, layer-1 soft stitching, layer-2 dim-cell bridging). Numbered boxes have a clip next. |
| 0:49.9 | `detect_split_v7.mp4` (played twice) | 1 · Detect + split: a merged blob is split so each cell keeps its ID. |
| 0:57.3 | `association_v7.mp4` (played twice) | 2 · Mutual matching and local search with a lower threshold keep a fading cell. |
| 1:05.9 | `reverse_track_v7.mp4` | 3 · Reverse tracking recovers a late track's missed start. |
| 1:13.7 | `stitch_v7.mp4` | 4 · Layer-1 soft stitching joins fragments A and B across a 10-frame gap. |
| 1:21.1 | `dim_bridge_v7.mp4` | 5 · Layer-2 dim-cell bridging across 22 faint frames, agreed from both ends. |
| 1:29.1 | `lead_R03_dimbridge.mp4` | Arthur's verification video R03 (raw and difference image, brightened): dim bridge from track 53 to 981 across 16 frames. |
| 1:35.0 | 4 · The full result (card) | |
| 1:37.0 | `demo_full_v7.mp4` | All 2,067 frames with V7 tracks at 2× speed (69 s), not cut. Captions explain the rings, IDs, tails, dashed rings (dim-cell bridges) and counters, what to watch for, and the whole-video span numbers. |
| 2:46.0 | 5 · Results (card) | |
| 2:48.0 | Track-length card | Mean span and tracks covering ≥ 60% / ≥ 90% of the video for Fiji/TrackMate, V1, YOLO26s + ByteTrack, V5, V6, V7. |
| 2:57.0 | Identity card | 72-junction gold set: same cell kept together, different cells kept apart, not scorable, for V5, V6, V7. V6 is best at keeping different cells apart; no version is free of wrong joins. The footnote says V6's score is in-sample. |
| 3:07.0 | NUDT-MIRSDT card | Infrared small-target benchmark, V7 code: SNR ≤ 3 Pd 47.45 / Fa 128.72 (8th of 25 by Pd); all 20 sequences Pd 60.73 / Fa 53.20. |
| 3:16.5 | 6 · Takeaways | Three takeaways and the group credit. This card is also section 6's title card. |
| 3:26.5 | End | |

## Sources

- Clips: `../assets/video/*_v7.mp4`, `problem_reveal.mp4`, `demo_full_v7.mp4`, and `lead_R03_dimbridge.mp4` (a trimmed
  copy of Arthur's verification video `R03_*.mp4`). Clip-specific facts in the captions (57 vs 16 IDs, #40/#312, 10-frame
  gap, 22 dim frames, 53 → 981 over 16 frames) are the ones shown in the clips themselves and in `../data/*_facts.json`.
- Channel overview: stored frames 1600–1723 from `ParameciumTracking_Handoff_20261127/data/frames/chunk_only`, using
  the same contrast stretch as the demo video.
- Title and closing backgrounds: `../assets/video/hero_bleed_v7.mp4`, `../assets/stills/hero_bleed_v7.png`.
- The script reuses `../demo_clips_scripts/render_lib.py` read-only (frame loading and contrast stretch) and writes
  only inside `demo_video/`.
