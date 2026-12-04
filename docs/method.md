# Method: how V7 tracks

V7 is the final tracker (`python win_entry.py v7` in [`paramecium_tracker_v7/`](../paramecium_tracker_v7/)). This page
walks through its pipeline, step by step, with the module that implements each step. Results are in
[results.md](results.md); how the method got here is in [history.md](history.md).

## Design principles

1. **Rather break a track than jump to another cell.** The online pass is cautious; breaks are repaired later, with
   the whole video in view.
2. **Scale everything by the video itself.** Body length *L*, typical area *A0*, brightness *B0* and speed *v0* are
   measured from confident detections of the video (`src/scene_scale.py`; for our video *L* ≈ 6.2 px,
   *v0* ≈ 6.6 px/frame). Search radii, gates and costs are expressed in these units, which is what let the same
   code run on infrared data after rescaling.
3. **Deliver real detections only.** Predictions and extrapolations steer the search, but every point in
   `all_track_points.csv` is a measured blob.
4. **Every change is a switch.** New behaviour is added off by default, so earlier variants keep producing the same
   output. V5's stitching fixes were each kept or dropped by a rule written in advance; V7's online changes were
   switched on together and have not yet been tested one at a time (see [history.md](history.md#next)).

## Input

| Item | Detail |
|---|---|
| Frames | 2,067 frames at 15 fps, 5845 × 647 px, background-subtracted (`data/frames/chunk_only/`) |
| Background subtraction | per 50-frame chunk, a per-pixel median of 10 sampled frames; output max(background − frame, 0) |
| Raw frames | the same frames before subtraction (`data/raw_frames/`), used for brightness checks and duplicate cleanup |
| Channel geometry | `data/frames/chunk_only/_roi_cropped/`: ROI mask, wall mask, crop bounds |
| Detector settings | `data/detection_ui_config.json` |

## Pass 1: online, frame by frame

```mermaid
flowchart LR
    F["frame t"] --> D["detect<br/>strict seeds"]
    T["tracks at t−1<br/>(predicted)"] --> L["local search<br/>lower threshold"]
    D --> M["mutual matching"]
    L --> M
    M --> S["split merged blobs<br/>count cells by brightness"]
    S --> W["wait in contact<br/>(damped velocity)"]
    W --> E{"unexpected<br/>break?"}
    E -- yes --> R["event replay<br/>from saved state"]
    E -- no --> N["tracks at t"]
    R --> N
```

### 1. Detect

- **Full-frame detection** (`src/detection_library.py`): threshold, median clean-up, size classes and shape filters.
  The full-frame gate keeps blobs with a median of at least 18 on the doubled grey scale and an area of at least
  15 px; a new track needs a blob of at least 20 px.
- **Local search around each track** (`src/tracker_core.py`): inside a window around the predicted position, a lower,
  track-specific threshold (between 6 and 18, 0.6 × the track's previous brightness) re-finds a fading cell.
  44% of V7's points come from this search, and 93% of those are below the full-frame brightness gate.

<img src="media/step_association.gif" width="560" alt="local search">

### 2. Mutual matching

The `mutual_shape` matcher in `src/tracker_core.py`. A track and a detection are paired only if each ranks the other
first. The cost combines
distance, area, brightness, aspect ratio and orientation (weights 0.45 / 0.20 / 0.15 / 0.10 / 0.10), with a ratio test
of 0.8 and a cost gate of 0.7. Appearance is compared on rotation-aligned patches with an orientation cost. When two
candidates are close, that pair is decided last, after the clear pairs in the same frame are fixed.

### 3. Split merged blobs and wait

- `src/overlap_split.py`: a blob shared by two or more tracks is split at their positions (Gaussian mixture plus a
  joint template fit). The number of cells in the blob is first estimated from its total brightness. 7.6% of V7's
  points come from such splits.
- A track whose cell disappears inside a merged blob waits nearby on a damped copy of its pre-contact velocity for up
  to 10 frames, then re-acquires it.

<img src="media/step_detect_split.gif" width="49%" alt="splitting"> <img src="media/step_contact.gif" width="49%" alt="waiting in contact">

### 4. Event replay

`src/event_recovery.py`. Only when a track breaks unexpectedly, a short window is replayed from a saved state as a
read-only trial; the trial is committed only if it is accepted, and the earlier owner of a contested blob is protected.

## Pass 2: offline, with the whole video in view

### 5. Ghost cleaning

`src/ghost_cluster.py` (mode `bg_visual_hmm`). A *ghost* is a track that keeps running on noise after its cell is lost.
Each track window gets three cues: how much its peak stands out from the surroundings, how similar its image patch is
from frame to frame, and how much it wanders. What *background* looks like on these cues is calibrated without labels,
by walks that chase noise peaks in empty parts of the channel; a mixture model of real cells (bright, dim, defocused,
stationary) is then fitted by EM, and a two-state HMM (Viterbi) decides where a track switches from cell to noise.
Ghost runs at track ends are cut; a mid-track ghost run splits the track when the evidence is strong or when the
pieces fail the cell's own-speed continuity check. Healthy track tails are protected, and contact evidence from the online pass
(`overlap_split_log.csv`) keeps real cells in contact from being cut.

<img src="media/step_ghost.gif" width="560" alt="ghost cleaning">

<sub>The clip shows the earlier rule-based trimming (V4–V6) on a human-labelled ghost; V7 does the same job with the HMM.</sub>

### 6. Reverse tracking

`src/reverse_copy.py`. From every track that does not start at frame 0, the same online tracker runs backward in time,
seeded at the track's first point. The forward tracks are read-only competitors for detections, so the reverse walk cannot take
another cell's points. Recovered starts are attached to their forward tracks (3,761 points in V7's run).

<img src="media/step_reverse.gif" width="560" alt="reverse tracking">

### 7. Layer 1: soft global stitching

`src/stitching.py`, `src/mainline_stitch.py`. One global assignment (Hungarian) pairs track ends with later track
starts. "Soft" means continuous costs instead of hard accept/reject gates:

- distance scaled by body length and by **each cell's own speed** (a fast cell may jump further);
- near walls, distance measured **along the wall perimeter**, with wall sliding modelled physically;
- a continuous **direction-reversal penalty** when the two ends move in opposite directions;
- reverse-tracking joins gated by the cell's own speed.

The strong variant used for V7 keeps the globally best pairing even in near-ties between two candidates (the strict
variant refuses those). 507 joins in all, median gap 13 frames.

<img src="media/step_stitch.gif" width="560" alt="soft stitching">

### 8. Layer 2: self-calibrated dim-cell bridging

`src/offline_dim_rescue.py`. Some gaps are cells that stay visible but too dim for any threshold. A dim-cell model is
fitted on faint frames of this video's own confirmed tracks (what a dim cell looks like here, against background
windows). For each remaining gap the model walks from both ends; a bridge is kept only when the two walks lock onto
the same cell over several frames, after excluding image components that belong to other confirmed tracks. V7: 21
bridges (20 with a two-way lock), 747 points, median gap 25 frames; bridge points have median grey 6, against 18 for
all tracked points.

Running layer 2 *after* layer 1 matters: when short dim fragments entered the global stitch first, they captured the
ends of long tracks (tracks covering 90% of the video fell from 22 to 14).

<img src="media/step_dim_bridge.gif" width="560" alt="dim-cell bridging">

The same module can also start new dim tracks in empty areas (`track_residual`); that stage is off in V7.

## Output

`runs/v7/all_track_points.csv`: one row per tracked point (`frame, track_id, x, y`, the blob's area and brightness,
the stage that produced it in `match_stage`, `point_type`, and the online and pre-stitch track ids). Per-track summary
in `track_statistics.csv`; every stitch join in `stitch_links.csv`; every bridge in `offline_dim_bridges.csv`; every
ghost cut in `ghost_segments.csv`. Full list: [paramecium_tracker_v7/README.md](../paramecium_tracker_v7/README.md#outputs).

## Where the points come from (V7, full video)

| Stage (`match_stage`) | Points | Share |
|---|---:|---:|
| Mutual match | 76,378 | 44.3% |
| Local search (dynamic continuation) | 75,631 | 43.8% |
| Split of a merged blob | 13,139 | 7.6% |
| Reverse tracking | 3,761 | 2.2% |
| Replay / re-acquisition / dipole / dim seeds | 2,434 | 1.4% |
| Dim-cell bridges | 747 | 0.4% |
| New tracks | 457 | 0.3% |
| **Total** | **172,547** | |
