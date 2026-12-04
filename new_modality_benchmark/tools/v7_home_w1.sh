#!/usr/bin/env bash
# V7 home regression on W1 (frames 0-499). $1 = code dir, $2 = run label, $3 = "port" (optional, then $4 = cfg dir)
NB="$(cd "$(dirname "$0")/.." && pwd)"
H="$NB/../ParameciumTracking_Handoff_20261127"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 FAST2=1 RECORD_SHAPE=1 PATCH_SCALE_FREE=1 N_FRAMES=500
export TRACK_FRAMES="$H/data/frames/chunk_only" TRACK_RAW_FRAMES="$H/data/raw_frames/160_degrees_WithSC"
export SCENE_SCALE_JSON="$NB/configs/nudt_v7/home/scene_scale_r5_v4.json" RUNS_DIR="$NB/runs/home_v7/$2"
mkdir -p "$RUNS_DIR"
cd "$1"
if [ "$3" = "port" ]; then
  export PORT_SPEC="$4/port_spec.json" DETECTOR_CONFIG="$4/detector.json"
  "$NB/.venv/Scripts/python.exe" -u win_entry.py port > "$RUNS_DIR/run.log" 2>&1
else
  "$NB/.venv/Scripts/python.exe" -u win_entry.py r5_final_strong > "$RUNS_DIR/run.log" 2>&1
fi
echo "exit $?"
