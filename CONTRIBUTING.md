# Working on this repository

## Branches and pull requests

- `main` always holds a version whose unit tests pass (the `tests` workflow runs on every push and pull request).
- Work on a branch (`git switch -c <topic>`), open a pull request into `main`, and let the other person review it.
- Keep commits small and messages specific: what changed and why, not how long it took.

## Adding a tracker change

1. Add it as a switch on the relevant config dataclass (`TrackerConfig`, `StitchConfig`, `ClusterGhostConfig`,
   `OfflineDimConfig`, ...), **off by default**, so every existing variant keeps producing the same output.
2. Define a new variant in `run_experiments.py` that turns the switch on, next to the variant it modifies.
3. Write down the rule for keeping it before running it (for example "keep if tracks covering 60% of the video do
   not drop and the gold set has no new wrong joins").
4. Run it, score it, and record the result in `results/` and `docs/history.md`.
5. If it becomes the new final version, give it the next version name (`v8`, ...) in `run_experiments.py` and update
   the README tables.

## Checks before a pull request

```bash
cd paramecium_tracker_v7 && python -m unittest discover -s . -p "test_*.py"
cd ../paramecium_tracker_v4_to_v6 && python -m unittest discover -s . -p "test_*.py"
```

For changes to the online tracker, also run the sample pack (`python win_entry.py v7`) and compare
`runs/comparison.csv` with the previous run. For changes to stitching only, `design/analysis/stitch_replay.py`
replays the final stitch of a saved run in seconds instead of rerunning the whole video.

## What does not go into git

Input frames, run outputs (`runs/`), virtual environments, videos and model weights. Large artefacts go into a
GitHub Release; the README links to them.
