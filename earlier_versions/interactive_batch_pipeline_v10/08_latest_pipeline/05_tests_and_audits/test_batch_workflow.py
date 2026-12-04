"""End-to-end batch test on generated images with the packaged tracker.

Covers: bulk add -> parallel 50-frame prescan -> ROI queue (a stand-in ROI tool
saves automatically; quitting stops the queue) -> ROI-only preview frames ->
shared-threshold approval -> parallel full processing + linking -> node states
and MFPT per dataset and for the whole batch.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import textwrap

import cv2
import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[2]
INTERACTIVE = PACKAGE / "08_latest_pipeline" / "00_interactive"
sys.path.insert(0, str(INTERACTIVE))
import pipeline_interface as ui

batch = ui.BATCH

FAKE_ROI_TOOL = textwrap.dedent(
    """
    import argparse, json, sys
    from pathlib import Path
    import cv2, numpy as np
    from roi_mask_library_v55 import wall_mask_from_roi
    parser = argparse.ArgumentParser()
    parser.add_argument("--image"); parser.add_argument("--output", type=Path)
    parser.add_argument("--title", default=""); parser.add_argument("--alt-image", action="append", default=[])
    parser.add_argument("--exit-on-save", action="store_true")
    for name in ("--wall-half-width", "--preview-max-width", "--node-radius"):
        parser.add_argument(name)
    args = parser.parse_args()
    with open(Path(__file__).parent / "roi_calls.txt", "a") as log:
        log.write(args.title + " alt=" + str(len(args.alt_image)) + "\\n")
    if "QUIT" in args.title:
        sys.exit(2)
    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    roi = np.zeros(image.shape, np.uint8)
    roi[10:62, 5:108] = 255
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output / "roi_mask.png"), roi)
    cv2.imwrite(str(args.output / "wall_mask.png"), wall_mask_from_roi(roi, 2))
    cv2.imwrite(str(args.output / "roi_wall_overlay.png"), roi)
    (args.output / "roi_regions.json").write_text("[]")
    nodes = [{"id": "N1", "x": 25, "y": 36, "radius": 6}, {"id": "N2", "x": 70, "y": 36, "radius": 6}]
    (args.output / "roi_nodes.json").write_text(json.dumps({"version": 1, "nodes": nodes}))
    sys.exit(0)
    """
)


def make_frames(folder: Path, count: int, speed: int) -> None:
    folder.mkdir(parents=True)
    for frame in range(count):
        image = np.full((72, 112), 80, np.uint8)
        x = 15 + (frame * speed) % 80
        cv2.ellipse(image, (x, 36), (5, 2), 0, 0, 360, 10, -1)
        assert cv2.imwrite(str(folder / f"sample_{frame:04d}.jpg"), image)


with tempfile.TemporaryDirectory(prefix="paramecium_batch_test_") as temporary:
    root = Path(temporary).resolve()
    make_frames(root / "raw" / "20_degrees_SC", 105, 4)
    make_frames(root / "raw" / "160_degrees_SC", 90, 6)
    (root / "raw" / "empty_folder").mkdir()

    app = ui.PipelineInterface()
    app.batch_workers.value = 2
    app.batch_paths.value = "\n".join(str(root / "raw" / name) for name in ("20_degrees_SC", "empty_folder"))
    assert not app._add_batch_folders(app._listed_batch_folders()), "a folder without images must be rejected"
    assert app.batch_root.value == "", "nothing is created for a rejected list"
    app.batch_paths.value = f'"{root / "raw" / "20_degrees_SC"}"\n\n{root / "raw" / "160_degrees_SC"}\n'
    assert app._add_batch_folders(app._listed_batch_folders())
    results = Path(app.batch_root.value)
    assert results.parent == root / "raw" and results.name.startswith("batch_results_"), results
    manifest = app._batch_manifest_path()
    assert manifest == results / "batch_manifest.json"
    entries = batch.load_manifest(manifest)["datasets"]
    assert [item["name"] for item in entries] == ["20_degrees_SC", "160_degrees_SC"]
    assert all(Path(item["run_dir"]) == results / item["name"] for item in entries)
    assert app._add_batch_folders([root / "raw" / "20_degrees_SC"])
    assert len(batch.load_manifest(manifest)["datasets"]) == 2, "duplicate folder must be skipped"

    fake_tool = root / "fake_roi_tool.py"
    fake_tool.write_text(FAKE_ROI_TOOL, encoding="utf-8")
    batch.ROI_TOOL_PATH = fake_tool

    # A quit in the first ROI window stops the queue before the second opens.
    original_name = entries[0]["name"]
    batch.update_manifest(manifest, lambda p: p["datasets"][0].update(name="QUIT"))
    batch.run_stage(manifest, "setup", None, workers=2)
    calls = (root / "roi_calls.txt").read_text().splitlines()
    assert len(calls) == 1 and "QUIT" in calls[0], calls
    payload = batch.load_manifest(manifest)
    assert all(item["prescan_status"] == "complete" for item in payload["datasets"])
    for item in payload["datasets"]:
        paths = batch.dataset_paths(item)
        assert len(ui.list_images(paths["prescan_chunk"])) == 50
        assert paths["prescan_motion"].is_file()
    assert "alt=1" in calls[0], "motion projection must be offered in the ROI tool"

    # Reopening continues: both windows open in order, each save queues its preview frames.
    batch.update_manifest(manifest, lambda p: p["datasets"][0].update(name=original_name))
    batch.run_stage(manifest, "roi", None, workers=2)
    calls = (root / "roi_calls.txt").read_text().splitlines()
    assert calls[1].startswith("[1/2]") and calls[2].startswith("[2/2]"), calls
    payload = batch.load_manifest(manifest)
    for item in payload["datasets"]:
        paths = batch.dataset_paths(item)
        assert item["prepare_status"] == "complete", item
        assert len(ui.list_images(paths["setup_chunk"])) == 50
        cropped = cv2.imread(str(ui.list_images(paths["setup_chunk"])[0]), cv2.IMREAD_GRAYSCALE)
        assert cropped.shape == (52, 103)

    # Redrawing one dataset's ROI opens the tool for that dataset only.
    batch.run_stage(manifest, "roi", payload["datasets"][1]["id"], workers=2, force=True)
    calls = (root / "roi_calls.txt").read_text().splitlines()
    assert len(calls) == 4 and calls[3].startswith("[1/1]"), calls
    payload = batch.load_manifest(manifest)
    assert all(item["prepare_status"] == "complete" for item in payload["datasets"])

    try:
        batch.validate_full_batch(payload["datasets"])
    except RuntimeError as error:
        assert "not approved" in str(error)
    else:
        raise AssertionError("Unapproved batch was accepted")

    # Preview page: pick a dataset, then apply its thresholds to every dataset.
    app._refresh_batch_list()
    app.preview_dataset.value = payload["datasets"][0]["id"]
    assert app.loaded_batch_id == payload["datasets"][0]["id"] and app.frames
    app._apply_settings_to_all()
    payload = batch.load_manifest(manifest)
    assert all(item["preview_approved"] for item in payload["datasets"])
    for item in payload["datasets"]:
        config = ui.json.loads(batch.dataset_paths(item)["config"].read_text(encoding="utf-8"))
        assert config["preview"]["workers"] == 2

    batch.run_stage(manifest, "process", None, workers=2)
    payload = batch.load_manifest(manifest)
    for item in payload["datasets"]:
        paths = batch.dataset_paths(item)
        assert item["process_status"] == "complete", item
        assert item["analysis_status"] == "complete", item
        assert (paths["tracking"] / "all_track_points.csv").is_file()
        assert "Tracking completed successfully." in paths["log"].read_text(encoding="utf-8")
        summary = pd.read_csv(paths["analysis"] / "mfpt_summary.csv")
        forward = summary[summary.route == "N1>N2"].iloc[0]
        assert forward["n_passages"] >= 1, summary
        speed = 4 if item["name"] == "20_degrees_SC" else 6
        # N1 radius 6 at x=25, N2 at x=70: leave N1 at x>31, enter N2 at x>=64.
        assert abs(forward["mfpt_frames"] - (64 - 31) / speed) <= 2, (item["name"], forward.to_dict())
    combined = pd.read_csv(results / "batch_mfpt_summary.csv")
    assert set(combined["dataset"]) == {"20_degrees_SC", "160_degrees_SC"}
    assert (results / "batch_mfpt_seconds_by_dataset.csv").is_file()

    # Recompute with a multi-node route; a route with a node this ROI lacks is skipped, not fatal.
    app.batch_routes.value = "N1>N2>N1\nN1>N9"
    batch.update_manifest(manifest, lambda p: [d.setdefault("analysis", {}).update(routes=app._batch_routes()) for d in p["datasets"]])
    batch.run_stage(manifest, "analyze", None, workers=2)
    settings = ui.json.loads((batch.dataset_paths(payload["datasets"][0])["analysis"] / "analysis_settings.json").read_text())
    assert "N1>N2>N1" in settings["routes"] and "N1>N9" not in settings["routes"]
    wide = pd.read_csv(results / "batch_mfpt_seconds_by_dataset.csv")
    assert "N1>N2>N1" in set(wide["route"])
    print(pd.read_csv(results / "batch_mfpt_summary.csv").to_string())

print("PASS: raw folders -> new results folder, prescan, chained ROI queue, redraw, preview approval, "
      "parallel processing, states + route MFPT")
