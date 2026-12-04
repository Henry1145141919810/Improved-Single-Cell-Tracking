"""Widget-level tests: preview contrast / intensity controls, raw-folder batch setup, remove, load."""

from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "08_latest_pipeline/00_interactive"))
import pipeline_interface as ui


def preview_mean(app: ui.PipelineInterface) -> float:
    image = cv2.imdecode(np.frombuffer(app.preview_image.value, np.uint8), cv2.IMREAD_GRAYSCALE)
    return float(image.mean())


with tempfile.TemporaryDirectory(prefix="paramecium_batch_ui_") as temporary:
    root = Path(temporary).resolve()
    processed = root / "processed"
    processed.mkdir()
    frame = np.full((80, 120), 4, np.uint8)
    cv2.ellipse(frame, (30, 40), (7, 3), 0, 0, 360, 25, -1)  # dim blob
    cv2.ellipse(frame, (85, 40), (7, 3), 0, 0, 360, 60, -1)  # bright blob
    assert cv2.imwrite(str(processed / "frame0000.png"), frame)

    app = ui.PipelineInterface()
    for name in ui.MAIN_INTENSITY_FIELDS:
        assert app.detector_widgets[name].description == ui.MAIN_INTENSITY_FIELDS[name]
    app.processed_dir.value = str(processed)
    app.roi_dir.value = str(root / "no_roi")
    app._refresh_frames()
    app.contrast_factor.value = 1.0
    signature_before = app.last_preview_signature
    assert signature_before == app._preview_signature(), "changing a value must auto-refresh the preview"
    dim_mean = preview_mean(app)
    app.contrast_factor.value = 3.0
    assert app.last_preview_signature == app._preview_signature() != signature_before
    bright_mean = preview_mean(app)
    assert bright_mean > 2.5 * dim_mean, (dim_mean, bright_mean)

    app.seed_min_area.value = 1.0
    app.detector_widgets["post_median_min_median_intensity"].value = 0
    app.detector_widgets["tiny_min_median_intensity"].value = 0
    app.detector_widgets["large_min_median_intensity"].value = 0
    counts = {}
    for threshold in (20, 120):
        app.detector_widgets["candidate_intensity"].value = threshold
        assert app.last_preview_signature == app._preview_signature()
        _, table, counts[threshold] = ui.render_seed_preview(
            app.frames[0], app._detector_values(), seed_min_area=1.0,
            contrast_factor=app.contrast_factor.value, roi_dir=None,
        )
    assert counts[20]["accepted_in_roi"] > counts[120]["accepted_in_roi"], counts

    app.auto_preview.value = False
    app.contrast_factor.value = 2.0
    assert app.last_preview_signature != app._preview_signature(), "auto refresh can be switched off"

    raw = root / "data"
    for name in ("20_degrees_SC", "20_degrees_NoSC"):
        (raw / name).mkdir(parents=True)
        assert cv2.imwrite(str(raw / name / "frame0000.jpg"), np.zeros((32, 48), np.uint8))
    app._refresh_batch_list()
    assert "No batch yet" in app.batch_table.value
    app.batch_paths.value = f"{raw / '20_degrees_SC'}\n{raw / '20_degrees_NoSC'}"
    assert app._add_batch_folders(app._listed_batch_folders())
    results = Path(app.batch_root.value)
    assert results.parent == raw and results.is_dir()
    payload = app._load_batch_manifest()
    assert [item["name"] for item in payload["datasets"]] == ["20_degrees_SC", "20_degrees_NoSC"]
    assert payload["datasets"][0]["analysis"] == {"routes": [], "real_detections_only": True}

    app.batch_selector.value = payload["datasets"][1]["id"]
    app._remove_batch_dataset()
    payload = app._load_batch_manifest()
    assert [item["name"] for item in payload["datasets"]] == ["20_degrees_SC"]

    entry = app._load_batch_entry(payload["datasets"][0]["id"])
    run = results / "20_degrees_SC"
    assert Path(entry["run_dir"]) == run and app.loaded_batch_id == entry["id"]
    assert Path(app.processed_dir.value) == run / "setup_100/chunk_only"
    assert Path(app.roi_dir.value) == run / "roi"
    assert not app._save_batch_dataset(approve=True), "approval needs ROI preview frames first"
    print("PASS: contrast brightens the preview, intensity thresholds change detections, auto refresh, "
          "raw folders -> new results folder, remove, load")
