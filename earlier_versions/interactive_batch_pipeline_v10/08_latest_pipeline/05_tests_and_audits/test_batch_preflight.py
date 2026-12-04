"""Batch preflight must reject the whole queue before creating full outputs."""

from pathlib import Path
import sys
import tempfile

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "08_latest_pipeline/00_interactive"))
import batch_runner as batch


with tempfile.TemporaryDirectory(prefix="paramecium_batch_preflight_") as temporary:
    root = Path(temporary)
    entries = []
    for index in range(2):
        raw = root / f"raw_{index}"
        run = root / f"run_{index}"
        raw.mkdir()
        entries.append(
            {
                "id": str(index), "name": f"dataset {index}", "raw_dir": str(raw),
                "run_dir": str(run), "prepare_status": "complete",
                "preview_approved": index == 0, "process_status": "not started",
            }
        )
    try:
        batch.validate_full_batch(entries)
    except RuntimeError as error:
        assert "dataset 1" in str(error) and "preview is not approved" in str(error)
    else:
        raise AssertionError("Incomplete batch was accepted")
    assert not any((root / f"run_{index}" / "full").exists() for index in range(2))
    print("PASS: incomplete queue rejected before any full output is created")
