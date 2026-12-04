# Batch package validation — 2026-09-19

## Base version

This package was copied from `Paramecium_Interactive_ChunkOnly_Code_20260910_v9_rotate_crop_seed_ui` and extended only in the interactive/batch layer.

- Packaged tracker SHA-256: `5B3D6BB6EE853789DC06D4CA5A33EBAC7B0992EF592E324258ED0334B51650E7`
- This is byte-identical to the tracker inside the earlier `Paramecium_Interactive_ChunkOnly_Code_20260824_v8_portable (1).zip`.
- Detection library SHA-256: `60791949A817E47BCDADDAEB9A86CA1A940077D9677FE8315EB9B81E8CD63A0F (v13 simplified golden main line; audit_detector_vs_golden.py PASS)`
- Detector default configuration SHA-256: `0BB5BF6A556FFDBE867C7766F295F63403C815765BF6A8811D9C12296472288D (golden parameters)`

The later experimental complex-cost, overlap, and search changes are not included.

## Implemented behavior

- Any number of datasets can be stored in one JSON manifest.
- Each dataset stores independent raw/run paths, rotation/crop, background-subtraction parameters, complete detector settings, seed minimum area, contrast, ROI, and preview frame.
- `Prepare all 100` runs the first 100 frames of every dataset sequentially in a background process.
- A saved dataset can be loaded back into the existing ROI and detection tabs.
- Approval requires a complete ROI and a preview made with the current paths and parameters.
- ROI and detector-config hashes are frozen at approval. Later edits invalidate full-batch preflight.
- `PROCESS ALL APPROVED` validates the entire queue before any full output starts, then performs full preprocessing and tracking sequentially.
- Completed datasets are skipped when resuming a batch. Existing partial full-output folders are never overwritten.
- Per-dataset logs and batch-level logs remain available after the notebook is closed.

## Validation performed

- Python compilation passed for `pipeline_interface.py` and `batch_runner.py`.
- Notebook JSON parsed successfully.
- The widget interface instantiated with five tabs, including `5 · Batch queue`.
- Widget smoke test passed: queue save, new-dataset reset, saved-dataset load, and derived per-dataset paths.
- Whole-queue preflight test passed: an incomplete dataset rejects the batch before any full output is created.
- Generated-image end-to-end test passed with 105 frames: first-100 setup, background subtraction, independent ROI/config, approval hash protection, full preprocessing, original tracking launcher, and output CSV creation.

Tests:

- `08_latest_pipeline/05_tests_and_audits/test_batch_interface.py`
- `08_latest_pipeline/05_tests_and_audits/test_batch_preflight.py`
- `08_latest_pipeline/05_tests_and_audits/test_batch_workflow.py`

The generated-image test verifies orchestration and file isolation. It does not evaluate biological tracking accuracy on a new experimental dataset; each dataset still requires visual ROI and detection-preview approval before the unattended full run.
