# Perception changelog

Selected changes, newest first. See [Design](DESIGN.md) for rationale and [Learning](LEARNING.md) for a walkthrough.

## 2027-01-01

- Separated YOLO inference and drawing from capture. Added clipped detections, optional axial depth, regression tests and a [100-box depth benchmark](benchmarks/depth_estimation.md). Foreground masks are supplied by the caller.

## 2026-12-31

- Moved keyboard detection and reusable ArUco inference into `perception/`. Added per-frame calibration, explicit joint pose refinement and a calibration regression test. Documented [placeholder K552 geometry](docs/KEYBOARD_DETECTOR.md).

- Archived the original detector checkpoints as v1. Trained corrected YOLO11n A and B models for 50 epochs each. Added [matched validation results, CPU/MPS timing and failure galleries](benchmarks/detection_baseline.md) with per-recording metrics at confidence 0.5.

- Applied the 13 remaining hammer box selections. Kept the smaller box in s00 frame 29 and the largest in each other flagged frame. All 869 images now have zero or one box.

- Corrected hammer s01 frame 360 to background and removed the duplicate head box in s00 frame 101. The completed runs used the earlier labels.

- Completed both 50-epoch [hammer holdouts](docs/reports/HAMMER_EXPERIMENTS.md). Added a fixed-confidence frame evaluation and identified 15 multi-box frames for review.
- Generated the [controller inventory](docs/reports/CONTROLLER_DATASET.md), recorded conditions and model identity, and inspected all 26 flagged annotations. The owner confirmed the four uncertain boxes.
- Extended dataset generation to explicit multi-session plans, per-session counts, optional test partitions and saved review consistency checks. Documented two proposed captures in the controller report.

## 2026-12-30

- Added reciprocal hammer manifests and trainer support for `--manifest`. Two independent builds matched all 869 exports (668 positive, 201 background) with no invalid annotations, shared sessions or shared image digests across partitions. Both builds produced identical CSV bytes and prepared file membership.

- Added optional MobileSAM box prompts, binary color-grid masks, preview overlays and guarded rectangle export. Processed 746 controller prompts across 567 frames. 739 passed both gates. The remaining seven retained their original boxes. Validation recall stayed at 1/43 because OWLv2 supplied no prompts for 42 positives.

- Added optional single-instance YOLO prelabels and OWLv2 disagreement flags. On controller validation recordings p04 and n03, the existing best checkpoint matched 43 of 43 reviewed positives at IoU ≥ 0.5 with zero false positives. Saved OWLv2 proposals matched one. These recordings were used for checkpoint selection.

- Added indexed replay, synthetic registration tests and [ten RGB-D boundary comparisons](docs/reports/CALIBRATION_REPORT.md). Raw depth remains excluded from box localization.

## 2026-12-27

- Added offline RGB-D replay with original timing, fast and manual modes, a side-by-side preview and tests for raw depth, scale conversion, pacing and unreadable images.

## 2026-12-26

- Split core, RealSense, YOLO and OWLv2 dependencies. Recorded the macOS arm64 Python package snapshot and documented installation and calibration in the README.

- OpenCV and RealSense capture now produce shared `Frame` inputs. Both detectors consume frames, ArUco returns named marker observations, and box depth estimation requires color-aligned depth. Updated the headless example and added acquisition and inference tests.

- Replaced hammer `notes.json` with a Label Studio review export reconstructed from 684 YOLO boxes across 869 frames. Recorded the existing split explicitly.
- Standardized proposal summaries and review previews for both objects. Verified that the combined hammer prelabels preserve predictions and source metadata for all 869 frames.

- Completed 50 epochs each for the [hammer](runs/detect/orange_hammer/args.yaml) and [controller](runs/detect/white_controller/args.yaml) models with whole recordings held out. Generated `yolo_by_recording/` directories are now ignored by Git.
- Fixed duplicated `runs/detect` paths in training, moved the completed controller run to `runs/detect/white_controller`, and added opt-in `--exist-ok` for reusing run directories.
- Reviewed 567 white controller frames and exported 377 single-box labels and 190 background labels. Preserved the original OWLv2 proposals and flagged 26 uncertain views for a second look.
- Consolidated hammer frames and prelabels under `orange_hammer`. The recording plan now accepts an optional `recording_id` so derived data can retain stable IDs independently of raw filenames.
- Added white controller and orange hammer recording plans. Batch extraction accepts paths under recording subfolders and rejects duplicate output names.
- Extracted batch preparation and reviewed Label Studio import from the training guide into `scripts/`. Added a recording plan example and regression tests.
- Added explicit train/val assignments and `--device` to the trainer. Legacy manifests retain automatic recording-level holdout.
- Added platform-specific RealSense bindings to `requirements.txt`. macOS uses the community `pyrealsense2-macosx` build. Both packages expose `pyrealsense2`.

## 2026-12-25 · `bb3099c`

- Added recording provenance for 869 images. Training now holds out entire recordings, defaults to `yolo_by_recording/`, and rejects incompatible cached image splits.
- Added `--align-depth` to DB3 extraction. Registered PNGs go to `aligned_depth/` alongside raw depth.
- Vectorized median depth estimation and added an optional foreground mask and an orange hammer mask helper.
- Added reusable `ObjectDetector.detect()` and `MarkerDetector.detect()` interfaces and a YOLO callback.
- Added ArUco size profiles, resolved calibration paths relative to the repository, and added resolution metadata to new calibrations. Loading checks the configured size and warns when metadata is absent.

The original hammer weights used a mixed-recording split. The December 26 run replaced them.

## 2026-12-03 · `6196eb5`

- Separated ArUco preview and console output from capture. Added an optional detection callback.

## 2026-11-12 · `1e844f8`

- Added YOLO training and camera inference, the orange hammer dataset, and the first trained weights.

## 2026-10-29 · `afc0727`, `e6a4e40`

- Added RealSense DB3 frame extraction and OWLv2-assisted annotation.
