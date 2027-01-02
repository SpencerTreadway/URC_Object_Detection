# Perception design

[Learning guide](LEARNING.md) · [Change history](CHANGELOG.md)

## Share one frame across detectors

The caller owns capture. All three detectors accept a [Frame](perception/types.py). Object and marker detectors return lists. The keyboard detector returns one result with an empty key map on detection failure. Use `draw_detections()` for a separate YOLO preview image. Keep ArUco drawing disabled when sharing input pixels.

| Component | Output per detection |
| --- | --- |
| [ObjectDetector](perception/detector.py) | Class ID, label, confidence, half-open pixel box |
| [MarkerDetector](perception/aruco.py) | ID, camera XYZ and range in meters, horizontal and vertical bearings in degrees |
| [KeyboardDetector](perception/keyboard.py) | Rigid keyboard pose, tag agreement and key centers in pixels and camera meters |

Marker and keyboard detection share dictionary setup, marker decoding and the keyboard marker size. Individual markers use a square pose fit. Keyboard tags use a common keyboard coordinate system so their pose estimates can be compared before a joint fit.

YOLO returns `Detection` objects. ArUco returns `MarkerObservation` objects and uses rotation internally for drawing axes. A shared live loop and the camera-to-rover transform remain to be implemented.

## Frame conventions

- `bgr` is a uint8 array shaped (height, width, 3). Pixel (x, y) indexes `bgr[y, x]`. Boxes exclude their right and bottom edges.
- Timestamps are seconds. OpenCV uses host monotonic time at receipt. RealSense uses the color frame clock. Compare timestamps only within the same clock domain.
- Camera axes point right, down and forward. Positions and Euclidean range are meters. Bearing is positive right and elevation positive up, both in degrees.
- ArUco uses frame intrinsics at the supplied resolution. Omitted distortion coefficients imply zero distortion for that matrix. Without a matrix it falls back to the configured calibration or, if disabled, an approximation.
- RealSense capture copies the SDK buffers. Z16 depth uses zero for missing measurements and `depth_scale` meters per unit. Color boxes require depth aligned to the color grid. Their median Z is forward depth.

## Split by recording

Adjacent frames share appearance and background. [Training](object_detection_train.py) groups renamed images using [recordings.csv](datasets/orange_hammer_dataset_01/recordings.csv). For new datasets, [the recording plan](configs/white_controller.csv) assigns each DB3 file to train or val before extraction. The batch script expands this into per-image rows. The trainer rejects conflicting assignments and owns the prepared YOLO layout. Older two-column manifests use automatic holdout.

CSV keeps the recording plan editable without adding a configuration parser. The plan describes source files. Future task YAML files can describe runtime settings independently.

[The manifest builder](scripts/build_manifest.py) matches renamed PNG exports using the decoded BGR shape, dtype and pixel bytes. Each digest must identify a unique source. Each experiment keeps recording IDs, session names and identical image content within one partition. The CSV paths are relative to the annotated dataset. The timestamp is the integer color timestamp in nanoseconds. The frame index identifies a saved pair and the color message ID identifies its source DB3 message. Neither is guaranteed to be a hardware frame counter. Environment tags come from session filenames.

[Experiment A](datasets/orange_hammer_dataset_01/experiments/A/manifest.csv) trains on table_01 and validates on table_02, placing all 202 background images in validation. [Experiment B](datasets/orange_hammer_dataset_01/experiments/B/manifest.csv) fixes `table_01` as validation (356 images) and `table_02` as training (513 images). All 202 background-only images are in training. The validation split cannot measure false alarms on background-only scenes. Both recordings show studio tabletop scenes, so outdoor performance remains unmeasured.

## Keep raw and registered depth separate

Timestamp matching limits motion error. Registration maps measurements between the two cameras. Both matter when sampling depth under a color detection.

- **Live** — Pass the result of `create_color_depth_alignment()` to [read_realsense_frame](realsense_init.py). Omit it to retain the raw depth grid.
- **Recorded** — Run [extraction](extract_db3_frames.py) with `--align-depth` into a fresh directory. Use `aligned_depth/` for color boxes. Preserve `depth/` for the original sensor grid.

Recorded registration assumes undistorted images and known depth units. When samples collide, the nearest color-camera Z wins. Holes remain zero. Sparse valid pixels and background objects can bias the median.

[Localization](perception/localization.py) preserves detection order. Missing depth or an empty set of valid pixels gives `depth_m=None`. Misaligned grids and invalid scales raise errors. Callers can provide a full-frame foreground mask so object-specific appearance rules stay outside the estimator.

## Preserve metric scale

[ArUco profiles](perception/aruco.py) use the black-bordered square's side length. The test and keyboard profiles use 2 cm, key uses 1 cm, and route uses 15 cm within the 20 cm face. An explicit `--marker-size` in meters overrides the profile. Dictionary selection is independent.

[Calibration capture](get_cam_data.py) saves intrinsics, distortion, and stream size under `calibration/`. The legacy color archive lacks size metadata. Its assumed 640×480 resolution remains unverified. [Scaling intrinsics](camera_init.py) assumes a resize with unchanged field of view. Use stream-specific intrinsics after a crop or camera mode change.
