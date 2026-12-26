# Perception design

[Learning guide](LEARNING.md) · [Change history](CHANGELOG.md)

## Share one frame across detectors

The caller owns capture. Both detectors accept a BGR array and return a list, including an empty list when nothing is detected. Keep `draw=False` during measurement so overlays cannot affect another detector or the foreground mask.

| Component | Output per detection |
| --- | --- |
| [ObjectDetector](object_detection_camera.py) | Class ID, label, confidence, half-open pixel box |
| [MarkerDetector](aruco_camera.py) | ID, camera XYZ and range in meters, horizontal and vertical bearings in degrees |

ArUco computes rotation internally for drawing axes. The public tuple omits rotation. A shared live loop and the camera-to-rover transform remain to be implemented.

## Split by recording

Adjacent frames share appearance and background. [Training](object_detection_train.py) groups renamed images using [recordings.csv](datasets/orange_hammer_dataset_01/recordings.csv). Add an `image,recording` row for each new image and keep the recording ID stable across exports.

With the default 20% target, the closest whole-recording holdout is `s00` (356 validation images, 41%). Training uses `s01` (513 images). Both recordings show studio tabletop scenes, so outdoor performance remains unmeasured.

## Keep raw and registered depth separate

Timestamp matching limits motion error. Registration maps measurements between the two cameras. Both matter when sampling depth under a color detection.

- **Live** — Pass `create_color_depth_alignment()` to the [RealSense frame reader](realsense_init.py).
- **Recorded** — Run [extraction](extract_db3_frames.py) with `--align-depth` into a fresh directory. Use `aligned_depth/` for color boxes. Preserve `depth/` for the original sensor grid.

Recorded registration assumes undistorted images and known depth units. When samples collide, the nearest color-camera Z wins. Holes remain zero. Sparse valid pixels and orange background objects can bias the masked median.

## Preserve metric scale

[ArUco profiles](aruco_camera.py) use the black-bordered square's side length. The test and keyboard profiles use 2 cm, key uses 1 cm, and route uses 15 cm within the 20 cm face. An explicit `--marker-size` in meters overrides the profile. Dictionary selection is independent.

[Calibration capture](get_cam_data.py) saves intrinsics, distortion, and stream size under `calibration/`. The legacy color archive lacks size metadata. Its assumed 640×480 resolution remains unverified. [Scaling intrinsics](camera_init.py) assumes a resize with unchanged field of view. Use stream-specific intrinsics after a crop or camera mode change.
