# From a camera frame to a rover observation

[Train a new object detector](TRAINING.md) · [Design decisions](DESIGN.md) · [Change history](CHANGELOG.md)

Start with one saved image. YOLO locates the hammer in pixels. ArUco can estimate a marker's position in meters because its physical size is known. A hammer box needs another source of scale, such as registered depth.

## Try one frame

Run from the repository root in the project Python environment. This example uses the saved weights and requires no camera.

```python
import cv2

from perception.detector import ObjectDetector
from perception.types import Frame

image = cv2.imread('image_processing/frames/orange_hammer/table_01/rgb/000150.png')
frame = Frame(bgr=image, timestamp=0.0)  # Single still image, no elapsed time.
detector = ObjectDetector('runs/detect/orange_hammer/weights/best.pt', device='cpu')

for obj in detector.detect(frame):
    left, top, right, bottom = obj.bounding_box
    crop = frame.bgr[top:bottom, left:right]
    print(obj.label, round(obj.confidence, 3), crop.shape)
```

Boxes use horizontal then vertical coordinates. NumPy indexes rows before columns. The crop should have shape `(bottom - top, right - left, 3)`. This is an inference check only. The current hammer run trained on `table_02` and used `table_01` for validation. The example comes from that validation recording.

## Recover a 3D point

For live RGB-D capture, create `alignment = create_color_depth_alignment()` once. Each call to `read_realsense_frame(pipeline, alignment)` produces a frame you can pass to both detectors. Use `localize_detections(frame, detector.detect(frame))` from `perception.localization` to associate each detection with median forward depth in meters. An optional full-frame foreground mask restricts the sampled pixels. That median alone does not identify a particular surface point.

Pick a foreground pixel `(u, v)` with valid, color-aligned depth. For a recorded aligned PNG, multiply `depth[v, u]` by `depth_scale_m_per_unit` from the matching `intrinsics.json` to obtain forward depth Z in meters. Zero means missing data.

For an undistorted image, use the matching **color** intrinsics.

```python
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
distance = (X**2 + Y**2 + Z**2)**0.5
```

Camera axes point right, down, and forward. At the principal point, X and Y vanish and distance equals Z. Away from it, distance exceeds Z.

A hammer occupies only part of its box. Compare the median depth over all valid box pixels with the median over orange pixels. Check how many measurements survive masking before trusting either estimate. A box median alone cannot identify a grasp point.

## Follow the code

| Question | Where to read |
| --- | --- |
| How do RGB and depth pixels correspond? | [DB3 extraction](extract_db3_frames.py) and [live alignment](realsense_init.py) |
| How can four corners give a position? | [ArUco pose estimation](perception/aruco.py) fits a known square to its observed corners with `solvePnP`. |
| How were the labels proposed? | [OWLv2 prelabeling](zero_shot_prelabel.py) compares target and distractor prompts, suppresses duplicate boxes, and exports proposals for review. |
| How does the model learn from reviewed labels? | [Training](object_detection_train.py) pairs images with normalized boxes, holds out recordings, and fine-tunes YOLO. |

## Why training has two preparation scripts

[Batch preparation](scripts/prepare_recordings.py) runs [the extractor](extract_db3_frames.py) for each DB3 file. Two recordings can both produce `000000.png`. Prefixing each RGB copy with the recording name keeps both images identifiable during review.

[Annotation import](scripts/import_annotations.py) converts reviewed rectangles. A box starting at (10%, 20%) with width 40% and height 20% has center (30%, 30%). Its YOLO row is `0 0.3 0.3 0.4 0.2`. A submitted empty review means background. An unreviewed image is still unknown.

## From a box to a mask

[MobileSAM refinement](scripts/segment_prelabels.py) uses each detector box as a spatial prompt. The detector supplies the class. SAM estimates which pixels belong together, so a prompt on a controller grip can segment just the grip. A high mask quality score alone cannot establish object identity.

Each mask is a full-resolution grayscale PNG on the color grid. Zero means background and 255 means candidate foreground. Its half-open bounding box ends one pixel beyond the last foreground column and row. This preserves objects touching the image border.

For depth localization, first verify that depth is registered to the same color grid. Convert the PNG to a boolean mask and intersect it with valid depth. Applying color masks directly to raw depth can select the wrong surface.
