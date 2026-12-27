# URC Object Detection

Train single-class YOLO detectors from RealSense recordings and estimate ArUco marker poses.

- [Train a new detector](TRAINING.md) from DB3 recordings and reviewed Label Studio annotations.
- [Try the hammer model](LEARNING.md) on a saved frame and follow the geometry.
- [Design decisions](DESIGN.md) and [change history](CHANGELOG.md).

## Where files belong

| Location | Contents |
| --- | --- |
| `configs/` | Recording plans. Start from [the example](configs/white_controller.csv). |
| `scripts/` | Commands for preparing recordings and importing reviews |
| `image_processing/realsense_recordings/` | Original DB3 files |
| `image_processing/frames/<run>/<recording>/` | Paired RGB and depth, timestamps, and intrinsics for new runs |
| `image_processing/prelabels/<run>/` | OWLv2 proposals and previews |
| `datasets/<run>/` | Named RGB images, recording assignments, reviews, labels, and prepared YOLO split |
| `pretrained_models/` and `runs/detect/` | Starting weights and training outputs |
| `calibration/` | Camera calibration archives |
| `tests/` | Run with `python -m unittest discover -s tests` in `urc-rover-env` |

The [hammer plan](configs/orange_hammer.csv) maps the original DB3 filenames to `table_01` and `table_02` under `image_processing/frames/orange_hammer/`. To review the [combined hammer proposals](image_processing/prelabels/orange_hammer/labelstudio_predictions.json) in Label Studio, set the document root to `datasets/orange_hammer_dataset_01/`. The [proposal summary](image_processing/prelabels/orange_hammer/summary.csv) maps each image to its source recording and frame.

The [controller dataset](datasets/white_controller/) includes AI-reviewed labels. Each box covers the identifiable portion of the controller, including cropped views. In the [review summary](image_processing/prelabels/white_controller/review_summary.csv), filter for `CHECK` to find 26 uncertain frames. Compare [corrected previews](image_processing/prelabels/white_controller/corrected_preview/) with the original proposals in `preview/`. The reviewed class name is `Controller`.

## Prelabel layout

Each `image_processing/prelabels/<object>/` contains two stages. Keep `datasets/<dataset>/reviewed.json` and `labels/` as the reviewed annotations.

| Stage | Files |
| --- | --- |
| Original proposals | `labelstudio_predictions.json`, `yolo/`, `preview/`, `summary.csv` |
| Review diagnostics | `corrected_preview/`, `review_summary.csv` |

The review CSV lists one row per box and a blank rectangle for background images. Count distinct image names for frame totals. Hammer reviews were reconstructed from the existing YOLO labels, so the original review history is unavailable.

## Planned organization

Move reusable camera, replay, detector, ArUco, and localization code into `perception/` incrementally. Keep command-line entry points in `scripts/`. Add task YAML configurations as their consumers move. Grasping, tracking, gestures, autonomy, simulation, deployment, and benchmarks are future work.
