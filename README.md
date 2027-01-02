# URC Object Detection

Train single-class YOLO detectors from RealSense recordings and estimate ArUco marker poses.

- [Depth estimation benchmark and reproduction command](benchmarks/depth_estimation.md)
- [YOLO11n baseline, corrected models and failure gallery](benchmarks/detection_baseline.md)
- [Hammer cross-session experiments and results](docs/reports/HAMMER_EXPERIMENTS.md)
- [Controller dataset and future captures](docs/reports/CONTROLLER_DATASET.md)
- [Train a new detector](TRAINING.md) from DB3 recordings and reviewed Label Studio annotations.
- [Try the hammer model](LEARNING.md) on a saved frame and follow the geometry.
- [Design decisions](DESIGN.md) and [change history](CHANGELOG.md).

## Environment

Run from the repository root with Python 3.12. For a new Conda environment, run these commands once. If `urc-rover-env` exists, start with activation.

```bash
conda create -n urc-rover-env python=3.12 pip
conda activate urc-rover-env
python -m pip install -r requirements.txt
```

The core install supports OpenCV cameras, ArUco, recorded DB3 extraction and offline depth processing. Add only the workflows you use.

| Workflow | Command |
| --- | --- |
| Live RealSense capture and calibration | `python -m pip install -r requirements/hardware.txt` |
| YOLO inference and fine-tuning | `python -m pip install -r requirements/yolo.txt` |
| YOLO plus OWLv2 prelabeling | `python -m pip install -r requirements/training.txt` |

The [package snapshot](requirements/macos-arm64-snapshot.txt) records the Python distributions installed on Apple Silicon with Python 3.12.16. To match those versions for the full workflow on the same platform, use the following installation command in a fresh environment instead of the unpinned installs above. Label Studio runs separately.

```bash
python -m pip install -r requirements/training.txt -r requirements/hardware.txt -c requirements/macos-arm64-snapshot.txt
```

Verify any installation with `python -m pip check` and `python -m unittest discover -s tests -v`. The core suite skips YOLO when absent. Hardware tests use simulated frames. The [saved-image example](LEARNING.md) exercises actual YOLO weights.

## Offline replay

Run from the repository root with the core dependencies and extracted frames.

```bash
python scripts/replay.py --session s00 --preview
python scripts/replay.py --session s01 --mode fast
python scripts/replay.py --session s00 --mode manual --preview
```

The aliases `s00` and `s01` select `orange_hammer/table_01` and `orange_hammer/table_02`. Other session paths are relative to `image_processing/frames/`.

Playback defaults to recorded color timing. Fast mode skips delays. In manual preview, press any key to advance or Q/Esc to stop. Without a preview, manual mode uses Enter or q in the terminal. The preview shows color time in seconds and signed color minus depth time in milliseconds. Depth colors saturate at 5 m. Black indicates missing depth.

Use `perception.replay.replay(session_path)` to iterate over frames without a window or RealSense SDK. The reader preserves raw uint16 depth and both nanosecond timestamps. Call `frame.depth_meters()` for a converted copy. Raw depth pixels are unaligned, so avoid indexing them with color detections.

## Camera calibration

The NumPy files in `calibration/` store the camera matrix (`K`) and distortion coefficients (`dist`) for each stream. ArUco uses frame calibration first, then the saved color calibration. The bundled files lack resolution metadata. The 640×480 fallback is an assumption. Running `python get_cam_data.py` with a working RealSense **replaces both files** with the active profiles and their image sizes.

## Where files belong

| Location | Contents |
| --- | --- |
| `configs/` | Recording plans. Start from [the example](configs/white_controller.csv). |
| `docs/reports/` | Calibration, dataset and experiment reports. Keep review decisions in `reviews/`. |
| `datasets/<run>/experiments/<split-plan>/` | Track `manifest.csv` for reproducibility. Regenerate `quality.csv` and `prepared/` locally. |
| `scripts/` | Commands for preparing recordings and importing reviews |
| `image_processing/realsense_recordings/` | Original DB3 files |
| `image_processing/frames/<run>/<recording>/` | Paired RGB and depth, timestamps, and intrinsics for new runs |
| `image_processing/prelabels/<run>/` | OWLv2 proposals and previews |
| `datasets/<run>/` | Named RGB images, recording assignments, reviews, labels, and prepared YOLO split |
| `pretrained_models/` and `runs/detect/` | Starting weights and training outputs |
| `calibration/` | Camera calibration archives |
| `tests/` | Run with `python -m unittest discover -s tests` in `urc-rover-env` |

The [hammer plan](configs/orange_hammer.csv) maps the original DB3 filenames to `table_01` and `table_02` under `image_processing/frames/orange_hammer/`. To review the [combined hammer proposals](image_processing/prelabels/orange_hammer/labelstudio_predictions.json) in Label Studio, set the document root to `datasets/orange_hammer_dataset_01/`. The [proposal summary](image_processing/prelabels/orange_hammer/summary.csv) maps each image to its source recording and frame.

The [controller dataset](datasets/white_controller/) includes AI-reviewed labels. Each box covers the identifiable portion of the controller, including cropped views. In the [review summary](image_processing/prelabels/white_controller/review_summary.csv), filter for `CHECK` to find 22 historically flagged frames and see the [review decisions](docs/reports/reviews/flag_review.csv) for all 26 original flags. Compare [corrected previews](image_processing/prelabels/white_controller/corrected_preview/) with the original proposals in `preview/`. The reviewed class name is `Controller`.

## Prelabel layout

Each `image_processing/prelabels/<object>/` contains two stages. Keep `datasets/<dataset>/reviewed.json` and `labels/` as the reviewed annotations.

| Stage | Files |
| --- | --- |
| Original proposals | `labelstudio_predictions.json`, `yolo/`, `preview/`, `summary.csv` |
| Review diagnostics | `corrected_preview/`, `review_summary.csv` |

The review CSV lists one row per box and a blank rectangle for background images. Count distinct image names for frame totals. Hammer reviews were reconstructed from the existing YOLO labels, so the original review history is unavailable.

## Planned organization

The [shared perception types](perception/types.py) define camera inputs and detector outputs. See [frame conventions](DESIGN.md#frame-conventions) for axes, units, and calibration. Use [ArUco](perception/aruco.py) for individual markers and [keyboard detection](docs/KEYBOARD_DETECTOR.md) for key locations. The keyboard geometry still needs physical measurements. Run `python aruco_camera.py --profile keyboard` to preview individual markers. Keep command-line entry points in `scripts/`. Add task YAML configurations as their consumers move. Grasping, tracking, gestures, autonomy, simulation, deployment, and benchmarks are future work.
