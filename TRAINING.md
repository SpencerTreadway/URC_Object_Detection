# Train a single-object detector

Run from the repository root. Replace uppercase placeholders consistently. For an already labeled dataset, start at step 4.

## 1. Extract recordings and stage images

```bash
python scripts/prepare_recordings.py configs/NAME.csv datasets/NAME --every 5
```

Use a fresh dataset name. Follow the [controller CSV](configs/white_controller.csv) to assign whole recordings to train or val. Paths are relative to `image_processing/realsense_recordings/`.

- `--every 5` keeps every fifth matched pair. Use `--every 1` for all pairs.
- `--max-frames 10` limits a trial to ten saved frames per recording.

## 2. Propose boxes and review them

```bash
python zero_shot_prelabel.py datasets/NAME/images image_processing/prelabels/NAME --prompt "OBJECT DESCRIPTION" --label-name "CLASS" --ls-prefix images
```

- Repeat `--distractor "LOOKALIKE"` for objects the detector might confuse with the target.
- `--threshold 0.2` sets the minimum proposal score. Lower it to catch more candidates.
- `--ls-prefix images` assumes the Label Studio local file root is `datasets/NAME/`.

Import `image_processing/prelabels/NAME/labelstudio_predictions.json` into Label Studio. Submit one review per frame, including empty annotations for negatives. Export full JSON to `datasets/NAME/reviewed.json`.

## 3. Import reviewed labels

```bash
python scripts/import_annotations.py datasets/NAME datasets/NAME/reviewed.json --label "CLASS"
```

Match the Label Studio class name exactly. The importer preserves existing labels and reports positive and empty frame counts per split.

### Optional review previews

```bash
python scripts/review_prelabels.py datasets/NAME image_processing/prelabels/NAME
```

Compare `corrected_preview/` with `preview/`. The script writes `review_summary.csv` and preserves existing review outputs.

## 4. Train YOLO

```bash
python object_detection_train.py --dataset datasets/NAME --name RUN --model pretrained_models/yolo11n.pt --epochs 50 --imgsz 640 --batch 8 --device mps
```

- `--device mps` uses Apple Silicon. Use `--device cpu` for CPU training.
- `--exist-ok` overwrites matching outputs in an existing run. Otherwise, repeated run names get a numeric suffix.
- `--rebuild` deletes and recreates the prepared dataset split.

## 5. Test on a camera

```bash
python object_detection_camera.py --model runs/detect/RUN/weights/best.pt --source 0 --conf 0.5
```

Use the run directory printed during training. `--source` selects a camera index or stream URL. `--conf` sets the minimum detection confidence. Press `q` or Escape to exit.
