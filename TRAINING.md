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

### Optional segmentation for a new object

Run MobileSAM after OWLv2. This needs the existing YOLO dependencies and [MobileSAM weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt) at `pretrained_models/mobile_sam.pt`. The tested SHA-256 is `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`.

```bash
python scripts/segment_prelabels.py datasets/NAME image_processing/prelabels/NAME image_processing/prelabels/NAME/segmented
```

- Use a fresh output directory. Import its `labelstudio_predictions.json` for rectangle review. Original detector scores are preserved.
- Each proposal prompts one mask. Orange outlines show input boxes, blue shading shows candidate masks and green outlines show accepted mask bounds. Duplicate proposals can yield duplicate masks.
- `--min-quality 0.75` gates SAM's estimated mask quality. `--min-iou 0.5` gates overlap between the input box and the tight mask box. Both are starting heuristics. Failed checks retain the original box.
- Check `summary.csv` for `no_prompt` frames. SAM cannot recover a missed object without a prompt. Inspect these manually.
- `masks.csv` maps each zero-based prompt to its decision and candidate PNG, including rejected candidates. A blank path means no usable mask. Only `segmented` rows changed or confirmed the proposed bounds. Review the masks separately before using them.
- `--evaluate-val` compares boxes against existing single-instance validation labels after export. It does not measure mask accuracy.

### Optional second pass for a known object

Use a single-class YOLO checkpoint for the same target when at most one instance appears per frame. For a new class, complete the first review and training cycle first.

```bash
python scripts/refine_prelabels.py datasets/NAME image_processing/prelabels/NAME image_processing/prelabels/NAME/refined --model runs/detect/NAME/weights/best.pt
```

- Use a fresh output directory. The script records the checkpoint hash and inference settings in `model.json`.
- The highest-confidence YOLO box meeting `--conf 0.5` becomes the proposal. Empty frames remain review tasks. Orange previews show OWLv2 boxes and green shows YOLO.
- In `summary.csv`, prioritize added or missing targets, multiple proposals, border crops and disagreements (best overlap below 0.5 IoU). Check empty frames too.
- Add `--evaluate-val` only with existing reviewed labels. It scores the validation split after export. Mean best IoU counts missed positives as zero. Each image can match once at IoU ≥ 0.5.
- Open `refined/labelstudio_predictions.json` for review if you ran this pass. Match the Label Studio class to the checkpoint name.

### Review in Label Studio

By default, import `image_processing/prelabels/NAME/labelstudio_predictions.json` into Label Studio. Review every frame, including those with no proposals.

1. Add a box for each identifiable target. For cropped objects, enclose only the visible portion up to the image boundary.
2. Remove false positives and duplicate boxes. Fit each remaining box to the visible object.
3. Flag ambiguous blur or cropping for a second look. If only an unidentifiable fragment remains, submit an empty annotation.

Export full JSON to `datasets/NAME/reviewed.json`. Keep the original proposals for comparison.

The [controller review](image_processing/prelabels/white_controller/review_summary.csv) illustrates why empty proposals need inspection. Visual review added targets in 80 frames with no proposals and cleared all proposals in 36 frames. The saved boxes can be imported again. The visual corrections have no recorded algorithm for regenerating them from images alone.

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

### Multiple recordings and a reserved test environment

```bash
python scripts/build_manifest.py datasets/white_controller --plan configs/white_controller.csv --frames image_processing/frames/white_controller --output datasets/white_controller/experiments
```

Plans with more than two sessions keep their declared assignments in `experiments/planned/`. Use `train`, `val` and optionally `test`. Give reserved sessions a distinct environment name. The [controller report](docs/reports/CONTROLLER_DATASET.md) documents the seven available sessions and two future captures.

### Optional hammer recording experiments

Build both splits from the existing annotated exports and extracted recordings. This verifies the labels, matches decoded image pixels and stages the YOLO files without starting training.

```bash
python scripts/build_manifest.py datasets/orange_hammer_dataset_01 --plan configs/orange_hammer.csv --frames image_processing/frames/orange_hammer --output datasets/orange_hammer_dataset_01/experiments
```

Experiment B follows the CSV plan. A reverses it. Repeating the command checks existing outputs. Use a fresh output path for a changed dataset. Invalid labels are reported in `annotation_errors.csv` under the selected output directory.

To train either experiment, use a separate run name for each manifest.

```bash
python object_detection_train.py --manifest datasets/orange_hammer_dataset_01/experiments/A/manifest.csv --name hammer_A --model pretrained_models/yolo11n.pt --batch 8 --device mps
python object_detection_train.py --manifest datasets/orange_hammer_dataset_01/experiments/B/manifest.csv --name hammer_B --model pretrained_models/yolo11n.pt --batch 8 --device mps
```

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
