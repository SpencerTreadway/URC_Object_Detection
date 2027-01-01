# Cross-session hammer experiments · 2026-12-31

**Question.** Can a detector trained on one studio recording localize the orange hammer in another recording? Neighboring frames often show nearly the same view. A random image split can reward memorizing that view. Holding out a complete session gives a better check of transfer within this setting.

## What the repository does

1. [Recording plan](../../configs/orange_hammer.csv) names each original bag and extracted folder. [Manifest generation](../../scripts/build_manifest.py) matches renamed exports to the recorded pixels, checks labels and rejects session or digest overlap. The two session assignments are reversed for A. B follows the plan.
2. [Trainer](../../object_detection_train.py) verifies the CSV against the images and builds separate YOLO directories. Each run starts from the same pretrained YOLO11n checkpoint. Both ran 50 epochs on MPS with image size 640, batch 8 and seed 42. [Commands](../../TRAINING.md#optional-hammer-recording-experiments) reproduce the setup.
3. The held-out recording is scored during training to select the checkpoint. The table uses the final Ultralytics validation of each saved best checkpoint. The CSV histories contain per-epoch measurements, so the last row can differ.
4. [Frame evaluation](../../scripts/evaluate_holdout.py) runs each checkpoint through the repository's camera detector on CPU at confidence 0.5. Each frame is processed separately. No tracking or depth is involved.

| Run | Train → validation | Peak CSV mAP50–95 epoch | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|---:|
| [A](../../runs/detect/hammer_A/results.csv) | s00 → s01 | 25 | 0.891 | 0.882 | 0.942 | 0.757 |
| [B](../../runs/detect/hammer_B/results.csv) | s01 → s00 | 34 | 0.934 | 0.849 | 0.931 | 0.774 |

Precision asks how many predicted boxes are correct. Recall asks how many labeled objects were found. IoU is the fraction of the union of two boxes that overlaps. AP summarizes precision and recall as confidence varies. mAP50 uses an IoU threshold of 0.50. mAP50–95 averages thresholds from 0.50 through 0.95 in steps of 0.05, giving tighter localization more weight.

## What the camera would report at confidence 0.5

| Run | Positive frames with ≥1 match at IoU ≥0.5 | Positive frames without a match | Alerts on empty-labeled frames |
|---|---:|---:|---:|
| [A frame results](../../runs/detect/hammer_A/holdout.csv) | 289/312 (92.6%) | 23 | 36/201 (17.9%) |
| [B frame results](../../runs/detect/hammer_B/holdout.csv) | 299/356 (84.0%) | 57 | No empty frames available |

These are frame counts. A positive frame with several annotations needs only one match to count as localized. Extra detections on a positive frame do not reduce this frame-level fraction. Use the box metrics above for the stricter comparison.

To reproduce the frame check, use a fresh output filename for each run.

```bash
python scripts/evaluate_holdout.py --manifest datasets/orange_hammer_dataset_01/experiments/A/manifest.csv --model runs/detect/hammer_A/weights/best.pt --output hammer_A_check.csv
python scripts/evaluate_holdout.py --manifest datasets/orange_hammer_dataset_01/experiments/B/manifest.csv --model runs/detect/hammer_B/weights/best.pt --output hammer_B_check.csv
```

## Interpretation and remaining work

- Both detectors transfer to the other studio recording. The 0.017 mAP50–95 difference does not establish a winner. Both the training data and the validation scene changed. Only s01 includes background-only labels. Neither recording provides an untouched outdoor test.
- [A's background alerts](../../runs/detect/hammer_A/background_alerts.jpg) cluster on a red screwdriver and another hammer's yellow handle. Some frames contain cropped orange fragments. The 36 alerts are disagreements with saved labels, potentially several views of the same event.
- After these runs, [s01 frame 360](../../datasets/orange_hammer_dataset_01/images/74ccdcdb__000360.png) was corrected to background and [s00 frame 101](../../datasets/orange_hammer_dataset_01/images/94fb4849__000101.png) retained only the full hammer. The owner selected one box for each of the [remaining 13 frames](reviews/multibox_review.csv). The corrected dataset contains 667 single-box images and 202 backgrounds. The reported metrics use the original labels.
- These checks address repeatability and label quality. Camera registration, physical distance and performance in an unseen environment require separate evidence.
