# YOLO11n detection baseline

## Results on corrected labels

**V2 improved mAP50–95 by 2.12 percentage points in A and 1.68 in B.** At the camera threshold, A also produced more false boxes. Retain both checkpoints for comparison. Use a new negative recording to evaluate B before selecting a deployment model.

| Checkpoint | Validation | Precision | Recall | mAP50 | mAP50–95 | Curves |
|---|---|---:|---:|---:|---:|---|
| [A v1](v1/A/best.pt) | s01 | 0.8907 | 0.8907 | 0.9504 | 0.7635 | [PR](v1/A/validation/BoxPR_curve.png) · [P](v1/A/validation/BoxP_curve.png) · [R](v1/A/validation/BoxR_curve.png) · [F1](v1/A/validation/BoxF1_curve.png) |
| [A v2](../runs/detect/hammer_A_v2/weights/best.pt) | s01 | 0.8351 | 0.9035 | 0.9506 | 0.7846 | [PR](v2/A/validation/BoxPR_curve.png) · [P](v2/A/validation/BoxP_curve.png) · [R](v2/A/validation/BoxR_curve.png) · [F1](v2/A/validation/BoxF1_curve.png) |
| [B v1](v1/B/best.pt) | s00 | 0.9338 | 0.8820 | 0.9604 | 0.8021 | [PR](v1/B/validation/BoxPR_curve.png) · [P](v1/B/validation/BoxP_curve.png) · [R](v1/B/validation/BoxR_curve.png) · [F1](v1/B/validation/BoxF1_curve.png) |
| [B v2](../runs/detect/hammer_B_v2/weights/best.pt) | s00 | 0.9449 | 0.9017 | 0.9784 | 0.8189 | [PR](v2/B/validation/BoxPR_curve.png) · [P](v2/B/validation/BoxP_curve.png) · [R](v2/B/validation/BoxR_curve.png) · [F1](v2/B/validation/BoxF1_curve.png) |
| [controller v1](v1/controller/best.pt) | p04 + n03 | 0.9987 | 1.0000 | 0.9950 | 0.9697 | [PR](v1/controller/validation/BoxPR_curve.png) · [P](v1/controller/validation/BoxP_curve.png) · [R](v1/controller/validation/BoxR_curve.png) · [F1](v1/controller/validation/BoxF1_curve.png) |

PR shows precision versus recall. P, R and F1 show each metric versus confidence. These box metrics use CPU validation across confidence thresholds. The following table fixes confidence at 0.50.

### Performance by recording at confidence 0.50

| Run | Session | Matched / positive | False boxes | Missed targets | Alerts / background |
|---|---|---:|---:|---:|---:|
| A v1 | s01 | 289/311 | 45 | 22 | 36/202 |
| A v2 | s01 | 297/311 | 89 | 14 | 38/202 |
| B v1 | s00 | 299/356 | 4 | 57 | — |
| B v2 | s00 | 313/356 | 4 | 43 | — |
| controller v1 | n03 | — | 0 | 0 | 0/39 |
| controller v1 | p04 | 43/43 | 0 | 0 | — |

[Recording metrics](recording_metrics.csv) include precision and recall at this fixed threshold. A recovered 14 previously missed targets and lost six. Its background alert rate rose from 17.8% to 18.8%. Of 36 original alerts, 30 cleared, but 32 new ones appeared. The larger problem is extra detections on positive frames. The number of positive frames with multiple predictions rose from 7 to 39. B recovered 19 and lost five, with no background frames to measure false alarms. The controller's zero alerts cover only 39 frames of red fabric.

### Failure gallery

| Repeated pattern | Examples |
|---|---|
| Red screwdriver mistaken for the target | [A v1](v1/A/false_alarm.jpg) frames 256 and 371 improved, but [A v2](v2/A/false_alarm.jpg) still fires on 106 and 113. |
| Yellow handle on another hammer | [A v1](v1/A/false_alarm.jpg) frames 459 and 465 cleared. [A v2](v2/A/false_alarm.jpg) fires on 75 and 387. |
| Cropped or low-angle target missed | [A v1](v1/A/missed.jpg) and [A v2](v2/A/missed.jpg) both miss frames 44 and 121. |
| Inverted view missed | [B v1](v1/B/missed.jpg) and [B v2](v2/B/missed.jpg) both miss 290, 307 and 325. |
| Poor localization despite a detection | [B v1](v1/B/poor_overlap.jpg), [A v2](v2/A/poor_overlap.jpg) and [B v2](v2/B/poor_overlap.jpg) show predictions below the matching threshold. |

![Examples of false alarms on the corrected A checkpoint](v2/A/false_alarm.jpg)

These are observed patterns, not isolated causes. Adjacent failures can be part of one incident. Some empty-labeled frames include orange fragments near the boundary.

### Local latency

[Full timing summary](latency.csv) includes mean preprocessing, inference and postprocessing times in milliseconds. Each row uses one pass at batch size one.

| Run | Device | Frames | Mean ms | Median ms | P95 ms | P99 ms | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| A v1 | CPU | 513 | 19.17 | 19.08 | 20.15 | 20.99 | 52.18 |
| A v1 | MPS | 513 | 6.86 | 6.56 | 9.71 | 11.04 | 145.70 |
| A v2 | CPU | 513 | 18.28 | 18.15 | 19.07 | 20.51 | 54.71 |
| A v2 | MPS | 513 | 6.98 | 6.88 | 9.57 | 10.83 | 143.22 |
| B v1 | CPU | 356 | 19.19 | 18.93 | 20.38 | 24.37 | 52.11 |
| B v1 | MPS | 356 | 6.92 | 6.79 | 9.44 | 10.08 | 144.44 |
| B v2 | CPU | 356 | 18.58 | 18.37 | 19.62 | 26.44 | 53.83 |
| B v2 | MPS | 356 | 7.02 | 6.71 | 9.49 | 10.65 | 142.53 |
| controller v1 | CPU | 82 | 22.24 | 22.15 | 23.13 | 23.74 | 44.97 |
| controller v1 | MPS | 82 | 4.93 | 4.69 | 6.18 | 6.62 | 202.80 |

## What changed

The [v1 archive](v1/inventory.json) contains byte-verified copies of the original [A](v1/A/best.pt), [B](v1/B/best.pt), [earlier hammer](v1/orange_hammer/best.pt) and [controller](v1/controller/best.pt) checkpoints with their training settings and histories. The two reciprocal hammer runs form the comparison. The earlier hammer checkpoint is archived separately.

V1 trained on the original annotations. V2 starts again from the same pretrained YOLO11n weights after the 15 hammer annotation corrections in commit `25b0d23`. Each run uses 50 epochs, MPS, batch 8, 640-pixel input setting, seed 42 and zero data loader workers. [A](../datasets/orange_hammer_dataset_01/experiments/A/manifest.csv) trains on s00 and validates on s01. [B](../datasets/orange_hammer_dataset_01/experiments/B/manifest.csv) reverses the split. The controller uses [its own recording plan](../configs/white_controller.csv) and unchanged weights.

Both versions are **rescored on the same corrected labels**. Historical [v1 results](../docs/reports/HAMMER_EXPERIMENTS.md) used earlier labels and a different validation backend. Within each fold, the image order and labels are verified by digest. Checkpoint selection used the validation labels available during each training run, so the comparison includes the effect of that selection. One seed and two similar studio recordings do not establish outdoor performance. No final test data were used.

## Measurement protocol

- **Box metrics.** Ultralytics CPU validation of the best checkpoint, batch 8. Precision and recall use the library's operating point. mAP50 is average precision at IoU 0.50. mAP50–95 averages over IoU thresholds from 0.50 to 0.95. The controller metrics pool p04 and n03.
- **Frame metrics.** The live [ObjectDetector](../object_detection_camera.py) runs one image at a time on CPU at confidence 0.50. Each positive frame has one reviewed box. At most one detection can match at IoU ≥0.50. Extra detections count as false positives. A prediction with insufficient overlap counts as both a missed target and a false box. A background frame counts as one alert if any detection fires, regardless of box count. A missing denominator means the metric is unavailable.
- **Latency.** Each backend processes the same validation images after ten warm-up calls. The wall clock covers the complete detector call, including transfers and conversion to Python observations. MPS is synchronized before and after each call. File decoding, camera capture, rendering, tracking and depth are excluded. FPS is 1000 divided by mean milliseconds. Stage means come from Ultralytics and omit surrounding Python overhead. These are local Mac measurements, not rover latency. The 82-frame controller tail estimates are particularly sensitive to single slow calls.
- **Artifacts.** Each run folder contains `settings.json` (versions and digests), `metrics.json`, `recording_metrics.csv`, `frames.csv`, `latency.csv`, raw `timings.csv`, and plots under `validation/`. The gallery samples up to eight examples evenly across each ordered failure list. Green marks a reviewed object and magenta a prediction. The labels are the extraction indices.

## Reproduction

Run from the repository root in the project environment. Prepare datasets using [TRAINING.md](../TRAINING.md). Use new output names when repeating runs to keep existing results. For CPU-only benchmarking append `--devices cpu`.

```bash
python scripts/benchmark_detection.py --manifest datasets/orange_hammer_dataset_01/experiments/A/manifest.csv --model benchmarks/v1/A/best.pt --output benchmarks/recheck/A
python scripts/benchmark_detection.py --manifest datasets/orange_hammer_dataset_01/experiments/B/manifest.csv --model benchmarks/v1/B/best.pt --output benchmarks/recheck/B
python scripts/benchmark_detection.py --manifest datasets/white_controller/experiments/planned/manifest.csv --model benchmarks/v1/controller/best.pt --output benchmarks/recheck/controller
```

V2 training commands used for the corrected dataset follow. Substitute each resulting `weights/best.pt` for the corresponding v1 path above to repeat evaluation.

```bash
python object_detection_train.py --manifest datasets/orange_hammer_dataset_01/experiments/A/manifest.csv --name hammer_A_v2 --model pretrained_models/yolo11n.pt --epochs 50 --batch 8 --imgsz 640 --device mps --seed 42
python object_detection_train.py --manifest datasets/orange_hammer_dataset_01/experiments/B/manifest.csv --name hammer_B_v2 --model pretrained_models/yolo11n.pt --epochs 50 --batch 8 --imgsz 640 --device mps --seed 42
```
