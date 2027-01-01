'''Benchmark single-class YOLO checkpoints on complete validation recordings.'''

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.types import Frame
from scripts.build_manifest import check_splits, image_digest
from scripts.refine_prelabels import iou
from scripts.review_prelabels import pixel_boxes

# --- One target per frame ---

def classify(labels, predictions):
    '''Count at most one match per frame and charge extra boxes as false positives.'''

    if len(labels) > 1:
        raise ValueError('Expected reviewed single-instance labels')

    # use the best overlap for the one possible match in a reviewed frame
    overlap = max((iou(labels[0], box) for box in predictions), default=0.0) if labels else 0.0
    if not labels:
        return ('false_alarm' if predictions else 'quiet'), overlap
    if not predictions:
        return 'missed', overlap
    return ('localized' if overlap >= 0.5 else 'poor_overlap'), overlap

def summarize(rows):
    '''Separate box precision and recall from alerts per labeled background frame.'''

    tp = sum(r['outcome'] == 'localized' for r in rows)
    positives = sum(r['positive'] for r in rows)
    boxes = sum(r['detections'] for r in rows)
    alarms = sum(r['outcome'] == 'false_alarm' for r in rows)
    negatives = len(rows) - positives

    # count duplicate boxes against precision but charge at most one alert per background frame
    return dict(
        frames=len(rows), positives=positives, backgrounds=negatives,
        tp=tp, fp=boxes - tp, fn=positives - tp,
        precision=tp / boxes if boxes else None, recall=tp / positives if positives else None,
        alerts=alarms, alert_rate=alarms / negatives if negatives else None,
    )

def write_csv(path, rows):
    # create each report once so a rerun cannot overwrite earlier measurements
    with path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

# --- Timing and representative failures ---

def synchronize(device):
    # wait for queued GPU work before reading the wall clock
    if device == 'mps':
        import torch
        torch.mps.synchronize()

def latency(samples):
    '''Measure single-frame wall time, including transfers and result conversion.'''

    total = np.array([sample['total_ms'] for sample in samples])
    median, p95, p99 = np.percentile(total, [50, 95, 99])
    result = dict(samples=len(total), mean_ms=total.mean(), median_ms=median,
                  p95_ms=p95, p99_ms=p99, fps=1000 / total.mean())

    # Ultralytics reports model stages separately from the surrounding Python work
    for stage in ('preprocess', 'inference', 'postprocess'):
        result[stage + '_ms'] = np.mean([s[stage] for s in samples])
    return result

def gallery(folder, failures):
    '''Sample across the recording so adjacent frames do not dominate each sheet.'''

    for kind, cases in failures.items():
        tiles = []
        for i in np.linspace(0, len(cases) - 1, min(8, len(cases)), dtype=int):
            path, labels, predictions, index = cases[i]
            image = cv2.imread(str(path))

            # draw reviewed boxes in green and model predictions in magenta
            for boxes, color in [(labels, (60, 240, 60)), (predictions, (255, 60, 240))]:
                for x, y, right, bottom in boxes:
                    cv2.rectangle(image, (x, y), (right - 1, bottom - 1), color, 5)

            # retain the original aspect ratio and show the extraction index above the tile
            h, w = image.shape[:2]
            tile = cv2.resize(image, (480, round(h * 480 / w)), interpolation=cv2.INTER_AREA)
            tile = cv2.copyMakeBorder(tile, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(tile, f'{kind}   frame {index}', (8, 21), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[j:j+2]) for j in range(0, len(tiles), 2)])
        if not cv2.imwrite(str(folder / f'{kind}.jpg'), sheet):
            raise OSError(f'Could not write {kind} gallery')

# --- Validation and reporting ---

def benchmark(args):
    import torch
    import ultralytics
    from object_detection_camera import ObjectDetector

    # read validation rows only, leaving reserved test frames out of inference
    with args.manifest.open(newline='') as file:
        rows = list(csv.DictReader(file))
    check_splits(rows)
    validation = [r for r in rows if r['split'] == 'val']
    prepared = args.manifest.parent / 'prepared'
    output = args.output
    if output.exists():
        raise FileExistsError(f'Choose a fresh benchmark output: {output}')
    if 'mps' in args.devices and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable. Use --devices cpu for a CPU-only run.')

    # verify that the prepared validation directory matches the selected manifest
    for key, directory in [('image_path', 'images'), ('label_path', 'labels')]:
        expected = {Path(r[key]).name for r in validation}
        if expected != {p.name for p in (prepared / 'val' / directory).iterdir()}:
            raise ValueError(f'Validation {directory} differ from the manifest')
    label_hash = hashlib.sha256()
    for row in validation:
        if image_digest(prepared / 'val' / row['image_path']) != row['image_sha256']:
            raise ValueError(f"Changed validation image {row['image_path']}")
        label_hash.update(row['label_path'].encode() + b'\0' + (prepared / 'val' / row['label_path']).read_bytes())

    output.mkdir(parents=True)
    settings = dict(
        checkpoint=args.model.as_posix(), sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        manifest=args.manifest.as_posix(), manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        labels_sha256=label_hash.hexdigest(), confidence=0.5, size=640, warmup=10,
        torch=torch.__version__, ultralytics=ultralytics.__version__, platform=platform.platform(),
    )
    (output / 'settings.json').write_text(json.dumps(settings, indent=2))

    # time the same ordered frames on each backend, excluding file decoding and drawing
    records, timings, samples = [], [], []
    groups, failures = defaultdict(list), defaultdict(list)
    for device in args.devices:
        detector = ObjectDetector(str(args.model), confidence=0.5, image_size=640, device=device)
        if len(detector.model.names) != 1:
            raise ValueError('Expected one detector class')

        for index, row in enumerate(validation):
            path = prepared / 'val' / row['image_path']
            frame = Frame(cv2.imread(str(path)), int(row['timestamp']) / 1e9)

            # warm up each backend on the first validation image before timing it
            if index == 0:
                for _ in range(10):
                    detector.detect(frame)

            # include output conversion and wait for the current prediction to finish
            synchronize(device)
            start = time.perf_counter_ns()
            predictions = detector.detect(frame)
            synchronize(device)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            speed = detector.model.predictor.results[0].speed
            samples.append(dict(device=device, image=path.name, total_ms=elapsed, **speed))

            # use CPU predictions for a consistent accuracy comparison across checkpoints
            if device != 'cpu':
                continue

            # convert YOLO labels to the same pixel coordinates as the detector output
            labels = list(pixel_boxes(prepared / 'val' / row['label_path'], *frame.bgr.shape[1::-1]))
            boxes = [d.bounding_box for d in predictions]
            outcome, overlap = classify(labels, boxes)
            record = dict(session=row['session'], image=path.name, positive=int(bool(labels)),
                          detections=len(boxes), best_iou=overlap, outcome=outcome)
            records.append(record)
            groups[row['session']].append(record)

            # collect failure examples while retaining every frame in the metrics
            if outcome not in ('localized', 'quiet'):
                failures[outcome].append((path, labels, boxes, row['frame_index']))

        # summarize only the samples from the current backend
        timings.append(dict(device=device, **latency(samples[-len(validation):])))
        print(timings[-1], flush=True)

    # keep individual observations alongside the per-device and per-recording summaries
    write_csv(output / 'timings.csv', samples)
    write_csv(output / 'latency.csv', timings)
    write_csv(output / 'frames.csv', records)
    write_csv(output / 'recording_metrics.csv', [dict(session=k, **summarize(v)) for k, v in groups.items()])
    gallery(output, failures)

    # evaluate across confidence thresholds separately from the live operating point
    model = ultralytics.YOLO(str(args.model))
    metrics = model.val(data=str(prepared.resolve() / 'data.yaml'), split='val', device='cpu',
                        imgsz=640, batch=8, workers=0, plots=True, verbose=False,
                        project=str(output.resolve()), name='validation')
    (output / 'metrics.json').write_text(json.dumps(metrics.results_dict, indent=2, default=float))

# --- Command-line options ---

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', nargs='+', default=['cpu', 'mps'], choices=['cpu', 'mps'])
    args = parser.parse_args()

    # accuracy uses CPU predictions and each device contributes one timing series
    if 'cpu' not in args.devices or len(set(args.devices)) != len(args.devices):
        parser.error('Include cpu for accuracy and specify each device once')
    benchmark(args)
