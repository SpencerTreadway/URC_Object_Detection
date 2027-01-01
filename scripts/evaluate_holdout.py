'''Measure frame-level alerts on a validation recording using the live detector.'''

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from object_detection_camera import ObjectDetector
from perception.types import Frame
from scripts.build_manifest import check_splits
from scripts.refine_prelabels import iou
from scripts.review_prelabels import pixel_boxes

# --- Fixed operating point ---

def evaluate(manifest: Path, model: Path, output: Path, confidence: float) -> Counter:
    '''Report alerts independently of the training library's optimized threshold.'''
    with manifest.open(newline='') as file:
        rows = list(csv.DictReader(file))
    check_splits(rows)
    if output.exists():
        raise FileExistsError(output)

    # resolve images through the prepared validation split only
    folder = manifest.parent / 'prepared/val'
    detector = ObjectDetector(str(model), confidence=confidence, device='cpu')
    if len(detector.model.names) != 1:
        raise ValueError('Expected a single-class detector')

    counts = Counter()
    results = []
    for row in rows:
        if row['split'] != 'val':
            continue

        # resolve validation paths only after excluding training and reserved rows
        image_path = folder / row['image_path']
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f'Cannot read {image_path}')

        # convert normalized labels to pixels using width first, then height
        labels = list(pixel_boxes(folder / row['label_path'], image.shape[1], image.shape[0]))

        # run the same detection component used for live camera frames
        frame = Frame(image, timestamp=int(row['timestamp']) / 1e9)
        detections = detector.detect(frame)

        # score each frame using the best overlap across all label and detection pairs
        overlap = max((iou(d.bounding_box, box) for d in detections for box in labels), default=0.0)

        # measure whether at least one target was localized in each positive frame
        if labels:
            outcome = 'localized' if overlap >= 0.5 else 'missed'
        else:
            outcome = 'false_alarm' if detections else 'quiet'
        counts[outcome] += 1
        results.append([row['session'], image_path.name, confidence, len(labels), len(detections), overlap, outcome])

    # retain per-frame evidence so failures can be inspected without repeating inference
    with output.open('x', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['session', 'image', 'confidence_threshold', 'labels', 'detections', 'best_iou', 'outcome'])
        writer.writerows(results)
    return counts

# --- Command-line options ---

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conf', type=float, default=0.5)
    args = parser.parse_args()
    print(evaluate(args.manifest, args.model, args.output, args.conf))
