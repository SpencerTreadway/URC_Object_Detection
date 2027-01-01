'''Re-propose at most one target per image using a previously trained YOLO model.'''

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perception.types import Frame
from scripts.review_prelabels import pixel_boxes
from zero_shot_prelabel import to_labelstudio_task, to_yolo_line

# --- Single-instance review policy ---

def iou(a, b) -> float:
    '''Intersection over union for half-open pixel bounds.'''

    # clip the intersection dimensions at zero for disjoint boxes
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height

    # subtract the shared area once when computing the union
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap) if overlap else 0.0

def propose(original, detections, size):
    '''Use YOLO for coordinates and OWLv2 disagreement for review priority.'''

    # distinguish an empty frame from a detector missing an existing proposal
    if not detections:
        return [], 'missing' if original else 'empty'

    # select the highest confidence target for this single-instance dataset
    best = max(detections, key=lambda item: item.confidence)
    x1, y1, x2, y2 = best.bounding_box
    flags = []

    # flag new detections and boxes that disagree with every original proposal
    if not original:
        flags.append('added')
    elif max(iou(box, best.bounding_box) for box in original) < 0.5:
        flags.append('disagree')

    # mark competing boxes and possible crops at the image boundary
    if len(original) > 1 or len(detections) > 1:
        flags.append('multiple')
    if x1 == 0 or y1 == 0 or x2 == size[0] or y2 == size[1]:
        flags.append('border')
    return [(*best.bounding_box, best.confidence)], '+'.join(flags) or 'agree'

# --- Optional comparison against reviewed validation labels ---

def evaluate(rows, dataset, original, output):
    '''Credit one match per image. Extra proposals count as false positives.'''

    # score the original and refined proposals against the same validation labels
    for folder in (original, output):
        tp = fp = fn = 0
        overlaps = []
        for row in rows:
            if row['split'] != 'val':
                continue

            # load the reviewed box in the original image coordinates
            name = Path(row['image']).with_suffix('.txt')
            size = row['width'], row['height']
            labels = list(pixel_boxes(dataset / 'labels' / name, *size))
            if len(labels) > 1:
                raise ValueError(f'Expected at most one reviewed target in {name}')

            # find the best overlap and count a missed positive as zero
            boxes = list(pixel_boxes(folder / 'yolo' / name, *size))
            overlap = max((iou(box, labels[0]) for box in boxes), default=0) if labels else 0
            if labels:
                overlaps.append(overlap)

            # credit at most one true positive and count additional detections as false positives
            matched = int(overlap >= 0.5)
            tp += matched
            fp += len(boxes) - matched
            fn += len(labels) - matched
        mean = sum(overlaps) / len(overlaps) if overlaps else None
        print(f'{folder}: TP={tp} FP={fp} FN={fn} mean best positive IoU={mean}')

# --- Proposal export ---

def refine(args):
    from object_detection_camera import ObjectDetector

    # read the staged images and protect any earlier review output
    with (args.dataset / 'recordings.csv').open(newline='') as file:
        records = list(csv.DictReader(file))
    if not records:
        raise ValueError('Empty recording manifest')
    if args.output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {args.output}')

    # Require a local checkpoint. Record its identity even if best.pt is replaced later.
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    detector = ObjectDetector(str(args.model), confidence=args.conf, device='cpu')
    if len(detector.model.names) != 1:
        raise ValueError('Expected a single-class YOLO checkpoint')
    label = detector.model.names[0]

    # create separate preview and label directories for this checkpoint
    args.output.mkdir(parents=True)
    (args.output / 'yolo').mkdir()
    (args.output / 'preview').mkdir()
    settings = dict(model=str(args.model), sha256=digest, label=label, **detector.options)
    (args.output / 'model.json').write_text(json.dumps(settings, indent=2))

    rows, tasks = [], []
    for record in records:
        # load the image and recover its original dimensions
        name = record['image']
        image = cv2.imread(str(args.dataset / 'images' / name))
        if image is None:
            raise ValueError(f'Cannot read {name}')
        height, width = image.shape[:2]
        size = width, height

        # compare the saved proposals with a fresh detector prediction
        filename = Path(name).with_suffix('.txt')
        original = list(pixel_boxes(args.proposals / 'yolo' / filename, *size))
        detections = detector.detect(Frame(image, timestamp=0.0))
        boxes, flag = propose(original, detections, size)

        # Keep even an empty prediction as a review task, never a submitted negative.
        url = f'/data/local-files/?d=images/{name}'
        tasks.append(to_labelstudio_task(url, size, boxes, label, 'label', 'image', digest))

        # write normalized YOLO coordinates and retain the top score for review
        lines = ''.join(to_yolo_line(box, size) + '\n' for box in boxes)
        (args.output / 'yolo' / filename).write_text(lines)
        score = boxes[0][-1] if boxes else 0
        rows.append(dict(image=name, split=record['split'], width=width, height=height,
                         original_boxes=len(original), n_boxes=len(boxes), top_score=score, flag=flag))

        # draw original proposals in orange and the selected prediction in green
        for left, top, right, bottom in original:
            cv2.rectangle(image, (left, top), (right-1, bottom-1), (0, 145, 255), 2)
        for left, top, right, bottom, _ in boxes:
            cv2.rectangle(image, (left, top), (right-1, bottom-1), (0, 255, 0), 2)
        if not cv2.imwrite(str(args.output / 'preview' / Path(name).with_suffix('.jpg')), image):
            raise OSError(f'Cannot save preview for {name}')

    # save the review tasks and one summary row per image
    (args.output / 'labelstudio_predictions.json').write_text(json.dumps(tasks, indent=2))
    with (args.output / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Exported {len(tasks)} review tasks to {args.output}')

    # use reviewed labels only after generating all predictions
    if args.evaluate_val:
        evaluate(rows, args.dataset, args.proposals, args.output)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('proposals', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--conf', type=float, default=0.5)
    parser.add_argument('--evaluate-val', action='store_true', help='Compare with existing reviewed validation labels after export')
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error('Expected 0 < conf <= 1')
    refine(args)
