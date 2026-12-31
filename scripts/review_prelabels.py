"""Render reviewed YOLO labels alongside the original proposal previews."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import unquote

import cv2

# --- Reviewed boxes and per-image metadata ---

def pixel_boxes(path: Path, width: int, height: int):
    """Convert normalized YOLO rectangles to half-open pixel bounds."""
    # scale the normalized center and size by the original image dimensions
    for line in path.read_text().splitlines():
        _, x, y, w, h = map(float, line.split())
        left, right = round((x - w / 2) * width), round((x + w / 2) * width)
        top, bottom = round((y - h / 2) * height), round((y + h / 2) * height)
        yield left, top, right, bottom

def review_prelabels(dataset: Path, proposals: Path) -> None:
    """Compare proposal counts with final labels and retain review notes."""
    # load the split and initial proposal count for each image
    with (dataset / 'recordings.csv').open(newline='') as file:
        splits = {row['image']: row['split'] for row in csv.DictReader(file)}
    with (proposals / 'summary.csv').open(newline='') as file:
        counts = {row['image']: int(row['n_boxes']) for row in csv.DictReader(file)}

    # join review notes to filenames and verify full dataset coverage
    tasks = json.loads((dataset / 'reviewed.json').read_text())
    notes = {Path(unquote(task['data']['image'])).name: task.get('meta', {}).get('review_note', '') for task in tasks}
    if splits.keys() != counts.keys() or splits.keys() != notes.keys():
        raise ValueError('Recordings, proposals and reviewed annotations must cover the same images')

    # Preserve OWLv2 previews and any previous review export.
    previews = proposals / 'corrected_preview'
    summary = proposals / 'review_summary.csv'
    if previews.exists() or summary.exists():
        raise FileExistsError(f'Review outputs already exist in {proposals}')

    previews.mkdir()
    rows = []

    # read the original image to recover its pixel dimensions
    for name, split in sorted(splits.items()):
        image = cv2.imread(str(dataset / 'images' / name))
        if image is None:
            raise ValueError(f'Could not read {name}')
        height, width = image.shape[:2]

        # convert the reviewed labels to pixel bounds for this image
        labels = dataset / 'labels' / Path(name).with_suffix('.txt')
        boxes = list(pixel_boxes(labels, width, height))

        # Keep a row for every box, including a blank row for a background frame.
        note = notes[name]
        flag = 'CHECK' if note else 'ok'
        for bounds in boxes or [('', '', '', '')]:
            rows.append([name, split, counts[name], len(boxes), *bounds, flag, note])

        # subtract one from the exclusive edges for OpenCV drawing
        for left, top, right, bottom in boxes:
            cv2.rectangle(image, (left, top), (right - 1, bottom - 1), (0, 245, 65), 2)

        output = previews / Path(name).with_suffix('.jpg')
        if not cv2.imwrite(str(output), image):
            raise OSError(f'Could not write {output}')

    # export the original counts, corrected bounds and review flags
    with summary.open('x', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['image', 'split', 'original_boxes', 'reviewed_boxes', 'left', 'top', 'right', 'bottom', 'flag', 'note'])
        writer.writerows(rows)

# --- Command line ---

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('proposals', type=Path)
    args = parser.parse_args()

    review_prelabels(args.dataset, args.proposals)
