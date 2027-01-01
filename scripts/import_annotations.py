"""Convert a single-reviewer Label Studio JSON export to single-class YOLO labels."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

# --- Label Studio to YOLO coordinates ---

def yolo_box(result: dict, label: str, name: str) -> str:
    """Convert top-left percentages to normalized center coordinates."""
    # accept only axis-aligned rectangles for the requested class
    value = result['value']
    if result['type'] != 'rectanglelabels' or value['rectanglelabels'] != [label]:
        raise ValueError(f'{name}: expected a {label} rectangle')
    if value.get('rotation') or result.get('image_rotation'):
        raise ValueError(f'{name}: rotated boxes or images are unsupported')

    # Allow tiny rounding errors at the right and bottom edges of the image.
    x, y, w, h = [value[key] / 100 for key in ('x', 'y', 'width', 'height')]
    if not (0 <= x < x + w <= 1.000001 and 0 <= y < y + h <= 1.000001):
        raise ValueError(f'{name}: invalid box bounds')

    # shift from the top-left corner to the center and use class 0
    return f'0 {x + w / 2:.8f} {y + h / 2:.8f} {w:.8f} {h:.8f}\n'

# --- Review checks and label export ---

def import_reviews(dataset: Path, export: Path, label: str) -> None:
    """Check all reviews before writing labels. Empty reviews represent background."""
    # index the original split and recording kind by exported filename
    with (dataset / 'recordings.csv').open(newline='') as file:
        rows = {row['image']: row for row in csv.DictReader(file)}

    # Only submitted annotations count. An empty result is a verified background frame.
    labels = {}
    counts = Counter()
    for task in json.loads(export.read_text()):
        # match each decoded image URL to exactly one completed review
        name = Path(unquote(task['data']['image'])).name
        reviews = [a for a in task.get('annotations', []) if not a.get('was_cancelled')]
        if name not in rows or name in labels or len(reviews) != 1:
            raise ValueError(f'{name}: expected one submitted review per dataset image')

        # convert all rectangles and check the negative recording assignments
        boxes = ''.join(yolo_box(result, label, name) for result in reviews[0]['result'])
        row = rows[name]
        if row['kind'] == 'negative' and boxes:
            raise ValueError(f'{name}: target found in a declared negative recording')

        labels[name] = boxes
        counts[row['split'], bool(boxes)] += 1

    # catch staged images that were omitted from the review export
    missing = rows.keys() - labels.keys()
    if missing:
        raise ValueError(f'Missing {len(missing)} reviews, including {min(missing)}')

    # report foreground and background coverage separately for each split
    for split in ('train', 'val'):
        print(f'{split}: {counts[split, True]} positive, {counts[split, False]} empty frames')
        if not counts[split, True]:
            raise ValueError(f'No positive frames in {split}')
        if not counts[split, False]:
            print(f'Warning: no background-only frames in {split}')

    # Complete all review checks before writing any files.
    folder = dataset / 'labels'
    if (dataset / 'classes.txt').exists() or folder.exists():
        raise FileExistsError('Dataset already has classes or labels. Existing annotations preserved.')

    # write one label per image, including empty files for reviewed backgrounds
    folder.mkdir()
    for name, text in labels.items():
        (folder / Path(name).with_suffix('.txt')).write_text(text)
    (dataset / 'classes.txt').write_text(label + '\n')

# --- Command line ---

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('export', type=Path)
    parser.add_argument('--label', required=True)

    args = parser.parse_args()
    import_reviews(args.dataset, args.export, args.label)
