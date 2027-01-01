#!/usr/bin/env python3
"""Prepare a YOLO dataset and train an object detector.

The source dataset is expected to contain ``images/``, ``labels/``, ``recordings.csv`` (image,recording with optional split), and
``classes.txt``. Labels use the standard YOLO format:
``class_id x_center y_center width height``.

Example:
    python object_detection_train.py \
        --dataset datasets/orange_hammer_dataset_01 \
        --epochs 50
"""

import argparse
import csv
import filecmp
import json
import random
import shutil
from pathlib import Path

# --- Source images and labels ---

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def read_classes(path: Path) -> list[str]:
    """Read one class name per line, ignoring blank lines."""

    # read the file, strip whitespace, and ignore blank lines
    classes = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not classes:
        raise ValueError(f"No class names found in {path}")
    return classes


def image_label_pairs(dataset_dir: Path) -> list[tuple[Path, Path]]:
    """Return image/label pairs and fail if any label is missing."""

    # find all image and label files
    image_dir = dataset_dir / "images"
    label_dir = dataset_dir / "labels"
    images = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images found in {image_dir}")

    # find corresponding label files and ensure they exist
    pairs = []
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label for {image_path}: {label_path}")
        pairs.append((image_path, label_path))
    return pairs


def link_or_copy(source: Path, destination: Path) -> None:
    """Create a hard link where possible, falling back to a normal copy."""

    # ensure the destination directory exists
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        # create a hard link to the source file
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)

# --- Recording-level holdout and YOLO layout ---

def read_manifest(dataset: Path, path: Path, class_count: int) -> list[dict]:
    """Verify the declared content before adapting an experiment to the trainer."""
    from scripts.build_manifest import check_splits, image_digest, validate_labels

    with path.open(newline='') as file:
        rows = list(csv.DictReader(file))
    check_splits(rows)

    # preserve explicit test reservations even when a supplied manifest changes the split
    with (dataset / 'recordings.csv').open(newline='') as file:
        staged = {row['image']: row for row in csv.DictReader(file)}

    # require exact membership and same-stem labels before opening any supplied path
    expected = {image.name: label.name for image, label in image_label_pairs(dataset)}
    assignments = []
    for row in rows:
        name = Path(row['image_path']).name
        label = expected.pop(name, None)
        if not label or row['image_path'] != f'images/{name}' or row['label_path'] != f'labels/{label}':
            raise ValueError(f'Invalid or repeated manifest pair for {name}')

        if name not in staged or staged[name]['recording'] != row['recording_id']:
            raise ValueError(f'Recording mismatch for {name}')
        if staged[name].get('split') == 'test' and row['split'] != 'test':
            raise ValueError(f'Cannot reassign reserved test image {name}')

        # detect changed pixels or invalid annotations even when a cache exists
        if image_digest(dataset / row['image_path']) != row['image_sha256']:
            raise ValueError(f'Image digest mismatch for {name}')
        errors = validate_labels(dataset / row['label_path'], class_count)
        if errors:
            raise ValueError(f'{label}: {errors}')
        assignments.append(dict(image=name, recording=row['session'], split=row['split']))
    if expected:
        raise ValueError(f'Missing manifest entries: {sorted(expected)}')
    return assignments

def prepare_dataset(
    source_dir: Path,
    output_dir: Path,
    validation_fraction: float,
    seed: int,
    rebuild: bool,
    *,
    manifest_path: Path | None = None,
) -> Path:
    """Create the train/val directory layout expected by Ultralytics."""

    if not 0 < validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")

    # load the class names and map each exported image to its recording
    classes = read_classes(source_dir / 'classes.txt')
    if manifest_path is not None:
        rows = read_manifest(source_dir, manifest_path, len(classes))
    else:
        with (source_dir / 'recordings.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))

    recordings = {}
    assignments = {}
    for row in rows:
        # check for duplicate filenames and missing recording IDs
        name = row['image']
        if name in recordings or not row['recording'].strip():
            raise ValueError(f'Invalid or duplicate recording assignment for {name}')
        recording = row['recording'].strip()
        recordings[name] = recording

        # The first row fixes the split for every frame from this recording.
        if 'split' in row:
            split = row['split']
            if split not in ('train', 'val', 'test') or assignments.setdefault(recording, split) != split:
                raise ValueError(f'Invalid or conflicting split for {recording}')

    # group image and label pairs by source recording before deciding the split
    pairs = image_label_pairs(source_dir)
    groups = {}
    for image, label in pairs:
        if image.name not in recordings:
            raise ValueError(f'Missing recording for {image.name}')
        groups.setdefault(recordings[image.name], []).append((image, label))

    # reserve at least one independent recording for validation
    if len(groups) < 2:
        raise ValueError('Validation requires at least two recordings')

    # Older manifests have no split column. Keep adjacent frames together in both modes.
    if assignments:
        # use the declared assignments when the manifest includes a split column
        remaining = [name for name in groups if assignments[name] == 'train']
        validation_pairs = [pair for name in groups if assignments[name] == 'val' for pair in groups[name]]
        if not remaining or not validation_pairs:
            raise ValueError('Explicit splits require both training and validation images')
    else:
        # Choose whole recordings closest to the target, using the seed for ties.
        remaining = list(groups)
        random.Random(seed).shuffle(remaining)
        validation_pairs = []
        target = len(pairs) * validation_fraction

        # keep one recording for training and stop when another group would worsen the fit
        while len(remaining) > 1:
            gap = target - len(validation_pairs)
            group = min(remaining, key=lambda name: abs(gap - len(groups[name])))
            if validation_pairs and abs(gap - len(groups[group])) >= gap:
                break
            validation_pairs.extend(groups[group])
            remaining.remove(group)

    # collect all image and label pairs from the remaining training recordings
    training_pairs = [pair for name in remaining for pair in groups[name]]
    # keep reserved recordings separate from validation and automatic training metrics
    tests = [name for name in groups if assignments.get(name) == 'test']
    validation = sorted(groups.keys() - set(remaining) - set(tests))
    print(f'Train: {remaining} ({len(training_pairs)}), validation: {validation} ({len(validation_pairs)})')

    splits = [('train', training_pairs), ('val', validation_pairs)]
    if tests:
        test_pairs = [pair for name in tests for pair in groups[name]]
        splits.append(('test', test_pairs))
        print(f'Reserved test: {tests} ({len(test_pairs)})')
    yaml_path = output_dir / 'data.yaml'

    # keep the cached configuration tied to this dataset location and class order
    configuration = "\n".join(
        [
            f"path: {json.dumps(str(output_dir.resolve()))}",
            "train: train/images",
            "val: val/images",
            *(["test: test/images"] if tests else []),
            f"names: {json.dumps(classes)}",
            "",
        ]
    )

    # A cached split may predate the current recording plan. Verify membership before reuse.
    if output_dir.exists():
        if rebuild:
            shutil.rmtree(output_dir)
        else:
            for split, items in splits:
                folder = output_dir / split / 'images'
                if set(folder.iterdir() if folder.is_dir() else []) != {folder / image.name for image, _ in items}:
                    raise FileExistsError(f'{output_dir} has a different split. Choose a new directory or use --rebuild')
                # reject stale copies or labels even when the image names still match
                if manifest_path is not None:
                    labels = output_dir / split / 'labels'
                    if not labels.is_dir() or set(labels.glob('*.txt')) != {labels / label.name for _, label in items}:
                        raise FileExistsError(f'Stale labels in {labels}')
                    for image, label in items:
                        for source, cached in ((image, folder / image.name), (label, labels / label.name)):
                            if not cached.samefile(source) and not filecmp.cmp(source, cached, shallow=False):
                                raise FileExistsError(f'Stale prepared file: {cached}')

            if not yaml_path.is_file():
                raise FileNotFoundError(yaml_path)
            if manifest_path is not None and yaml_path.read_text() != configuration:
                raise FileExistsError(f'Stale dataset configuration: {yaml_path}')
            return yaml_path

    # stage each image alongside its corresponding label in the selected partition
    for split, split_pairs in splits:
        for image_path, label_path in split_pairs:
            link_or_copy(image_path, output_dir / split / "images" / image_path.name)
            link_or_copy(label_path, output_dir / split / "labels" / label_path.name)

    yaml_path.write_text(configuration)
    return yaml_path

# --- Training command ---

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/orange_hammer_dataset_01"),
        help="Source dataset directory (default: datasets/orange_hammer_dataset_01)",
    )
    parser.add_argument(
        "--prepared-dataset",
        type=Path,
        default=None,
        help="Prepared dataset directory (default: <dataset>/yolo_by_recording)",
    )
    parser.add_argument('--manifest', type=Path, help='Verified experiment CSV with explicit session assignments')

    # configure the model and training resources independently of dataset preparation
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument('--device', help='Ultralytics device, e.g. mps or cpu')
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO model")

    # group outputs by project and run name
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="orange_hammer")
    parser.add_argument('--exist-ok', action='store_true', help='Reuse the named run directory and overwrite matching outputs')

    # control the automatic recording split when no explicit plan is supplied
    parser.add_argument("--validation-fraction", type=float, default=0.2, help='Target fraction when recordings.csv has no split column')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recreate the prepared dataset split instead of reusing it",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()

    # Dataset preparation and split tests can run without the model stack.
    from ultralytics import YOLO

    # prepare the split and pass its dataset configuration to YOLO
    default_dir = args.manifest.parent / 'prepared' if args.manifest else args.dataset / 'yolo_by_recording'
    prepared_dir = args.prepared_dataset or default_dir
    data_yaml = prepare_dataset(
        args.dataset,
        prepared_dir,
        args.validation_fraction,
        args.seed,
        args.rebuild,
        manifest_path=args.manifest,
    )

    # Ultralytics prefixes relative project paths with its own runs/<task> directory.
    project = Path(args.project).expanduser().resolve()
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(project),
        name=args.name,
        exist_ok=args.exist_ok,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
