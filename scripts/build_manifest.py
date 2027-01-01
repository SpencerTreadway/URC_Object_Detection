'''Recover exported image provenance from extracted recording manifests.'''

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    'image_path', 'label_path', 'session', 'frame_index', 'timestamp', 'split',
    'environment', 'recording_id', 'color_message_id', 'image_sha256',
)

# --- Source identification ---

def image_digest(path: Path) -> str:
    '''Hash the shape, dtype and decoded BGR pixels independently of PNG encoding.'''

    # decode the image in BGR order so every input uses the same channel layout
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Could not read image at {path}')

    # initialize the digest with the image dimensions and data type
    digest = hashlib.sha256()
    digest.update(f'{image.shape}:{image.dtype}:'.encode('ascii'))

    # hash the contiguous pixel buffer directly to avoid re-encoding the image
    digest.update(np.ascontiguousarray(image))
    return digest.hexdigest()

def index_sources(plan: Path, frames: Path) -> dict[str, list[dict]]:
    '''Keep all matching source frames, including identical images across sessions.'''

    # initialize one index for all recordings so duplicate frames retain every candidate
    sources = defaultdict(list)

    # read each recording and its optional extraction ID from the plan
    with plan.open(newline='') as file:
        for recording in csv.DictReader(file):
            # get the original session name and the folder containing its extracted frames
            session = Path(recording['recording']).stem
            recording_id = recording.get('recording_id') or session
            directory = frames / recording_id

            # verify that the recording was extracted before opening its manifest
            if not directory.is_dir():
                raise ValueError(f'Recording directory {directory} does not exist')

            # verify that the extraction folder still belongs to the planned recording
            info = json.loads((directory / 'intrinsics.json').read_text())
            if Path(info['source_recording']).name != Path(recording['recording']).name:
                raise ValueError(f'Wrong source recording for {directory}')

            # explicit conditions take precedence over the legacy hammer filename
            environment = recording.get('environment') or session.partition('_')[2].replace('studiolight', 'studio_light')

            # load the frame metadata for this recording
            with (directory / 'manifest.csv').open(newline='') as manifest:
                indices = set()
                for frame in csv.DictReader(manifest):
                    index = int(frame['index'])
                    if index in indices:
                        raise ValueError(f'Duplicate frame index {index} in {directory}')
                    indices.add(index)

                    # identify the frame by its RGB pixels, independent of the exported filename
                    digest = image_digest(directory / frame['rgb_file'])

                    # store the extraction index, color timestamp in nanoseconds and original message ID
                    sources[digest].append({
                        'session': session,
                        'recording_id': recording_id,
                        'frame_index': index,
                        'timestamp': int(frame['color_timestamp_ns']),
                        'color_message_id': int(frame['color_message_id']),
                        'environment': environment,
                    })

    return sources

# --- Export matching ---

def match_exports(dataset: Path, sources: dict[str, list[dict]]) -> list[dict]:
    '''Require a one-to-one match between the exported and extracted images.'''

    # read the independently assigned recording IDs before matching by content
    recordings = {}
    with (dataset / 'recordings.csv').open(newline='') as file:
        for row in csv.DictReader(file):
            name = row['image']
            if name in recordings:
                raise ValueError(f'Duplicate recording assignment for {name}')
            recordings[name] = row['recording']

    matches = []
    errors = []
    used = set()
    for image in sorted((dataset / 'images').glob('*.png')):
        # label validation checks the contents separately, including empty backgrounds
        label = dataset / 'labels' / f'{image.stem}.txt'
        if not label.is_file():
            errors.append(f'Missing label for {image.name}')
            continue

        # keep all ambiguous candidates in the diagnostic rather than selecting one
        digest = image_digest(image)
        candidates = sources.get(digest, [])
        if len(candidates) != 1:
            errors.append(f'{image.name}: expected one source, found {len(candidates)} {candidates}')
            continue
        source = candidates[0]
        if digest in used:
            errors.append(f'{image.name}: reused source {source}')
            continue
        used.add(digest)

        # compare the recovered session with the existing recording assignment
        expected = recordings.pop(image.name, None)
        if expected != source['recording_id']:
            errors.append(f"{image.name}: expected {expected}, matched {source['recording_id']}")
            continue

        # keep the index reusable and the exported paths relative to the dataset
        matches.append(dict(
            source,
            image_path=image.relative_to(dataset).as_posix(),
            label_path=label.relative_to(dataset).as_posix(),
            image_sha256=digest,
        ))

    # check coverage in both directions before publishing either experiment
    if recordings:
        errors.append(f'Unmatched recording assignments: {sorted(recordings)}')
    for digest in sorted(sources.keys() - used):
        errors.append(f'Unused source: {sources[digest]}')
    if errors:
        raise ValueError('\n'.join(errors))
    return matches

# --- YOLO annotation validation ---

def validate_labels(path: Path, class_count: int) -> list[str]:
    '''Report each invalid rectangle while allowing empty background files.'''
    if not path.is_file():
        return [f'Missing annotation: {path}']

    errors = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue

        # require one integer class ID and four finite normalized coordinates
        fields = line.split()
        try:
            if len(fields) != 5:
                raise ValueError('expected class, center x, center y, width and height')
            if not 0 <= int(fields[0]) < class_count:
                raise ValueError('class ID outside classes.txt')
            x, y, w, h = map(float, fields[1:])
            if not all(map(math.isfinite, (x, y, w, h))):
                raise ValueError('nonfinite coordinates')
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError('invalid normalized center or size')

            # allow one unit of rounding error in six-decimal YOLO exports
            if min(x - w/2, y - h/2) < -1e-6 or max(x + w/2, y + h/2) > 1 + 1e-6:
                raise ValueError('rectangle extends outside the image')
        except ValueError as error:
            errors.append(f'Line {number}: {error}')
    return errors

def check_reviews(dataset: Path, label: str) -> None:
    """Verify the staged labels against a submitted single-class Label Studio export."""
    from scripts.import_annotations import yolo_box

    # match by filename so independently sorted exports produce the same result
    pending = {path.name for path in (dataset / 'images').glob('*.png')}
    for task in json.loads((dataset / 'reviewed.json').read_text()):
        name = Path(unquote(task['data']['image'])).name
        reviews = [item for item in task.get('annotations', []) if not item.get('was_cancelled')]
        if name not in pending or len(reviews) != 1:
            raise ValueError(f'{name}: expected one submitted review per image')
        pending.remove(name)

        # compare normalized coordinates numerically because earlier exports used more decimals
        expected = [yolo_box(box, label, name) for box in reviews[0]['result']]
        path = dataset / 'labels' / Path(name).with_suffix('.txt')
        actual = [line for line in path.read_text().splitlines() if line.strip()]
        if len(expected) != len(actual) or any(
            not np.allclose(list(map(float, a.split())), list(map(float, b.split())), atol=1e-6, rtol=0)
            for a, b in zip(sorted(expected), sorted(actual))
        ):
            raise ValueError(f'{name}: YOLO labels differ from reviewed.json')
    if pending:
        raise ValueError(f'Missing submitted review for {min(pending)}')

def check_annotations(dataset: Path, class_count: int, report: Path) -> None:
    '''Collect dataset-wide label errors before decoding the source recordings.'''
    images = sorted((dataset / 'images').glob('*.png'))
    labels = set((dataset / 'labels').glob('*.txt'))
    errors = []
    for image in images:
        label = dataset / 'labels' / image.with_suffix('.txt').name
        labels.discard(label)
        for message in validate_labels(label, class_count):
            number, reason = '', message
            if message.startswith('Line '):
                number, _, reason = message.removeprefix('Line ').partition(': ')
            errors.append((f'images/{image.name}', f'labels/{label.name}', number, reason))

    # unmatched label files indicate that the staged image set has changed
    for label in sorted(labels):
        errors.append(('', f'labels/{label.name}', '', 'orphan annotation'))
    if errors:
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open('w', newline='') as file:
            writer = csv.writer(file, lineterminator='\n')
            writer.writerow(['image_path', 'label_path', 'line', 'reason'])
            writer.writerows(errors)
        raise ValueError(f'{len(errors)} annotation errors. See {report}')

# --- Recording-level experiments ---

def check_splits(rows: list[dict]) -> None:
    '''Reject any session, recording ID or pixel digest shared between partitions.'''
    for key in ('session', 'recording_id', 'image_sha256'):
        owners = {}
        for row in rows:
            value = row[key]
            split = row['split']
            if not value or owners.setdefault(value, split) != split:
                raise ValueError(f'Invalid or conflicting split for {key} {value}')
    # a named test environment must also be absent from all development sessions
    reserved = {row.get('environment', '').strip().casefold() for row in rows if row['split'] == 'test'}
    if reserved and (not all(reserved) or any(row.get('environment', '').strip().casefold() in reserved for row in rows if row['split'] != 'test')):
        raise ValueError('Test environment must be named and independent')
    partitions = {row['split'] for row in rows}
    if not {'train', 'val'} <= partitions <= {'train', 'val', 'test'}:
        raise ValueError('Expected both train and val partitions')

def assign_splits(rows: list[dict], assignments: dict[str, str]) -> list[dict]:
    '''Copy matched metadata so reversing a holdout preserves the first experiment.'''
    if {row['session'] for row in rows} != assignments.keys():
        raise ValueError('Session coverage differs from the experiment plan')
    assigned = [dict(row, split=assignments[row['session']]) for row in rows]
    check_splits(assigned)
    return assigned

def write_manifest(rows: list[dict], output: Path) -> None:
    '''Write a stable CSV without machine-specific paths or execution times.'''
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: (row['session'], int(row['frame_index']), row['image_path']))
    with output.open('w', encoding='utf-8', newline='') as file:
        fields = (*FIELDS, 'object_model', 'kind', 'box_count') if 'object_model' in ordered[0] else FIELDS
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(ordered)

def write_summary(rows: list[dict], path: Path) -> None:
    """Count reviewed positives, backgrounds and boxes per recording."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['session']].append(row)

    # report image counts separately from boxes so multi-object frames remain visible
    with path.open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['session', 'split', 'images', 'positive', 'background', 'boxes', 'multi_box'])
        for session, group in sorted(groups.items()):
            counts = [row['box_count'] for row in group]
            empty = counts.count(0)
            writer.writerow([session, group[0]['split'], len(group), len(group) - empty, empty, sum(counts), sum(n > 1 for n in counts)])

def build(dataset: Path, plan: Path, frames: Path, output: Path) -> None:
    '''Prepare planned or reciprocal holdouts without starting a training run.'''
    from object_detection_train import prepare_dataset, read_classes

    # validate all annotations and match the exported images only once
    classes = read_classes(dataset / 'classes.txt')
    check_annotations(dataset, len(classes), output / 'annotation_errors.csv')
    if len(classes) == 1 and (dataset / 'reviewed.json').is_file():
        check_reviews(dataset, classes[0])
    rows = match_exports(dataset, index_sources(plan, frames))

    # retain reciprocal experiments for the two-session hammer plan
    with plan.open(newline='') as file:
        recordings = list(csv.DictReader(file))
    metadata = {Path(row['recording']).stem: row for row in recordings}
    if len(metadata) != len(recordings):
        raise ValueError('Session names must be unique')
    baseline = {name: row['split'] for name, row in metadata.items()}
    if len(baseline) == 2 and set(baseline.values()) == {'train', 'val'}:
        reverse = {name: 'val' if split == 'train' else 'train' for name, split in baseline.items()}
        experiments = [('A', reverse), ('B', baseline)]
    else:
        # preserve the explicit plan for larger datasets, including reserved test recordings
        experiments = [('planned', baseline)]
        for row in rows:
            recording = metadata[row['session']]
            row['object_model'] = recording.get('object_model', '')
            row['kind'] = recording.get('kind', '')
            lines = (dataset / row['label_path']).read_text().splitlines()
            row['box_count'] = sum(bool(line.strip()) for line in lines)
            if row['kind'] == 'negative' and row['box_count']:
                raise ValueError(f"Unexpected target in negative recording: {row['image_path']}")

    for experiment, assignments in experiments:
        folder = output / experiment
        manifest = folder / 'manifest.csv'
        assigned = assign_splits(rows, assignments)
        print(f'Experiment {experiment}: {len(rows)} images')

        # verify an existing split before reusing its manifest and prepared images
        if manifest.exists():
            with manifest.open(newline='') as file:
                existing = list(csv.DictReader(file))
            expected = [{k: str(v) for k, v in row.items()} for row in assigned]
            if sorted(existing, key=lambda r: r['image_path']) != sorted(expected, key=lambda r: r['image_path']):
                raise FileExistsError(f'Different manifest at {manifest}. Choose a fresh output directory.')
        else:
            write_manifest(assigned, manifest)
        prepare_dataset(dataset, folder / 'prepared', 0.2, 42, False, manifest_path=manifest)
        if experiment == 'planned':
            write_summary(assigned, folder / 'quality.csv')

# --- Command line ---

if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.dataset, args.plan, args.frames, args.output)
