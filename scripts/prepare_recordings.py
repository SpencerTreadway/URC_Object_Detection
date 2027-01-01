"""Extract a recording plan and stage uniquely named RGB frames for annotation."""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Recording plan and extraction ---

def prepare(plan: Path, dataset: Path, every: int, max_frames: int) -> None:
    """Keep original RGB/depth pairs separate from the editable dataset."""
    # load all requested recordings and their split assignments
    with plan.open(newline='') as file:
        rows = list(csv.DictReader(file))

    # Validate the entire plan before creating output directories.
    recordings = (ROOT / 'image_processing/realsense_recordings').resolve()
    sources = set()
    recording_ids = set()
    clips = []

    # resolve each DB3 file relative to the recording directory
    for row in rows:
        name = row['recording']
        source = recordings / name
        if Path(name).is_absolute() or not source.resolve().is_relative_to(recordings) or source.suffix != '.db3' or not source.is_file():
            raise ValueError(f'Expected a relative DB3 path under image_processing/realsense_recordings: {name}')

        # A symlink can give the same recording two different filenames.
        if source.resolve() in sources:
            raise ValueError(f'Repeated recording: {name}')
        sources.add(source.resolve())

        # A stable output ID keeps the original DB3 filename independent of dataset naming.
        recording_id = row.get('recording_id') or source.stem
        if recording_id in ('.', '..') or Path(recording_id).name != recording_id:
            raise ValueError(f'Invalid recording ID: {recording_id}')
        if recording_id.casefold() in recording_ids:
            raise ValueError(f'Repeated recording ID: {recording_id}')
        recording_ids.add(recording_id.casefold())
        clips.append((source, recording_id, row))

        # check the partition and whether the recording contains the target
        if row['split'] not in ('train', 'val', 'test') or row['kind'] not in ('positive', 'negative'):
            raise ValueError(f'Invalid split or kind for {name}')

    # ensure both training and validation have a recording with the target
    if not {'train', 'val'} <= {row['split'] for row in rows if row['kind'] == 'positive'}:
        raise ValueError('Assign a positive recording to each split')

    # reserve separate locations for extracted pairs and editable training images
    frames = ROOT / 'image_processing/frames' / dataset.name
    if dataset.exists() or frames.exists():
        raise FileExistsError(f'Choose a fresh dataset name. Check {dataset} and {frames}')

    images = dataset / 'images'
    images.mkdir(parents=True)
    entries = []
    for source, recording_id, row in clips:
        out = frames / recording_id

        # Use the active environment and let the extractor handle pairing and decoding.
        subprocess.run([
            sys.executable, str(ROOT / 'extract_db3_frames.py'),
            str(source), str(out),
            '--every', str(every),
            '--max-frames', str(max_frames),
        ], check=True)

        # check that extraction produced RGB images before staging the recording
        rgb = sorted((out / 'rgb').glob('*.png'))
        if not rgb:
            raise ValueError(f'No matched frames in {source}')

        # Each recording starts at 000000.png. Keep the source ID through annotation.
        for frame in rgb:
            name = f'{recording_id}__{frame.name}'
            shutil.copyfile(frame, images / name)
            entries.append((name, recording_id, row['split'], row['kind']))
        print(f"{source.name}: {len(rgb)} images for {row['split']}")

    # Publish the manifest only after all recordings have been staged.
    with (dataset / 'recordings.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['image', 'recording', 'split', 'kind'])
        writer.writerows(entries)

# --- Command line ---

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--every', type=int, default=5, help='Keep every Nth matched pair')
    parser.add_argument('--max-frames', type=int, default=0, help='Per recording, 0 for all')

    args = parser.parse_args()
    if args.every < 1 or args.max_frames < 0:
        parser.error('Expected --every >= 1 and --max-frames >= 0')

    prepare(args.plan, args.dataset.resolve(), args.every, args.max_frames)
