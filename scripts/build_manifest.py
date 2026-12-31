'''Recover exported image provenance from extracted recording manifests.'''

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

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

            # extract the recording conditions from the hammer session name
            environment = session.partition('_')[2]

            # load the frame metadata for this recording
            with (directory / 'manifest.csv').open(newline='') as manifest:
                for frame in csv.DictReader(manifest):
                    # identify the frame by its RGB pixels, independent of the exported filename
                    digest = image_digest(directory / frame['rgb_file'])

                    # store the extraction index, color timestamp in nanoseconds and original message ID
                    sources[digest].append({
                        'session': session,
                        'recording_id': recording_id,
                        'frame_index': int(frame['index']),
                        'timestamp': int(frame['color_timestamp_ns']),
                        'color_message_id': int(frame['color_message_id']),
                        'environment': environment,
                    })

    return sources

# --- Export matching ---

def match_exports(dataset: Path, sources: dict[str, list[dict]]) -> list[dict]:
    '''Return unique matches consistent with the exported recording assignments.'''

    # load the expected recording for each exported filename once
    with (dataset / 'recordings.csv').open(newline='') as file:
        recordings = {row['image']: row['recording'] for row in csv.DictReader(file)}

    # collect matches in filename order for reproducible exports
    matches = []
    for image_path in sorted((dataset / 'images').glob('*.png')):
        # pair the image with its YOLO annotation, including empty background files
        label_path = dataset / 'labels' / f'{image_path.stem}.txt'
        if not label_path.is_file():
            print(f'Label file does not exist for {image_path.name}')
            continue

        # look up all source frames with the same decoded pixels
        digest = image_digest(image_path)
        candidates = sources.get(digest, [])

        # skip missing or ambiguous matches instead of guessing the source recording
        if not candidates:
            print(f'No candidate found for {image_path.name}')
            continue
        if len(candidates) > 1:
            print(f'Multiple candidates found for {image_path.name}: {candidates}')
            continue

        # compare the matched recording ID with the assignment in recordings.csv
        candidate = candidates[0].copy()
        expected = recordings.get(image_path.name)
        if expected is None:
            print(f'{image_path.name} not found in recordings.csv')
            continue
        if expected != candidate['recording_id']:
            print(f"{image_path.name} recording_id mismatch: {expected} vs {candidate['recording_id']}")
            continue

        # store paths relative to the dataset so the manifest works on other machines
        candidate['image_path'] = image_path.relative_to(dataset).as_posix()
        candidate['label_path'] = label_path.relative_to(dataset).as_posix()
        candidate['image_sha256'] = digest

        # append the updated copy so the original index can be reused
        matches.append(candidate)

    return matches
