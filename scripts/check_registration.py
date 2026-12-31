'''Compare raw and projected depth against fixed orange hammer silhouettes.'''

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from extract_db3_frames import depth_to_color_transform, read_topic_ids, register_depth
from perception.replay import replay

# Frame index, first orange column on the left of the head, scan row.
REFERENCES = {
    's00': [(0, 638, 505), (32, 506, 296), (129, 572, 332), (161, 518, 402), (193, 190, 485)],
    's01': [(0, 310, 350), (12, 330, 380), (165, 258, 350), (186, 358, 379), (197, 332, 385)],
}
DATA = ROOT / 'image_processing'
OUTPUT = ROOT / 'calibration/overlays'

# --- Depth discontinuities ---

def depth_edges(z: np.ndarray, threshold: float) -> np.ndarray:
    '''Mark the nearer side of horizontal and vertical steps in metres.'''
    edges = np.zeros(z.shape, bool)

    # repeat the horizontal comparison on the transposed arrays to find vertical steps
    for values, mask in ((z, edges), (z.T, edges.T)):
        left, right = values[:, :-1], values[:, 1:]

        # exclude holes and mark the foreground side of each depth change
        valid = (left > 0) & (right > 0)
        mask[:, :-1] |= valid & (right - left > threshold + 1e-9)
        mask[:, 1:] |= valid & (left - right > threshold + 1e-9)
    return edges

def measure(z: np.ndarray, x: int, y: int, cutoff: float | None):
    '''Bracket the half-height crossing without filling occlusion holes.'''

    # scan 32 pixels on either side of the visible hammer edge
    line = z[y, x - 32:x + 33]
    if cutoff is None:
        return None

    # find transitions from the distant background to the nearer hammer
    valid = np.flatnonzero(line)
    above = line[valid] > cutoff
    crossings = np.flatnonzero(above[:-1] & ~above[1:])
    if len(crossings) != 1:
        return None

    # report the two bounding samples and reject gaps wider than 16 pixels
    a, b = valid[crossings[0]:crossings[0] + 2] - 32
    return (int(a), int(b)) if b - a <= 16 else None

def reference_depths(z, x, y):
    # Use common surface estimates so projection holes cannot shift the cutoff.
    background = z[y-5:y+6, x-32:x-22]
    foreground = z[y-5:y+6, x+28:x+42]
    if np.count_nonzero(foreground) < 55:
        return None, None

    # estimate the foreground depth from valid pixels inside the hammer
    near = np.median(foreground[foreground > 0])
    if np.count_nonzero(background) < 55:
        return near, None

    # require at least 25 mm of separation before using the midpoint as a cutoff
    far = np.median(background[background > 0])
    if far - near < 0.025:
        return near, None

    return near, (near + far) / 2

# --- Native-resolution overlays ---

def panel(frame, z, x, y, threshold, projected, cutoff):
    # use orange for raw measurements and cyan for projected measurements
    color = (255, 255, 0) if projected else (0, 145, 255)
    image = frame.bgr.copy()

    # darken missing depth and overlay the measured discontinuities
    image[z == 0] //= 3
    edges = depth_edges(z, threshold)
    image[edges] = color
    bounds = measure(z, x, y, cutoff)

    # Keep the measured row visible between the reference ticks.
    for dy in (-12, 12):
        cv2.line(image, (x, y + dy), (x, y + dy // 3), (255, 255, 255), 2)
    cv2.rectangle(image, (x - 32, y - 16), (x + 32, y + 16), (255, 255, 255))

    # draw the crossing interval slightly below the sampled row
    if bounds:
        cv2.line(image, (x + bounds[0], y + 3), (x + bounds[1], y + 3), (255, 0, 255), 2)

    name = 'Projected' if projected else 'Raw'
    label = f'{name}   frame {frame.index}   RGB - depth {frame.delta_ms:+.2f} ms   step > {threshold*1000:g} mm'
    cv2.rectangle(image, (0, 0), (image.shape[1], 38), (20, 20, 20), -1)
    cv2.putText(image, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return image, bounds, int(edges.sum())

def check_session(session: str, threshold: float) -> None:
    # resolve the extraction folder and original recording for this session
    folder = 'table_01' if session == 's00' else 'table_02'
    path = DATA / 'frames/orange_hammer' / folder
    info = json.loads((path / 'intrinsics.json').read_text())
    bag = DATA / 'realsense_recordings/orange_hammer' / info['source_recording']

    # read the depth-to-color transform without modifying the recording
    database = sqlite3.connect(bag.as_uri() + '?mode=ro', uri=True)
    try:
        transform = depth_to_color_transform(database, read_topic_ids(database))
    finally:
        database.close()

    # collect measurements and matching crops for the session report
    OUTPUT.mkdir(parents=True, exist_ok=True)
    references = REFERENCES[session]
    rows = []
    crops = []

    # decode only the reference frames and verify their order
    for frame in replay(path, indices={i for i, _, _ in references}):
        index, x, y = references[len(rows)]
        if frame.index != index:
            raise ValueError(f'Expected {session} frame {index}, got {frame.index}')

        # project the raw depth samples onto the color camera grid
        aligned = register_depth(frame.depth, info['depth'], info['color'], frame.depth_scale, transform)
        z = frame.depth_meters()

        # compare both panels using the same foreground and background estimates
        depth, cutoff = reference_depths(z, x, y)
        raw, before, n_raw = panel(frame, z, x, y, threshold, False, cutoff)
        projected, after, n_projected = panel(frame, aligned * frame.depth_scale, x, y, threshold, True, cutoff)

        # save the full-resolution pair before assembling the detail sheet
        target = OUTPUT / f'{session}_{index:03}.jpg'
        if not cv2.imwrite(str(target), np.hstack((raw, projected)), [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f'Cannot save {target}')
        # Keep an unobstructed RGB reference beside each measured boundary.
        crop = np.hstack([image[y-50:y+50, x-100:x+100] for image in (frame.bgr, raw, projected)])
        crops.append(crop)
        rows.append([index, x, y, frame.delta_ms, depth, before, after, n_raw, n_projected])

    # check that every reference frame contributed a measurement
    if len(rows) != len(references):
        raise ValueError(f'Incomplete manifest for {session}')
    if not cv2.imwrite(str(OUTPUT / f'{session}_detail.png'), np.vstack(crops)):
        raise OSError(f'Cannot save {session} detail')

    # export the signed pixel offsets and edge counts for each comparison
    with (OUTPUT / f'{session}.csv').open('w', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['index', 'x', 'y', 'delta_ms', 'raw_patch_z_m', 'raw_dx_px', 'projected_dx_px', 'raw_edges', 'projected_edges'])
        writer.writerows(rows)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', choices=REFERENCES, help='Default runs both recordings')
    parser.add_argument('--threshold-mm', type=float, default=4, help='Display threshold for adjacent depth samples')
    args = parser.parse_args()
    if not np.isfinite(args.threshold_mm) or args.threshold_mm <= 0:
        parser.error('Expected a positive finite threshold')
    for session in [args.session] if args.session else REFERENCES:
        check_session(session, args.threshold_mm / 1000)
        print(f'Saved {session} comparisons in {OUTPUT}')
