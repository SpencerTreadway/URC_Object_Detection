'''Compare loop and NumPy depth medians on identical synthetic Z16 samples.'''

import argparse
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perception.localization import get_bounding_box_distance
from perception.types import Frame

# --- Reference measurements and test inputs ---

SIZES = ((20, 20), (80, 80), (200, 200), (250, 50), (600, 400))
Box = tuple[int, int, int, int]

def reference_distance(frame: Frame, box: Box) -> float | None:
    '''Collect positive pixels one at a time from an aligned test frame.'''

    # bound each axis independently of the production clipping helper
    left, top, right, bottom = box
    height, width = frame.depth.shape
    values = []
    for y in range(max(top, 0), min(bottom, height)):
        for x in range(max(left, 0), min(right, width)):
            sample = frame.depth[y, x]
            if sample > 0:
                values.append(sample)

    return float(np.median(values) * frame.depth_scale) if values else None

def generate_boxes(image_shape: tuple[int, ...], count: int, seed: int = 42) -> list[Box]:
    '''Cycle through fixed sizes at reproducible positions on the test image.'''

    height, width = image_shape[:2]
    rng = np.random.default_rng(seed)
    boxes = []
    for i in range(count):
        w, h = SIZES[i % len(SIZES)]
        left = int(rng.integers(width - w + 1))
        top = int(rng.integers(height - h + 1))
        boxes.append((left, top, left + w, top + h))
    return boxes

def verify_results(frame: Frame, boxes: list[Box]) -> None:
    '''Require exact equality before reporting any timing results.'''

    # both methods take a median in sensor units and scale once
    for box in boxes:
        expected = reference_distance(frame, box)
        actual = get_bounding_box_distance(frame, box)
        if actual != expected:
            raise ValueError(f'{box} expected {expected} m, received {actual} m')

# --- Single-box CPU timing ---

def benchmark_method(method, frame: Frame, boxes: list[Box]) -> list[float]:
    '''Time each call separately in milliseconds, excluding input generation.'''

    samples = []
    for box in boxes:
        start = perf_counter_ns()
        method(frame, box)
        samples.append((perf_counter_ns() - start) / 1e6)
    return samples

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boxes', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.boxes < len(SIZES) or args.repeats < 1:
        parser.error('Use at least five boxes and one repeat')

    # simulate missing sensor returns while retaining the full unsigned depth buffer
    rng = np.random.default_rng(args.seed)
    depth = rng.integers(1, 5001, (480, 640), dtype=np.uint16)
    depth[rng.random(depth.shape) < 0.1] = 0
    frame = Frame(np.zeros((480, 640, 3), np.uint8), 0., depth=depth, depth_scale=0.001, aligned=True)
    boxes = generate_boxes(depth.shape, args.boxes, args.seed)

    # verification also warms both methods on every box size
    verify_results(frame, boxes)
    print(platform.platform(), platform.python_version(), np.__version__)
    print(f'{len(boxes)} matching estimates, {len(set(boxes))} unique boxes, {args.repeats} repeats, seed {args.seed}')

    # alternate execution order to reduce bias from always running the loop first
    methods = (reference_distance, get_bounding_box_distance)
    samples = {method: [] for method in methods}
    for i in range(args.repeats):
        for method in (methods if i % 2 == 0 else methods[::-1]):
            samples[method].extend(benchmark_method(method, frame, boxes))

    # pool the same box positions across repeats for each size
    print('Size | Loop mean/median/P95 (ms) | NumPy mean/median/P95 (ms) | Mean speedup')
    for i, size in enumerate((*SIZES, None)):
        group = slice(i, None, len(SIZES)) if size else slice(None)
        loop, vector = [np.asarray(samples[m])[group] for m in methods]
        print(size or 'Overall', end='')
        for times in (loop, vector):
            median, p95 = np.percentile(times, [50, 95])
            print(f' | {times.mean():.6f} / {median:.6f} / {p95:.6f}', end='')
        print(f' | {loop.mean() / vector.mean():.2f}x')

if __name__ == '__main__':
    main()
