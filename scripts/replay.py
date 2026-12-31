'''Replay an extracted recording with an optional side-by-side preview.'''

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Direct script execution places scripts/ on the import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.replay import RecordedFrame, replay

SESSIONS = {'s00': 'orange_hammer/table_01', 's01': 'orange_hammer/table_02'}

# --- Display ---

def preview(frame: RecordedFrame) -> np.ndarray:
    '''Use a fixed 0-5 m display range so colors stay consistent across frames.'''

    # map five meters to the top of the display range and leave missing samples black
    levels = np.clip(frame.depth_meters() * 51, 0, 255).astype(np.uint8)
    depth = cv2.applyColorMap(levels, cv2.COLORMAP_TURBO)
    depth[frame.depth == 0] = 0

    # resize both views for display without modifying the recorded arrays
    size = (640, 360)
    images = np.hstack([cv2.resize(image, size) for image in (frame.bgr, depth)])
    canvas = cv2.copyMakeBorder(images, 40, 0, 0, 0, cv2.BORDER_CONSTANT)

    # show the signed time difference between the color and depth measurements
    label = f'Frame {frame.index}    Color {frame.timestamp:.6f} s    Color - depth {frame.delta_ms:+.3f} ms    Raw depth 0-5 m'
    cv2.putText(canvas, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas

# --- Playback controls ---

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True, help='s00, s01 or a directory under image_processing/frames')
    parser.add_argument('--mode', choices=['realtime', 'fast', 'manual'], default='realtime')
    parser.add_argument('--preview', action='store_true', help='Display frames. Q or Esc stops playback.')
    args = parser.parse_args()

    # resolve short session names or use the supplied extraction directory
    session = ROOT / 'image_processing/frames' / SESSIONS.get(args.session, args.session)
    manual = args.mode == 'manual'

    count = 0
    try:
        # let the reader pace the frames only in real-time mode
        for frame in replay(session, realtime=args.mode == 'realtime'):
            count += 1
            if args.preview:
                cv2.imshow('RGB and raw depth', preview(frame))

                # wait for a key in manual mode and poll briefly during continuous playback
                key = cv2.waitKey(0 if manual else 1) & 0xff
                if key in (27, ord('q'), ord('Q')):
                    break
            elif manual:
                # advance from the terminal when the preview window is disabled
                if input(f'Frame {frame.index} at {frame.timestamp:.6f} s [Enter next, q quit] ').lower() == 'q':
                    break
    except (OSError, ValueError, KeyError) as error:
        parser.error(f'{session}: {error}')
    finally:
        if args.preview:
            cv2.destroyAllWindows()
    print(f'Replayed {count} frames from {session.name}')

if __name__ == '__main__':
    main()
