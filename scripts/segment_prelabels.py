'''Use MobileSAM box prompts to suggest tighter boxes and save RGB-grid masks.'''

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.refine_prelabels import evaluate, iou
from scripts.review_prelabels import pixel_boxes
from zero_shot_prelabel import to_yolo_line

# --- Mask geometry and review decisions ---

def choose_box(prompt, mask, quality, min_quality, min_iou):
    '''Keep the prompt when segmentation is unreliable. Bounds are half-open.'''

    # keep the original box if the prompt produced no foreground
    if mask is None or not mask.any():
        return prompt, 'missing'

    # convert the mask extent to exclusive right and bottom pixel bounds
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    candidate = (x, y, x + w, y + h)

    # check mask quality and agreement with the input box independently
    if quality < min_quality:
        return prompt, 'low_quality'
    if iou(prompt, candidate) < min_iou:
        return prompt, 'disagree'
    return candidate, 'segmented'

def check_prompt(box, result, width, height):
    # The two exporters round differently. Allow one pixel, but reject reordered prompts.
    value = result['value']
    x = value['x'] * width / 100
    y = value['y'] * height / 100
    expected = (x, y, x + value['width'] * width / 100, y + value['height'] * height / 100)
    size = (result['original_width'], result['original_height'])
    return size == (width, height) and np.allclose(box, expected, atol=1, rtol=0)

def predict_masks(model, image, prompts):
    '''Encode once per image. Empty prompts would trigger automatic segmentation.'''
    if not prompts:
        return {}

    # send all box prompts together so the image is encoded once
    result = model.predict(image, bboxes=[list(box) for box in prompts], device='cpu', conf=0.0, verbose=False)[0]
    if result.masks is None:
        return {}

    # verify the masks are on the original color pixel grid
    masks = result.masks.data.cpu().numpy().astype(bool, copy=False)
    if masks.shape[1:] != image.shape[:2]:
        raise ValueError('SAM mask resolution differs from the original image')

    # Ultralytics SAM stores the original prompt index in cls after score filtering.
    indices = result.boxes.cls.int().cpu().tolist()
    if len(set(indices)) != len(indices) or not set(indices) <= set(range(len(prompts))):
        raise ValueError('Cannot associate SAM masks with prompt indices')
    scores = result.boxes.conf.cpu().tolist()
    return {i: (mask, score) for i, mask, score in zip(indices, masks, scores, strict=True)}

def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')

# --- Export review candidates, leaving source predictions untouched ---

def segment_frame(model, image, name, prompts, results, args):
    # predict the masks before drawing any overlays on the image
    height, width = image.shape[:2]
    masks = predict_masks(model, image, prompts)
    lines, details = [], []

    # associate each prompt with its own rectangle and mask decision
    for index, (prompt, result) in enumerate(zip(prompts, results, strict=True)):
        mask, quality = masks.get(index, (None, 0.0))
        box, flag = choose_box(prompt, mask, quality, args.min_quality, args.min_iou)
        path = ''

        # save nonempty candidates as binary PNGs, including those flagged for review
        if mask is not None and mask.any():
            path = f'masks/{Path(name).stem}_{index:02}.png'
            save_image(args.output / path, mask.astype(np.uint8) * 255)
            image[mask] = image[mask] * 0.65 + np.array([90, 65, 0])

        # Keep detector confidence separate from SAM's estimate of mask quality.
        left, top, right, bottom = box
        result['value'].update(
            x=100 * left / width, y=100 * top / height,
            width=100 * (right - left) / width, height=100 * (bottom - top) / height,
        )
        lines.append(to_yolo_line((*box, result['score']), (width, height)))
        details.append([name, index, path, quality, flag])

        # draw the original box in orange and accepted mask bounds in green
        x1, y1, x2, y2 = prompt
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), (0, 145, 255), 2)
        if flag == 'segmented':
            cv2.rectangle(image, (left, top), (right - 1, bottom - 1), (0, 255, 0), 2)

    # export the annotated preview separately from the normalized labels
    save_image(args.output / 'preview' / Path(name).with_suffix('.jpg'), image)
    (args.output / 'yolo' / Path(name).with_suffix('.txt')).write_text(''.join(line + '\n' for line in lines))
    return details

def segment(args):
    import ultralytics

    if args.output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {args.output}')

    # match prediction tasks to the staged dataset by filename
    with (args.dataset / 'recordings.csv').open(newline='') as file:
        splits = {row['image']: row['split'] for row in csv.DictReader(file)}
    tasks = json.loads((args.proposals / 'labelstudio_predictions.json').read_text())
    names = [Path(unquote(task['data']['image'])).name for task in tasks]
    if not tasks or len(set(names)) != len(tasks) or set(names) != splits.keys():
        raise ValueError('Expected one prediction task per manifest image')

    # record the checkpoint identity and segmentation thresholds for this run
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    model = ultralytics.SAM(str(args.model))
    args.output.mkdir(parents=True)
    for folder in ('preview', 'yolo', 'masks'):
        (args.output / folder).mkdir()
    settings = dict(model=str(args.model), sha256=digest, ultralytics=ultralytics.__version__,
                    device='cpu', min_quality=args.min_quality, min_iou=args.min_iou)
    (args.output / 'model.json').write_text(json.dumps(settings, indent=2))

    rows, details = [], []
    for name, task in zip(names, tasks):
        # load the original image before converting normalized boxes to pixels
        image = cv2.imread(str(args.dataset / 'images' / name))
        if image is None:
            raise ValueError(f'Cannot read {name}')
        height, width = image.shape[:2]

        # read YOLO prompts and the corresponding Label Studio rectangles
        prompts = list(pixel_boxes(args.proposals / 'yolo' / Path(name).with_suffix('.txt'), width, height))
        predictions = task.get('predictions', [])
        results = predictions[0]['result'] if predictions else []

        # reject mismatched exports before applying a mask to the wrong object
        if len(predictions) > 1 or len(prompts) != len(results) or 'annotations' in task:
            raise ValueError(f'Expected matching unreviewed predictions for {name}')
        if any(not check_prompt(box, result, width, height) for box, result in zip(prompts, results)):
            raise ValueError(f'YOLO and Label Studio prompts differ for {name}')
        if predictions:
            predictions[0]['model_version'] += f'+{args.model.stem}-{digest[:12]}'

        # collect individual mask decisions and summarize them per image
        entries = segment_frame(model, image, name, prompts, results, args)
        details.extend(entries)
        flag = '+'.join(sorted({entry[-1] for entry in entries})) or 'no_prompt'
        rows.append(dict(image=name, split=splits[name], width=width, height=height, n_boxes=len(prompts), flag=flag))

    # save updated rectangle proposals and the image-level review queue
    (args.output / 'labelstudio_predictions.json').write_text(json.dumps(tasks, indent=2))
    with (args.output / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # map each prompt to its candidate mask and acceptance decision
    with (args.output / 'masks.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['image', 'prompt_index', 'mask', 'sam_quality', 'decision'])
        writer.writerows(details)
    print(f'Exported {len(tasks)} review tasks and processed {len(details)} prompts')
    if args.evaluate_val:
        evaluate(rows, args.dataset, args.proposals, args.output)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('proposals', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT / 'pretrained_models/mobile_sam.pt')
    parser.add_argument('--min-quality', type=float, default=0.75)
    parser.add_argument('--min-iou', type=float, default=0.5)
    parser.add_argument('--evaluate-val', action='store_true', help='Compare against reviewed single-instance validation labels')
    args = parser.parse_args()
    if not 0 <= args.min_quality <= 1 or not 0 <= args.min_iou <= 1:
        parser.error('Thresholds must be in [0, 1]')
    segment(args)
