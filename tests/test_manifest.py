'''Verify source recovery and leakage checks without requiring the hammer recordings.'''

import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from object_detection_train import prepare_dataset
from scripts.build_manifest import build, check_splits, index_sources, match_exports, validate_labels, write_manifest

class ManifestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = self.root / 'plan.csv'
        self.output = self.root / 'experiments'
        (self.root / 'images').mkdir()
        (self.root / 'labels').mkdir()
        (self.root / 'classes.txt').write_text('Hammer\n')

        # reverse the plan order and give each exported image a different name
        self.plan.write_text('recording,recording_id,split\ns01.db3,b,train\ns00.db3,a,val\n')
        (self.root / 'recordings.csv').write_text('image,recording,split\nx.png,a,val\ny.png,b,train\n')
        for index, (folder, name) in enumerate([('a', 'x'), ('b', 'y')]):
            source = self.root / folder
            source.mkdir()
            info = {'source_recording': f's0{index}.db3'}
            (source / 'intrinsics.json').write_text(json.dumps(info))
            (source / 'manifest.csv').write_text(
                'index,color_timestamp_ns,color_message_id,rgb_file\n'
                '7,123456789123456789,20,original.png\n'
            )

            # the same pixels must match even when PNG compression changes
            pixels = np.full((8, 10, 3), index, np.uint8)
            cv2.imwrite(str(source / 'original.png'), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            cv2.imwrite(str(self.root / 'images' / f'{name}.png'), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            (self.root / 'labels' / f'{name}.txt').write_text('0 0.5 0.5 1 1\n' if index else '')

    def test_reciprocal_holdouts(self):
        build(self.root, self.plan, self.root, self.output)
        a = self.output / 'A/manifest.csv'
        b = self.output / 'B/manifest.csv'
        with a.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([r['split'] for r in rows], ['train', 'val'])
        self.assertEqual(rows[0]['timestamp'], '123456789123456789')
        self.assertEqual(rows[0]['frame_index'], '7')
        self.assertTrue((self.output / 'B/prepared/val/images/x.png').is_file())

        # input enumeration order cannot change the serialized manifest
        copy = self.root / 'reversed.csv'
        write_manifest(rows[::-1], copy)
        self.assertEqual(a.read_bytes(), copy.read_bytes())
        with self.assertRaises(FileExistsError):
            prepare_dataset(self.root, a.parent / 'prepared', 0.2, 42, False, manifest_path=b)

        # reject edits that put one session or digest on both sides of the holdout
        for key in ('session', 'recording_id', 'image_sha256'):
            bad = [dict(row) for row in rows]
            bad[1][key] = bad[0][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'conflicting split'):
                check_splits(bad)

    def test_cache_and_changed_pixels(self):
        build(self.root, self.plan, self.root, self.output)
        folder = self.output / 'A'
        manifest = folder / 'manifest.csv'
        prepared = folder / 'prepared'

        # the same manifest must reuse its own unchanged layout
        self.assertEqual(prepare_dataset(self.root, prepared, 0.2, 42, False, manifest_path=manifest), prepared / 'data.yaml')
        (prepared / 'data.yaml').write_text('train: unrelated/images')
        with self.assertRaisesRegex(FileExistsError, 'Stale dataset configuration'):
            prepare_dataset(self.root, prepared, 0.2, 42, False, manifest_path=manifest)

        # modifying pixels under an existing filename invalidates the recorded digest
        cv2.imwrite(str(self.root / 'images/x.png'), np.full((8, 10, 3), 10, np.uint8))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            prepare_dataset(self.root, prepared, 0.2, 42, False, manifest_path=manifest)

    def test_unreviewed_background_is_rejected(self):
        # a syntactically valid blank label alone does not establish a submitted review
        task = dict(data=dict(image='images/x.png'), annotations=[])
        (self.root / 'reviewed.json').write_text(json.dumps([task]))
        with self.assertRaisesRegex(ValueError, 'submitted review'):
            build(self.root, self.plan, self.root, self.output)

    def test_reserved_recording(self):
        # add an independent third recording with a reviewed background frame
        with self.plan.open('a') as file:
            file.write('s02_outdoors.db3,c,test\n')
        with (self.root / 'recordings.csv').open('a') as file:
            file.write('z.png,c,test\n')
        source = self.root / 'c'
        source.mkdir()
        (source / 'intrinsics.json').write_text(json.dumps({'source_recording': 's02_outdoors.db3'}))
        (source / 'manifest.csv').write_bytes((self.root / 'a/manifest.csv').read_bytes())
        cv2.imwrite(str(source / 'original.png'), np.full((8, 10, 3), 80, np.uint8))
        (self.root / 'images/z.png').write_bytes((source / 'original.png').read_bytes())
        (self.root / 'labels/z.txt').touch()

        # the trainer can expose test images only under the separate test key
        build(self.root, self.plan, self.root, self.output)
        folder = self.output / 'planned'
        prepared = folder / 'prepared'
        self.assertIn('test: test/images', (prepared / 'data.yaml').read_text())
        self.assertTrue((prepared / 'test/images/z.png').exists())
        for split in ('train', 'val'):
            self.assertFalse((prepared / split / 'images/z.png').exists())

        # an edited manifest cannot mix environments or move a reserved frame into training
        with (folder / 'manifest.csv').open() as file:
            rows = list(csv.DictReader(file))
        rows[0]['environment'] = 'outdoors'
        with self.assertRaisesRegex(ValueError, 'Test environment'):
            check_splits(rows)
        rows[-1]['split'] = 'train'
        changed = self.root / 'edited.csv'
        write_manifest(rows, changed)
        with self.assertRaisesRegex(ValueError, 'reserved test'):
            prepare_dataset(self.root, prepared, 0.2, 42, False, manifest_path=changed)

    def test_nonunique_matches(self):
        sources = index_sources(self.plan, self.root)
        with self.assertRaisesRegex(ValueError, 'found 0'):
            match_exports(self.root, {})
        for candidates in sources.values():
            candidates.append(candidates[0].copy())
        with self.assertRaisesRegex(ValueError, 'found 2'):
            match_exports(self.root, sources)

    def test_repeated_export(self):
        images = self.root / 'images'
        (images / 'y.png').write_bytes((images / 'x.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'reused source'):
            match_exports(self.root, index_sources(self.plan, self.root))

    def test_invalid_annotations(self):
        label = self.root / 'labels/x.txt'
        self.assertEqual(validate_labels(label, 1), [])
        label.write_text('0 nan 0 1 1\n0 0.9 0.5 0.4 0.5\n1 0.5 0.5 1 1\n0 0 0 -1 1\n0 1\n')
        (self.root / 'labels/orphan.txt').touch()
        self.assertEqual(len(validate_labels(label, 1)), 5)
        self.assertTrue(validate_labels(self.root / 'missing.txt', 1))
        with self.assertRaisesRegex(ValueError, '6 annotation errors'):
            build(self.root, self.plan, self.root, self.output)
        self.assertFalse((self.output / 'A').exists())
        self.assertIn('orphan annotation', (self.output / 'annotation_errors.csv').read_text())
