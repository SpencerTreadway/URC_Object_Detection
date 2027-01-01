"""Regression checks for Label Studio conversion and recording isolation."""

import json
import tempfile
import unittest
from pathlib import Path

from object_detection_train import prepare_dataset
from scripts.import_annotations import import_reviews

class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.export = self.root / 'reviews.json'
        self.manifest = self.root / 'recordings.csv'
        self.output = self.root / 'prepared'
        (self.root / 'images').mkdir()

        # The validation set includes both a target and a confirmed background frame.
        rows = ['image,recording,split,kind']
        self.tasks = []
        box = dict(
            type='rectanglelabels',
            value=dict(rectanglelabels=['Tool'], x=10, y=20, width=40, height=20),
        )

        # stage a positive frame in each split and a reviewed negative in validation
        for name, split, kind in [
            ('a', 'train', 'positive'),
            ('b', 'val', 'positive'),
            ('c', 'val', 'negative'),
        ]:
            (self.root / 'images' / f'{name}.png').touch()
            rows.append(f'{name}.png,{name},{split},{kind}')
            review = dict(result=[box] if kind == 'positive' else [])
            self.tasks.append(dict(data=dict(image=f'/data/local-files/?d=images/{name}.png'), annotations=[review]))

        self.manifest.write_text('\n'.join(rows))
        self.export.write_text(json.dumps(self.tasks))

    def test_explicit_split_and_background(self):
        import_reviews(self.root, self.export, 'Tool')
        prepare_dataset(self.root, self.output, 0.2, 42, False)

        # The explicit plan holds out two of three frames despite the 20% target.
        self.assertEqual({p.name for p in (self.output / 'val/images').iterdir()}, {'b.png', 'c.png'})
        self.assertEqual((self.output / 'val/labels/c.txt').read_text(), '')

        # The rectangle starts at (10%, 20%) and its center is (30%, 30%).
        box = (self.output / 'train/labels/a.txt').read_text()
        self.assertEqual(list(map(float, box.split())), [0, 0.3, 0.3, 0.4, 0.2])

    def test_unreviewed_is_not_background(self):
        # remove the submitted review to distinguish an unfinished task from background
        self.tasks[-1]['annotations'] = []
        self.export.write_text(json.dumps(self.tasks))

        with self.assertRaisesRegex(ValueError, 'submitted review'):
            import_reviews(self.root, self.export, 'Tool')
        self.assertFalse((self.root / 'labels').exists())

    def test_reject_split_recording(self):
        import_reviews(self.root, self.export, 'Tool')
        self.manifest.write_text(self.manifest.read_text().replace('b.png,b,val', 'b.png,a,val'))

        # reject a recording assigned to both partitions before preparing any images
        with self.assertRaisesRegex(ValueError, 'conflicting split'):
            prepare_dataset(self.root, self.output, 0.2, 42, False)
