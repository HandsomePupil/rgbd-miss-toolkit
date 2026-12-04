"""Run the public CLI and training example against temporary source-shaped folders."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from examples.causal_training import train_epoch
from rgbd_miss.__main__ import main
from rgbd_miss.datasets import DiskSequence


def write_sequence(root, sid, dataset, length):
    folder = root / sid
    for sensor, suffix in (('color', '.jpg'), ('depth', '.png')):
        (folder / sensor).mkdir(parents=True)
        for i in range(length):
            (folder / sensor / f'{i + 1:08d}{suffix}').write_bytes(f'{sensor} {i}'.encode())
    gt = 'groundtruth_rect.txt' if dataset == 'rgbd1k' else 'groundtruth.txt'
    (folder / gt).write_text('2,3,4,5\n' * length)
    return folder


class AdapterTest(unittest.TestCase):
    def test_disk_replay_into_third_party_training_loop(self):
        test = self

        class Trainer:
            updates = 0
            frames = 0

            def check(self, frame):
                for channel, payload, label in zip(frame.availability, (frame.rgb, frame.x), ('color', 'depth')):
                    expected = f'{label} {frame.frame_index}'.encode() if channel else None
                    test.assertEqual(payload, expected)
                self.frames += 1

            def initialize(self, frame, box):
                self.check(frame)
                test.assertEqual(box, (2., 3., 4., 5.))

            def predict(self, frame, context_only):
                self.check(frame)
                test.assertEqual(context_only, frame.availability == (1, 1))
                return 0.5

            def loss(self, output, presence, box):
                test.assertEqual(presence, 1)
                return (output - 1) ** 2

            def optimize(self, losses):
                test.assertTrue(all(loss > 0 for loss in losses))
                self.updates += 1

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'datasets': {}}
            for dataset, train_id in (('depthtrack', 'train1'), ('rgbd1k', 'Animal/bear10')):
                for split, sid in (('train', train_id), ('validation', 'heldout')):
                    write_sequence(root / dataset, sid, dataset, 35)
                    (root / f'{dataset}_{split}.txt').write_text(sid + '\n')
                config['datasets'][dataset] = dict(train_root=dataset, train_list=dataset+'_train.txt',
                                                   validation_list=dataset+'_validation.txt')
            path = root / 'local.json'
            path.write_text(json.dumps(config))
            trainer = Trainer()
            train_epoch(path, trainer, seed=42, epoch=0, opportunities=range(8), stage='B_D')
            self.assertEqual(trainer.frames, 72)
            self.assertGreater(trainer.updates, 0)
            with redirect_stdout(io.StringIO()):
                main(['validation-plan', '--config', str(path), '--output', str(root / 'heldout.json')])
            plan = json.loads((root / 'heldout.json').read_bytes())
            self.assertEqual(len(plan['datasets']['rgbd1k']['sequences']['heldout']), 16)

    def test_run_cli_pinned_missing_and_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_sequence(root, 'pigeon04_wild', 'depthtrack', 143)
            with redirect_stdout(io.StringIO()):
                main(['run', '--dataset', 'depthtrack', '--root', directory, '--results', str(root / 'out'),
                      '--sequence', 'pigeon04_wild', '--tracker', 'examples.hold_tracker:make_tracker',
                      '--tracker-id', 'hold-test-v1'])
            for mode in ('complete', 'missing'):
                path = root / 'out' / 'v5' / 'DepthTrack_Miss' / mode / 'pigeon04_wild.json'
                run = json.loads(path.read_bytes())
                self.assertEqual(len(run['frames']), 143)
                self.assertEqual(run['tracker_id'], 'hold-test-v1')
                self.assertEqual(run['sampling']['missing_frames'] > 0, mode == 'missing')

    def test_annotation_and_native_timeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = write_sequence(root, 'Animal/bear9', 'rgbd1k', 6)
            (folder / 'groundtruth_rect.txt').write_text('0,0,2,3\n\nNaN,NaN,NaN,NaN\n')
            (folder / 'native.csv').write_text('1,1\n1,0\n0,1\n1,1\n')
            seq = DiskSequence.open(root, 'rgbd1k', 'Animal/bear9', split='train', native_file='native.csv')
            seq.check_files()
            self.assertEqual(seq.presence, (1, -1, -1))
            class FirstIndex:
                def __index__(self):
                    return 0
            self.assertEqual(seq.read_rgb(FirstIndex()), b'color 0')
            for invalid in (-1, 3, True, 1.5):
                with self.assertRaises(IndexError):
                    seq.read_rgb(invalid)
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                seq.read_x(1)
            with self.assertRaises(ValueError):
                DiskSequence.open(root, 'rgbd1k', '../bear9', split='train')
