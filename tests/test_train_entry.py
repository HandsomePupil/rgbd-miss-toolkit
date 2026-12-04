from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from uuid import uuid4

from rgbd_miss.__main__ import main
from rgbd_miss.training import TrainingSource, draw_replay, sample_replay


class TrainingEntryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.gettempdir()) / ('rgbx-train-' + uuid4().hex)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        datasets = {}
        for ds in ('depthtrack', 'rgbd1k'):
            self.sequence(ds, 'training-seq', 32)
            datasets[ds] = dict(train_root=ds)
            for split in ('train', 'validation'):
                name = ds + '-' + split + '.txt'
                (self.root / name).write_text('training-seq' if split == 'train' else 'held-out-seq')
                datasets[ds][split + '_list'] = name
        self.config = self.root / 'data.json'
        self.config.write_text(json.dumps(dict(datasets=datasets)))

    def sequence(self, dataset, sid, length):
        folder = self.root / dataset / sid
        for channel, suffix in (('color', 'jpg'), ('depth', 'png')):
            (folder / channel).mkdir(parents=True)
            for i in range(1, length + 1):
                (folder / channel / f'{i:08d}.{suffix}').write_bytes(b'sensor fixture')
        gt = 'groundtruth.txt' if dataset == 'depthtrack' else 'groundtruth_rect.txt'
        (folder / gt).write_text('2,3,4,5\n' * length)

    def train(self, dest, *extra):
        with redirect_stdout(io.StringIO()) as stream:
            main(['train', '--config', str(self.config), '--trainer', 'examples.causal_training:make_trainer',
                  '--epochs', '2', '--replays-per-epoch', '8', '--output', str(dest), *extra])
        return json.loads(stream.getvalue())

    def test_cli_optimizes_and_evaluation_loads_weights(self):
        checkpoint = self.root / 'model.json'
        report = self.train(checkpoint)
        self.assertEqual(report['seed'], 42)
        self.assertEqual(report['optimizer_calls_per_epoch'], [8, 8])
        weights = json.loads(checkpoint.read_bytes())
        self.assertTrue(all(0.5 < v <= 1 for v in weights.values()))
        warm = self.root / 'warm.json'
        self.train(warm, '--checkpoint', str(checkpoint), '--stage', 'B_D')
        updated = json.loads(warm.read_bytes())
        self.assertGreater(updated['10'], weights['10'])
        for unchanged in ('01', '11'):
            self.assertEqual(updated[unchanged], weights[unchanged])
        with self.assertRaises(FileExistsError):
            self.train(warm)

        sid = 'pigeon04_wild'
        self.sequence('depthtrack', sid, 143)
        with redirect_stdout(io.StringIO()):
            main(['run', '--dataset', 'depthtrack', '--root', str(self.root / 'depthtrack'),
                  '--sequence', sid, '--tracker', 'examples.causal_training:make_tracker',
                  '--tracker-id', 'trained-fixture', '--checkpoint', str(warm), '--condition', 'missing',
                  '--results', str(self.root / 'out')])
        output = self.root / 'out' / 'v5' / 'DepthTrack_Miss' / 'missing' / (sid + '.json')
        for frame in json.loads(output.read_bytes())['frames'][1:]:
            self.assertEqual(frame['confidence'], updated[''.join(map(str, frame['availability']))])

    def test_empty_supervision_has_no_published_checkpoint(self):
        output = self.root / 'empty.json'
        with self.assertRaisesRegex(ValueError, 'No replay'):
            self.train(output, '--steps', '32')
        self.assertFalse(output.exists())

    def test_custom_loader_integer_indices_and_optional_native_metadata(self):
        class Index:
            def __init__(self, n):
                self.n = n

            def __index__(self):
                return self.n

        seq = SimpleNamespace(id='s', frame_count=32, presence=[1] * 32)
        q = draw_replay([TrainingSource('custom', [seq])], seed=42, epoch=0, index=2)
        ledger = sample_replay(Index(32), dataset='custom', sequence_id='s', seed=Index(42),
                               epoch=Index(0), sample_index=Index(2))
        self.assertEqual(ledger.at(Index(i) for i in q.indices), q.availability)
        for invalid in (-1, 1.0, True):
            with self.assertRaises(IndexError):
                ledger.at([invalid])
