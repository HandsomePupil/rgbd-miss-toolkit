"""Regression cases for VOT-LT scoring of the existing trajectory format."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from math import inf
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rgbd_miss.__main__ import main
from rgbd_miss.datasets import DiskSequence, _image_size
from rgbd_miss.metrics import _vot_overlap, _vot_thresholds, score_results
from rgbd_miss.results import save_trajectory


class Inventory:
    protocol = 'v5'
    sha256 = 'fixture'
    sequence_ids = ('sequence',)

    def __init__(self, dataset):
        self.dataset = dataset + '_Miss'

    def assert_frame_count(self, sid, length):
        if length != 4:
            raise ValueError(sid)


class VotScoringTests(unittest.TestCase):
    def test_locked_v5_releases(self):
        folder = Path(__file__).resolve().parents[1] / 'rgbd_miss/data'
        for dataset, expected in (
            ('DepthTrack', 'ebab074345497c0052629b8cab34735db374dc0c20eacbc7bd271d7fce341e08'),
            ('RGBD1K', 'e8c196104e552bba6e39c7c5883f4e7146094a65516a4c3524ba5db7d0ae7347'),
        ):
            payload = (folder / (dataset + '_Miss_v5') / 'manifest.json').read_bytes()
            self.assertEqual(sha256(payload).hexdigest(), expected)

    def test_rank_sampling_and_constant_confidence(self):
        self.assertEqual(_vot_thresholds([0., .8, .8, .25]), (inf, .8, .8, .25, 0., -inf))
        self.assertEqual(_vot_thresholds([1.] * 1000), (inf,) + (1.,) * 98 + (-inf,))
        thresholds = _vot_thresholds(range(196))
        self.assertEqual(len(thresholds), 100)
        self.assertEqual(thresholds[:4], (inf, 193, 191, 189))
        self.assertEqual(thresholds[-4:], (5, 3, 1, -inf))

    def test_float32_rounding_and_bounded_raster(self):
        self.assertEqual(_vot_overlap((-.5, 0, 4.50000001, 4), (0, 0, 4, 4), None), 1.)
        self.assertEqual(_vot_overlap((-4, -1, 8, 8), (0, 0, 6, 8), (4, 4)), 1.)
        self.assertEqual(_vot_overlap((-1, 0, 4, 3), (0, 0, 3, 3), None), .75)
        self.assertEqual(_vot_overlap((5, 5, 3, 3), (0, 0, 3, 3), (4, 4)), 0.)
        self.assertEqual(_vot_overlap((2, 3, 1, 6), (2, 3, 1, 6), (10, 10)), 0.)

    def test_jpeg_bounds_and_missing_headers(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frame.jpg'
            self.assertIsNone(_image_size(path))
            path.write_bytes(b'\xff\xd8\xff\xe0\x00\x04ab\xff\xc2\x00\x0b\x08' + pack('>HH', 480, 640))
            self.assertEqual(_image_size(path), (640, 480))
            path.write_bytes(b'\xff\xd8\xff\xe0\x00')
            self.assertIsNone(_image_size(path))

    def _run_cli(self, root, dataset, annotation, flags=(), bounds=True):
        manifest = Inventory(dataset)
        folder = root / 'sequence'
        folder.mkdir()
        (folder / annotation).write_text('0,0,4,4\nnan,nan,nan,nan\n0,0,0,0\n0,0,4,4\n')
        (folder / 'presence.csv').write_text('1\n-1\n0\n1\n')
        if bounds:
            (folder / 'depth').mkdir()
            (folder / 'depth/00000001.png').write_bytes(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + pack('>II', 4, 4))
        frames = [dict(frame_index=index, availability=[1, 1], confidence=1. if index else None,
                       target_bbox=[0, 0, 4, 4] if not index else [-1, 0, 5, 4]) for index in range(4)]
        save_trajectory(root, dict(protocol='v5', sequence_id='sequence', dataset=manifest.dataset,
                                   tracker_id='constant', manifest_sha256=manifest.sha256, complete_control=True,
                                   availability_order=['rgb', 'depth'], frames=frames))
        output = StringIO()
        with patch('rgbd_miss.__main__.load_release', return_value=manifest), redirect_stdout(output):
            main(['score', '--dataset', dataset.lower(), '--root', str(root), '--results', str(root),
                  '--condition', 'complete', *flags])
        return json.loads(output.getvalue())

    def test_default_counts_nonboxes_as_absent_and_initialization_in_recall(self):
        for dataset, annotation in [('DepthTrack', 'groundtruth.txt'), ('RGBD1K', 'groundtruth_rect.txt'),
                                    ('RGBD1K', 'groundtruth.txt')]:
            with self.subTest(dataset=dataset, annotation=annotation), TemporaryDirectory() as tmp:
                result = self._run_cli(Path(tmp), dataset, annotation)
                self.assertEqual(result['evaluator'], 'vot-lt')
                self.assertTrue(result['official_parity'])
                self.assertEqual(result['label_counts'], dict(visible=1, absent=2, unknown=0, initialization=1))
                self.assertEqual(result['overall']['precision'], 1/3)
                self.assertEqual(result['overall']['recall'], .5)
                self.assertAlmostEqual(result['overall']['f_score'], .4)
                self.assertEqual(result['overall']['threshold'], 1.)

    def test_explicit_presence_overrides_absence(self):
        with TemporaryDirectory() as tmp:
            result = self._run_cli(Path(tmp), 'DepthTrack', 'groundtruth.txt',
                                   ['--evaluator', 'vot-lt', '--presence-file', 'presence.csv'])
            self.assertFalse(result['official_parity'])
            self.assertEqual(result['label_counts']['unknown'], 1)
            self.assertEqual(result['overall']['precision'], .5)
            self.assertEqual(result['overall']['recall'], .5)

    def test_legacy_ignores_invalid_boxes_and_uses_continuous_iou(self):
        with TemporaryDirectory() as tmp:
            result = self._run_cli(Path(tmp), 'RGBD1K', 'groundtruth_rect.txt', ['--evaluator', 'diagnostic-v1'])
            self.assertEqual(result['evaluator'], 'diagnostic-v1')
            self.assertFalse(result['official_parity'])
            self.assertEqual(result['label_counts']['unknown'], 2)
            self.assertEqual(result['overall']['threshold'], 0.)
            self.assertAlmostEqual(result['overall']['f_score'], .8)
            record = DiskSequence.open(tmp, 'rgbd1k', 'sequence', split='test')
            self.assertEqual(record.presence, (1, -1, -1, 1))

    def test_unbounded_fallback_is_disclosed(self):
        with TemporaryDirectory() as tmp:
            result = self._run_cli(Path(tmp), 'DepthTrack', 'groundtruth.txt', bounds=False)
            self.assertFalse(result['official_parity'])
            self.assertEqual(result['conventions']['unbounded_sequences'], ['sequence'])
            self.assertAlmostEqual(result['overall']['recall'], .4)

    def test_unknown_evaluator_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown evaluator'):
            score_results(None, None, None, evaluator='other')

    def test_shared_threshold_and_equal_sequence_weights(self):
        manifest = Inventory('DepthTrack')
        target = (0, 0, 6, 6)
        miss = (8, 8, 6, 6)
        record = SimpleNamespace(frame_count=4, boxes=[target] * 4, presence=[1] * 4)

        def trajectory(scores, boxes):
            rows = [dict(target_bbox=box, availability=[1, 1], confidence=score)
                    for box, score in zip([target, *boxes], [None, *scores])]
            return dict(tracker_id='test', frames=rows)

        saved = [('first', trajectory([.9, .8, .7], [target, miss, miss])),
                 ('second', trajectory([.6, .5, .4], [target, target, target]))]
        with patch('rgbd_miss.metrics.iter_results', return_value=saved):
            result = score_results(manifest, '.', lambda sid: record, complete=True)
        self.assertEqual(result['conventions']['threshold_count'], 10)
        self.assertEqual(result['overall']['threshold'], .4)
        self.assertAlmostEqual(result['overall']['precision'], 2/3)
        self.assertAlmostEqual(result['overall']['recall'], .5)
        self.assertAlmostEqual(result['overall']['f_score'], 4/7)

    def test_empty_predictions_are_json_safe(self):
        manifest = Inventory('DepthTrack')
        target = (0, 0, 6, 6)
        record = SimpleNamespace(frame_count=4, boxes=[target] * 4, presence=[1] * 4)
        rows = [dict(target_bbox=target if index == 0 else None, confidence=None, availability=[1, 1])
                for index in range(4)]
        with patch('rgbd_miss.metrics.iter_results', return_value=[('sequence', dict(tracker_id='test', frames=rows))]):
            result = score_results(manifest, '.', lambda sid: record, complete=True)
        self.assertEqual(result['overall']['f_score'], 0.)
        self.assertEqual(result['overall']['threshold_endpoint'], '+inf')
        json.dumps(result, allow_nan=False)
