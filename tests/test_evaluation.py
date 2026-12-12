"""Public API contracts for causal reads, confidence, metrics and VOT export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

from rgbd_miss.evaluation import Prediction, read_observation, run_sequence
from rgbd_miss.metrics import score_results
from rgbd_miss.results import export_vot, save_trajectory


BOX = (0, 0, 8, 6)


class Manifest:
    dataset, sha256 = 'DepthTrack_Miss', 'digest-for-fixture'
    states = {'a': ((0, 1), (1, 0), (0, 1), (1, 1), (1, 0)),
              'b': ((1, 1), (1, 0))}
    sequence_ids = tuple(states)

    def frame(self, sid, i):
        return SimpleNamespace(availability=self.states[sid][i])

    def assert_frame_count(self, sid, count):
        if count != len(self.states[sid]):
            raise ValueError('Length differs')

    def condition(self, sid):
        return 'random', 60 if sid == 'a' else 30


class ExampleTracker:
    def initialize(self, obs, init_box):
        self.box = init_box

    def track(self, obs):
        if obs.frame_index == 4:
            return Prediction(None, None)
        return Prediction(self.box, 0.8)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = Manifest()
        self.events = []
        self.get_rgb = lambda i: self.events.append(('rgb', i)) or 'rgb value'
        self.get_x = lambda i: self.events.append(('x', i)) or 'depth value'
        self.records = {
            'a': SimpleNamespace(frame_count=5, init_box=BOX, boxes=[BOX, BOX, None, None, BOX],
                                 presence=[1, 1, 0, -1, 1], read_rgb=self.get_rgb, read_x=self.get_x),
            'b': SimpleNamespace(frame_count=2, init_box=BOX, boxes=[BOX, BOX], presence=[1, 1],
                                 read_rgb=self.get_rgb, read_x=self.get_x)}

    def run_one(self, sid, complete=False, tracker_id='tracker-v1'):
        return run_sequence(self.manifest, sid, self.records[sid], ExampleTracker,
                            complete=complete, tracker_id=tracker_id)

    def test_observation_fields_and_reads(self):
        obs = read_observation(33, (0, 1), self.get_rgb, self.get_x)
        self.assertIsNone(obs.rgb)
        self.assertEqual(vars(obs), dict(frame_index=33, availability=(0, 1), rgb=None, x='depth value'))
        self.assertEqual(self.events, [('x', 33)])
        with self.assertRaises(ValueError):
            read_observation(1, (0, 0), self.get_rgb, self.get_x)
        self.events.clear()
        tr = self.run_one('a')
        self.assertEqual(self.events, [('x', 0), ('rgb', 1), ('x', 2), ('rgb', 3), ('x', 3), ('rgb', 4)])
        self.assertEqual(tr['frames'][0]['target_bbox'], list(BOX))
        self.assertIsNone(tr['frames'][0]['confidence'])
        self.assertEqual(tr['sampling']['full_timeline_rate'], 4/5)
        self.assertEqual(tr['sampling']['prediction_frame_rate'], 3/4)
        full = self.run_one('a', complete=True)
        self.assertTrue(all(r['availability'] == [1, 1] for r in full['frames']))
        self.assertEqual(len(self.events), 16)

    def test_late_native_conflict_precedes_first_read(self):
        self.records['a'].native = [(1, 1)] * 4 + [(0, 1)]
        with self.assertRaisesRegex(ValueError, 'a/4'):
            self.run_one('a')
        self.assertFalse(self.events)

    def test_predictor_reset_each_run(self):
        calls = []
        class Tracker(ExampleTracker):
            def initialize(self, obs, init_box):
                self.assert_new = not hasattr(self, 'box')
                calls.append((obs.availability, self.assert_new))
                super().initialize(obs, init_box)

        for complete in (False, True):
            run_sequence(self.manifest, 'a', self.records['a'], Tracker, complete=complete, tracker_id='v1')
        self.assertEqual(calls, [((0, 1), True), ((1, 1), True)])

    def test_score_and_vot(self):
        with TemporaryDirectory() as tmp:
            for sid in self.manifest.sequence_ids:
                tr = self.run_one(sid)
                target = save_trajectory(tmp, tr)
                self.assertEqual(json.loads(target.read_text()), tr)
                with self.assertRaises(FileExistsError):
                    save_trajectory(tmp, tr)
            result = score_results(self.manifest, tmp, self.records.__getitem__, evaluator='diagnostic-v1')
            self.assertEqual(result['protocol'], 'v4')
            self.assertEqual(result['missing_rate_denominator'], 'T')
            self.assertEqual(result['label_counts'], dict(visible=3, initialization=2, absent=1, unknown=1))
            self.assertEqual(result['overall']['precision'], 0.75)
            self.assertEqual(result['overall']['recall'], 0.75)
            self.assertEqual(result['overall']['threshold'], 0)
            self.assertEqual(result['direction_iou']['missing_depth']['mean_iou'], 0.75)
            self.assertEqual(result['pattern_rate']['random/30']['f_score'], 1.0)
            self.assertEqual(result['pattern_rate']['random/60']['f_score'], 0.5)
            dest = export_vot(self.manifest, tmp, Path(tmp) / 'vot')
            self.assertEqual((dest / 'a/a_001.txt').read_text().splitlines(),
                             ['1', '0.0,0.0,8.0,6.0', '0.0,0.0,8.0,6.0', '0.0,0.0,8.0,6.0', '0'])
            self.assertEqual((dest / 'a/a_001_confidence.value').read_text().splitlines(),
                             ['', '0.8', '0.8', '0.8', ''])
            with self.assertRaises(FileExistsError):
                export_vot(self.manifest, tmp, dest)

    def test_invalid_inventory_or_mixed_results(self):
        with TemporaryDirectory() as tmp:
            save_trajectory(tmp, self.run_one('a'))
            with self.assertRaisesRegex(ValueError, 'missing='):
                score_results(self.manifest, tmp, self.records.__getitem__)
            path = save_trajectory(tmp, self.run_one('b', tracker_id='other'))
            dest = Path(tmp) / 'vot'
            with self.assertRaisesRegex(ValueError, 'identifier'):
                export_vot(self.manifest, tmp, dest)
            self.assertFalse(dest.exists())
            broken = self.run_one('b')
            broken['frames'][1]['availability'] = [1, 1]
            path.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError, 'availability mismatch'):
                score_results(self.manifest, tmp, self.records.__getitem__)

    def test_checkpoint_digest_is_pinned_across_results(self):
        with TemporaryDirectory() as tmp:
            for sid in self.manifest.sequence_ids:
                tr = self.run_one(sid)
                tr['checkpoint_sha256'] = 'a' * 64
                path = save_trajectory(tmp, tr)
            report = score_results(self.manifest, tmp, self.records.__getitem__)
            self.assertEqual(report['checkpoint_sha256'], 'a' * 64)
            for wrong in ['different', 'b' * 64, None]:
                changed = dict(tr, checkpoint_sha256=wrong)
                if wrong is None:
                    del changed['checkpoint_sha256']
                path.write_text(json.dumps(changed))
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, 'checkpoint'):
                    score_results(self.manifest, tmp, self.records.__getitem__)

    def test_fixed_width_presence_labels_do_not_overflow_visible_count(self):
        # Data loaders often return int8 tensors or arrays. Exercise their scalar
        # addition behavior without adding a framework dependency to the test suite.
        class Int8(int):
            def __radd__(self, x):
                return (x + int(self) + 128) % 256 - 128

        manifest = Manifest()
        manifest.states = {'a': ((1, 1),) * 131}
        manifest.sequence_ids = ('a',)
        record = SimpleNamespace(frame_count=131, boxes=[BOX] * 131, presence=[Int8(1)] * 131)
        run = dict(tracker_id='scalar-test', frames=[
            dict(availability=[1, 1], target_bbox=BOX, confidence=0.8) for _ in range(131)])
        with patch('rgbd_miss.metrics.iter_results', return_value=[('a', run)]):
            report = score_results(manifest, '.', lambda sid: record, complete=True)
        self.assertEqual(report['label_counts']['visible'], 130)
        self.assertEqual(report['overall']['recall'], 130/131)

    def test_concurrent_saves_publish_once(self):
        tr = self.run_one('a')
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
            def attempt():
                try:
                    save_trajectory(tmp, tr)
                    return True
                except FileExistsError:
                    return False
            jobs = [pool.submit(attempt) for _ in range(8)]
            self.assertEqual(sum(f.result() for f in jobs), 1)
            paths = list(Path(tmp).rglob('*.json'))
            self.assertEqual(len(paths), 1)
            self.assertEqual(json.loads(paths[0].read_bytes()), tr)

    def test_bad_confidence_cannot_enter_a_benchmark_result(self):
        for box, score in [(BOX, 1.1), (BOX, float('nan')), (BOX, None), (None, 1.0), ((0, 0, -1, 1), 0.3)]:
            with self.subTest(box=box, score=score), self.assertRaises(ValueError):
                Prediction(box, score)
