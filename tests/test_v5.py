"""First-frame-full protocol boundaries, compatibility and causal reads."""
import copy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rgbd_miss.availability import AvailabilityManifest, load_release, validate_design, verify_release
from rgbd_miss.evaluation import run_sequence
from rgbd_miss.protocol import PATTERNS, RATES, directions, encode, generate_mask, make_manifest, summarize_mask
from rgbd_miss.results import save_trajectory
from rgbd_miss.training import TrainingSource, draw_replay, sample_replay, select_times
from rgbd_miss.train_loop import train_epoch
from rgbd_miss.validation import validation_sweep


class FirstFrameFull(unittest.TestCase):
    def test_every_release_frame_and_old_release(self):
        for dataset, missing in [('depthtrack', 44351), ('rgbd1k', 68620)]:
            report = verify_release(dataset)
            self.assertEqual(report['missing_frames'], missing)
            self.assertEqual(report['first_states'], {'complete': 50})
            old = load_release(dataset, protocol='v4')
            current = load_release(dataset)
            self.assertEqual(current.seed, 42)
            self.assertEqual(current.sequence_ids, old.sequence_ids)
            for sid in current.sequence_ids:
                self.assertEqual(current.condition(sid), old.condition(sid))
                self.assertEqual(current.frame_count(sid), old.frame_count(sid))
                self.assertEqual(current._rows[sid]['design']['initial_missing_modality'],
                                 old._rows[sid]['design']['initial_missing_modality'])

    def test_locked_directions_survive_a_new_timeline_seed(self):
        rows = [dict(sequence_id='x', frame_count=21)]
        assignment = {'x': ('continuous', 60)}
        generated = directions(assignment, 42, 'test', 'test')
        locked = {'x': 1-generated['x']}
        manifest = make_manifest(rows, assignment, 42, 'test', 'test', {}, initial_directions=locked)
        row = manifest['sequences'][0]
        self.assertEqual(row['design']['initial_missing_modality'], 'rgb' if locked['x'] == 0 else 'depth')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'locked.json'
            path.write_bytes(encode(manifest))
            loaded = AvailabilityManifest(path)
            loaded.verify_source_replay(rows, assignment, 42, initial_directions=locked)
            with self.assertRaisesRegex(ValueError, 'source replay differs'):
                loaded.verify_source_replay(rows, assignment, 42)
        for invalid in ({}, {'x': 0, 'y': 1}, {'x': True}, {'x': 'rgb'}, {'x': 2}):
            with self.subTest(initial_directions=invalid), self.assertRaisesRegex(ValueError, 'Initial directions'):
                make_manifest(rows, assignment, 42, 'test', 'test', {}, initial_directions=invalid)

    def test_generation_offsets_and_short_rejection(self):
        for length in [0, 1, 2, 3, 4, 5, 8, 21, 101]:
            for pattern in PATTERNS:
                for rate in RATES:
                    with self.subTest(length=length, pattern=pattern, rate=rate):
                        budget = max(0, length-1) * rate // 100
                        structured = budget // 2 if pattern.endswith('_random') else budget
                        valid = length > 1 and budget > 0
                        valid &= pattern == 'random' or structured > 0
                        valid &= not pattern.startswith('alternating') or structured >= 2
                        args = (pattern, rate, 42, 'test', 'test', 'example', 1)
                        if not valid:
                            with self.assertRaisesRegex(ValueError, '[Ss]hort'):
                                generate_mask(length, *args)
                            continue
                        mask, design = generate_mask(length, *args)
                        tail, before = generate_mask(length-1, *args, protocol='v4')
                        self.assertEqual(mask, [[1, 1]] + tail)
                        self.assertEqual(mask, generate_mask(length, *args)[0])
                        self.assertEqual(design['random_timestamps'], [i+1 for i in before['random_timestamps']])
                        interval = before['structured_interval']
                        self.assertEqual(design['structured_interval'], [i+1 for i in interval] if interval else None)
                        row = dict(sequence_id='x', availability=mask, pattern=pattern,
                                   rate_percent=rate, design=design)
                        validate_design(row)
                        stats = summarize_mask(mask, rate)
                        self.assertEqual(stats['missing_frames'], budget)
                        self.assertEqual(stats['prediction_frame_rate'], budget/(length-1))
                        self.assertEqual(stats['full_timeline_realized_rate'], budget/length)

    def test_no_additional_complete_prefix(self):
        for pattern in PATTERNS:
            self.assertTrue(any(generate_mask(21, pattern, 60, seed, 'test', 'test', 'x', 0)[0][1]
                                != [1, 1] for seed in range(200)))

    def test_corrupt_initialization_is_rejected_without_repair(self):
        manifest = load_release('depthtrack')
        obj = json.loads(manifest.path.read_bytes())
        row = obj['sequences'][0]
        first_missing = next(i for i, bits in enumerate(row['availability']) if bits != [1, 1])
        row['availability'][0], row['availability'][first_missing] = row['availability'][first_missing], [1, 1]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'corrupt.json'
            payload = encode(obj)
            path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, 'initialization'):
                AvailabilityManifest(path)
            self.assertEqual(path.read_bytes(), payload)

    def test_native_initialization_fails_before_sensor_reads(self):
        manifest = load_release('depthtrack')
        sid = manifest.sequence_ids[0]
        count = manifest.frame_count(sid)
        events = []
        record = SimpleNamespace(frame_count=count, init_box=(0, 0, 2, 2),
                                 native=[(1, 0)] + [(1, 1)]*(count-1),
                                 read_rgb=lambda i: events.append(i), read_x=lambda i: events.append(i))
        for complete in (False, True):
            with self.assertRaisesRegex(ValueError, '/0:'):
                run_sequence(manifest, sid, record, lambda: None, complete=complete, tracker_id='test')
        self.assertFalse(events)
        for length in (1, 40):
            with self.assertRaisesRegex(ValueError, '/0:'):
                sample_replay(length, seed=42, dataset='test', sequence_id='x', epoch=0, sample_index=0,
                              native=[(1, 0)] + [(1, 1)]*(length-1))

    def test_subsamples_never_relabel_hidden_template_frames(self):
        seq = SimpleNamespace(id='x', frame_count=60, presence=(1,)*60, native=None)
        source = TrainingSource('test', [seq])
        skipped = 0
        for index in range(300):
            ledger = sample_replay(60, seed=42, dataset='test', sequence_id='x', epoch=2, sample_index=index)
            original = copy.deepcopy(ledger.states)
            replay = draw_replay([source], seed=42, epoch=2, index=index)
            if replay is None:
                skipped += 1
                continue
            self.assertEqual(replay.availability[0], (1, 1))
            self.assertEqual(replay.availability, ledger.at(replay.indices))
            hidden = next(i for i, bits in enumerate(ledger.states) if bits != (1, 1))
            self.assertEqual(ledger.at([hidden, hidden]), (original[hidden],)*2)
            self.assertEqual(ledger.states, original)
        with self.assertRaisesRegex(ValueError, 'existing complete'):
            select_times([(1, 1), (1, 0)], [1], 1, random.Random(42))

    def test_native_arrays_do_not_require_boolean_conversion(self):
        class NativeArray(list):
            def __bool__(self):
                raise ValueError('Boolean value of an array is ambiguous')

        native = NativeArray([(1, 1)] * 60)
        ledger = sample_replay(60, seed=42, dataset='test', sequence_id='x', epoch=2,
                               sample_index=0, native=native)
        self.assertEqual(ledger.states[0], (1, 1))
        seq = SimpleNamespace(id='x', frame_count=60, presence=(1,)*60, native=native)
        replay = draw_replay([TrainingSource('test', [seq])], seed=42, epoch=2, index=0)
        self.assertIsNotNone(replay)

    def test_validation_prediction_denominator_and_original_coordinates(self):
        for pattern in PATTERNS:
            for rate, codes, interval in validation_sweep(21, pattern, 42, 'test', 'x', 1):
                self.assertEqual(codes[0], 'B')
                self.assertEqual(len(codes), 21)
                budget = 20*rate//100
                self.assertEqual(len(codes)-codes.count('B'), budget)
                if pattern != 'random':
                    start, end = interval
                    self.assertGreaterEqual(start, 1)
                    self.assertEqual(end-start, budget//2 if pattern.endswith('_random') else budget)
                    self.assertNotIn('B', codes[start:end])

    def test_versioned_outputs_cannot_overwrite_legacy_results(self):
        common = dict(dataset='DepthTrack_Miss', sequence_id='example', complete_control=False, frames=[])
        with TemporaryDirectory() as tmp:
            old = save_trajectory(tmp, common)
            new = save_trajectory(tmp, dict(common, protocol='v5'))
            self.assertEqual(old.relative_to(tmp).as_posix(), 'DepthTrack_Miss/missing/example.json')
            self.assertEqual(new.relative_to(tmp).as_posix(), 'v5/DepthTrack_Miss/missing/example.json')

    def test_short_opportunities_are_counted(self):
        seq = SimpleNamespace(id='x', frame_count=2, presence=(1, 1), native=None)
        counts = {}
        updates = train_epoch([TrainingSource('test', [seq])], None, seed=42, epoch=0,
                              opportunities=range(9), statistics=counts)
        self.assertEqual(updates, 0)
        self.assertEqual(counts['opportunities'], 9)
        self.assertEqual(counts['skipped_replays'], 9)
