import random
import unittest
from types import SimpleNamespace

from rgbd_miss.protocol import PATTERNS, RATES, digest, encode
from rgbd_miss.training import TrainingSource, draw_replay, sample_replay, select_times
from rgbd_miss.validation import validation_plan


def sequence(sid, presence):
    return SimpleNamespace(id=sid, frame_count=len(presence), presence=presence, native=None)


class TrainingTests(unittest.TestCase):
    def test_replay_reference_and_eligibility(self):
        sources = []
        for name in ('depthtrack', 'rgbd1k'):
            seqs = [sequence(f'seq{j:02d}', tuple(1 if i % 11 else -1 for i in range(n)))
                    for j, n in enumerate((40, 603))]
            sources.append(TrainingSource(name, seqs))
        rows = []
        for stage in ('A', 'B_D', 'B_R', 'B_mix', 'C'):
            for i in range(60):
                q = draw_replay(sources, seed=42, epoch=2, index=i, steps=8, stage=stage)
                if q is None:
                    continue
                self.assertEqual(q.availability[0], (1, 1))
                ledger = sample_replay(sources[[s.name for s in sources].index(q.dataset)].sequences[q.sequence_index].frame_count,
                                       seed=42, dataset=q.dataset, sequence_id=f'seq{q.sequence_index:02d}',
                                       epoch=2, sample_index=i, stage=stage)
                self.assertEqual(q.availability, ledger.at(q.indices))
                rows.append((q.dataset, q.sequence_index, q.indices, q.availability, q.pattern,
                             q.rate, q.gap_fallbacks, q.requested_gap, q.opportunity_gap))
                self.assertEqual(q.indices, tuple(sorted(set(q.indices))))
                self.assertEqual(len(q.indices), 9)
                self.assertFalse(q.loss_eligible[0])
                for t, bits, loss in zip(q.indices[1:], q.availability[1:], q.loss_eligible[1:]):
                    self.assertEqual(loss, bool(t % 11 and (bits != (1, 1) or not stage.startswith('B_'))))
        self.assertTrue(rows)
        self.assertEqual({row[0] for row in rows}, {'depthtrack', 'rgbd1k'})

    def test_one_consistent_timeline_for_custom_template_and_search_pairs(self):
        for stage in ('A', 'B_D', 'B_R', 'B_mix', 'C'):
            cells = set()
            for i in range(200):
                ledger = sample_replay(37, seed=42, dataset='source', sequence_id='seq',
                                       epoch=0, sample_index=i, stage=stage)
                self.assertEqual(ledger.states[0], (1, 1))
                self.assertEqual(ledger.at(iter((2, 11, 2))), (ledger.states[2], ledger.states[11], ledger.states[2]))
                self.assertEqual(sum(b != (1, 1) for b in ledger.states), 36 * ledger.rate // 100)
                cells.add((ledger.pattern, ledger.rate))
                if stage in ('B_D', 'B_R'):
                    outage = (1, 0) if stage == 'B_D' else (0, 1)
                    self.assertLessEqual(set(ledger.states), {(1, 1), outage})
            patterns = ('random', 'continuous', 'continuous_random') if stage in ('B_D', 'B_R') else PATTERNS
            self.assertEqual(cells, {(p, r) for p in patterns for r in RATES})
        with self.assertRaises(IndexError):
            ledger.at([-1])

    def test_native_sensor_conflict_is_checked_even_outside_processed_frames(self):
        seq = sequence('x', (1,) * 257)
        src = TrainingSource('custom', [seq])
        kw = dict(seed=42, epoch=0, index=1, stage='C')
        q = draw_replay([src], **kw)
        ledger = sample_replay(257, seed=42, dataset='custom', sequence_id='x',
                               epoch=0, sample_index=1, stage='C')
        extra = next(i for i, bits in enumerate(ledger.states) if bits == (1, 1) and i not in q.indices)
        seq.native = list(ledger.states)
        self.assertEqual(draw_replay([src], **kw), q)
        seq.native[extra] = (1, 0)
        with self.assertRaisesRegex(ValueError, 'unavailable native'):
            draw_replay([src], **kw)

    def test_fallback_and_split_guards(self):
        states = [(1, 1)] + [(0, 1)] * 30
        draws = [select_times(states, [0], 8, random.Random(i)) for i in range(30)]
        self.assertTrue(any(request is not None for _, request, _ in draws))
        self.assertTrue(all(ids == tuple(range(9)) and gap is None for ids, _, gap in draws))
        seq = sequence('id', (-1,) * 30)
        kw = dict(seed=42, epoch=0, index=0)
        self.assertIsNone(draw_replay([TrainingSource('custom', [seq])], **kw))
        with self.assertRaises(ValueError):
            draw_replay([TrainingSource('custom', [seq], split='validation')], **kw)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            TrainingSource('custom', [seq, seq])
        seq.split = 'test'
        with self.assertRaises(ValueError):
            TrainingSource('custom', [seq])

    def test_heldout_grid_reference(self):
        seqs = [sequence(f's{i:02d}', (1,) * (40 + i)) for i in range(38)]
        groups = {s.id: frozenset((str(i // 3),)) for i, s in enumerate(seqs)}
        src = TrainingSource('rgbd1k', seqs, split='validation', group_ids=groups)
        plan = validation_plan([src], 42, 5)
        self.assertEqual(plan, validation_plan([src], 42, 5))
        self.assertEqual(plan['protocol'], 'AFRTrack-fixed-mix-v5')
        entry = plan['datasets']['rgbd1k']
        larger = validation_plan([src], 42, 20)['datasets']['rgbd1k']
        self.assertEqual(entry['panel'], larger['panel'][:5])
        self.assertEqual(entry['sequences'], larger['sequences'])
        for sid, cells in entry['sequences'].items():
            n = len(cells['complete/0'])
            self.assertEqual(len(cells), 16)
            for pattern in PATTERNS:
                for rate in RATES:
                    self.assertEqual(cells[f'{pattern}/{rate}'][0], 'B')
                    self.assertEqual(n - cells[f'{pattern}/{rate}'].count('B'), (n-1) * rate // 100)
        seqs[0].native = [(1, 0)] * seqs[0].frame_count
        with self.assertRaisesRegex(ValueError, 'unavailable native'):
            validation_plan([src], 42)


if __name__ == '__main__':
    unittest.main()
