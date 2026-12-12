"""Run both full releases under v4/v5 using synthetic sensor bytes, boxes and predictions.

From a source checkout run: python tests/smoke_release.py
All JSON trajectories and VOT exports are written to a temporary directory.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rgbd_miss.availability import load_release
from rgbd_miss.evaluation import Prediction, run_sequence
from rgbd_miss.metrics import score_results
from rgbd_miss.results import export_vot, save_trajectory


BOX = (1, 1, 2, 2)
SYNTHETIC_ID = 'synthetic-constant-box-release-smoke'


class SyntheticRecord:
    split = 'test'
    init_box = BOX

    def __init__(self, name, sid, states):
        self.id, self.dataset, self.states = sid, name, states
        self.frame_count = len(states)
        self.boxes = [BOX] * self.frame_count
        self.presence = [1] * self.frame_count
        self.opens = [bytearray(self.frame_count), bytearray(self.frame_count)]

    def read(self, channel, i):
        if not self.states[i][channel] or self.opens[channel][i]:
            raise AssertionError(f'{self.id}/{i}: hidden or duplicate sensor read on channel {channel}')
        self.opens[channel][i] += 1
        return b'\x20\x40\x80' if channel == 0 else b'\x20\x03'

    def read_rgb(self, i):
        return self.read(0, i)

    def read_x(self, i):
        return self.read(1, i)


class ConstantBox:
    def initialize(self, observation, init_box):
        assert observation.frame_index == 0 and not hasattr(self, 'box')
        self._check(observation)
        self.box = init_box
        self.previous = 0

    @staticmethod
    def _check(observation):
        assert (observation.rgb is not None, observation.x is not None) == observation.availability

    def track(self, observation):
        self._check(observation)
        assert self.previous + 1 == observation.frame_index
        self.previous = observation.frame_index
        return Prediction(self.box, 0.8)


def check_release(name, root, protocol='v5'):
    manifest = load_release(name, protocol=protocol)
    summary = dict(sequences=len(manifest.sequence_ids), frames=manifest.summary['total_frames'], runs={})
    for complete in (False, True):
        condition = 'complete' if complete else 'missing'
        records = {}
        opened = timestamps = 0
        for sid in manifest.sequence_ids:
            n = manifest.frame_count(sid)
            states = [(1, 1)] * n if complete else [manifest.frame(sid, i).availability for i in range(n)]
            record = SyntheticRecord(name, sid, states)
            records[sid] = record
            trajectory = run_sequence(manifest, sid, record, ConstantBox, complete=complete, tracker_id=SYNTHETIC_ID)
            save_trajectory(root, trajectory)
            assert len(trajectory['frames']) == n
            for i, state in enumerate(states):
                assert tuple(stream[i] for stream in record.opens) == state
                assert tuple(trajectory['frames'][i]['availability']) == state
            timestamps += n
            opened += sum(map(sum, record.opens))
        expected_reads = 2 * summary['frames'] - (0 if complete else manifest.summary['missing_frames'])
        assert opened == expected_reads and timestamps == summary['frames']
        report = score_results(manifest, root, records.__getitem__, complete=complete)
        assert report['protocol'] == protocol
        assert report['missing_rate_denominator'] == ('T-1' if protocol == 'v5' else 'T')
        expected_recall = sum((record.frame_count - 1) / record.frame_count
                              for record in records.values()) / len(records)
        assert report['overall']['precision'] == 1.
        assert abs(report['overall']['recall'] - expected_recall) < 1e-12
        assert report['overall']['eligible_sequences'] == summary['sequences']
        assert report['label_counts']['visible'] == timestamps - summary['sequences']
        directory = export_vot(manifest, root, root / 'vot' / protocol / name / condition, complete=complete)
        for sid, record in records.items():
            files = (directory / sid).glob('*')
            contents = {f.suffix: f.read_text(encoding='utf-8').splitlines() for f in files}
            regions, confidence = contents['.txt'], contents['.value']
            assert len(regions) == len(confidence) == record.frame_count
            assert regions[0] == '1' and confidence[0] == ''
            assert set(regions[1:]) == {'1.0,1.0,2.0,2.0'} and set(confidence[1:]) == {'0.8'}
        summary['runs'][condition] = dict(trajectories=summary['sequences'], timestamps=timestamps,
                                          observed_sensor_reads=opened, hidden_sensor_reads=0,
                                          vot_files=2 * summary['sequences'])
    return summary


if __name__ == '__main__':
    with TemporaryDirectory(prefix='rgbd-miss-smoke-') as tmp:
        report = {protocol: {name: check_release(name, Path(tmp), protocol)
                             for name in ('depthtrack', 'rgbd1k')} for protocol in ('v5', 'v4')}
    print(json.dumps(dict(fixture='synthetic pixels, boxes and predictions with locked test masks',
                          datasets=report), indent=2))
