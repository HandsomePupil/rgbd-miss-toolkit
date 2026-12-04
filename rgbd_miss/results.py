"""Persist auditable framewise results and export VOT long-term trajectory files."""
import json
import os
from pathlib import Path
from string import hexdigits
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .availability import COMPLETE, ORDER, state_pair
from .evaluation import Prediction, _box
from .protocol import protocol_version


def _component(value):
    if not isinstance(value, str) or value in ('', '.', '..') or any(c in value for c in '/\\:'):
        raise ValueError(f'Expected a single path component, got {value!r}')
    return value


def _directory(root, dataset, complete, protocol="v4"):
    if type(complete) is not bool:
        raise ValueError('complete_control must be boolean')
    version = protocol_version(protocol)
    base = Path(root) / version if version == 'v5' else Path(root)
    return base / _component(dataset) / ('complete' if complete else 'missing')


def publish_file(temp, target):
    """Publish a finished temporary file on the same filesystem, once."""
    if os.name == 'nt':
        # Windows rename refuses to overwrite a target, including on exFAT.
        temp.rename(target)
    else:
        import fcntl
        with (target.parent / '.publish.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                raise FileExistsError(target)
            temp.replace(target)


def save_trajectory(results_root, trajectory):
    """Atomically publish a finished trajectory without overwriting previous runs."""
    directory = _directory(results_root, trajectory['dataset'], trajectory['complete_control'], trajectory.get('protocol', 'v4'))
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (_component(trajectory['sequence_id']) + '.json')
    with NamedTemporaryFile(mode='w', dir=directory, encoding='utf-8', delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open('w', encoding='utf-8') as stream:
            json.dump(trajectory, stream, separators=(',', ':'), allow_nan=False)
            stream.write('\n')
        publish_file(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def iter_results(manifest, results_root, *, complete=False):
    """Load entire pinned inventory in manifest order, check timeline and run identity."""
    directory = _directory(results_root, manifest.dataset, complete, getattr(manifest, 'protocol', 'v4'))
    actual = {p.stem for p in directory.glob('*.json')}
    expected = set(manifest.sequence_ids)
    if actual != expected:
        raise ValueError(f'{directory}: missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}')
    identity = None
    for sid in manifest.sequence_ids:
        trajectory = json.loads((directory / (_component(sid) + '.json')).read_bytes())
        if (trajectory.get('protocol', 'v4') != getattr(manifest, 'protocol', 'v4') or
                trajectory.get('dataset') != manifest.dataset or trajectory.get('sequence_id') != sid or
                trajectory.get('manifest_sha256') != manifest.sha256 or
                trajectory.get('complete_control') is not complete or trajectory.get('availability_order') != list(ORDER)):
            raise ValueError(f'{sid}: dataset, sequence, release, sensor order or condition mismatch')
        current = trajectory.get('tracker_id')
        if not isinstance(current, str) or not current.strip():
            raise ValueError(f'{sid}: missing tracker/configuration/weights identifier')
        checkpoint = trajectory.get('checkpoint_sha256')
        if 'checkpoint_sha256' in trajectory:
            if not isinstance(checkpoint, str) or len(checkpoint) != 64 or any(c not in hexdigits for c in checkpoint):
                raise ValueError(f'{sid}: invalid checkpoint_sha256')
            checkpoint = checkpoint.lower()
        if identity is not None and identity != (current, checkpoint):
            raise ValueError(f'{sid}: inconsistent tracker identifier or checkpoint digest')
        identity = (current, checkpoint)
        rows = trajectory['frames']
        manifest.assert_frame_count(sid, len(rows))
        for i, row in enumerate(rows):
            bits = COMPLETE if complete else manifest.frame(sid, i).availability
            if (type(row['frame_index']) is not int or row['frame_index'] != i or
                    state_pair(row['availability']) != bits):
                raise ValueError(f'{sid}/{i}: frame index or availability mismatch')
            if i == 0:
                _box(row['target_bbox'])
                if row['confidence'] is not None:
                    raise ValueError(f'{sid}: initialization requires null confidence')
            else:
                Prediction(row['target_bbox'], row['confidence'])
        yield sid, trajectory


def export_vot(manifest, results_root, output_dir, *, complete=False):
    """Create a new VOT experiment result directory for this single dataset/condition.

    Pass e.g. workspace/results/tracker/longterm. Each sequence receives its
    region file and frame-aligned confidence property. The evaluation stack
    and ground-truth dataset must be supplied to the external evaluator.
    """
    target = Path(output_dir)
    if target.exists():
        raise FileExistsError(f'Use a new experiment directory for export: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / 'experiment'
        staged.mkdir()
        for sid, trajectory in iter_results(manifest, results_root, complete=complete):
            folder = staged / sid
            folder.mkdir()
            prefix = sid + '_001'
            regions, confidence = ['1'], ['']
            for row in trajectory['frames'][1:]:
                box = row['target_bbox']
                if box is None:
                    regions.append('0')
                    confidence.append('')
                else:
                    regions.append(','.join(str(float(x)) for x in box))
                    confidence.append(str(float(row['confidence'])))
            (folder / (prefix + '.txt')).write_text('\n'.join(regions) + '\n', encoding='utf-8')
            (folder / (prefix + '_confidence.value')).write_text('\n'.join(confidence) + '\n', encoding='utf-8')
        staged.rename(target)
    return target
