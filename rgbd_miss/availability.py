"""Single availability convention: [RGB, Depth], 1 observed and 0 hidden."""
from collections import Counter
import csv
from dataclasses import dataclass
from importlib import resources
import io
from operator import index
from pathlib import Path
import json
from .protocol import allocate, digest, directions, generate_mask, import_public_groups, load_inventory, validate_manifest, protocol_version

ORDER = ('rgb', 'depth')
COMPLETE = (1, 1)
RGB_ONLY = (1, 0)
DEPTH_ONLY = (0, 1)

# SHA-256 of the published bytes, including the original generator provenance.
V4_RELEASE_HASHES = {
    'DepthTrack_Miss': 'a1d546f6b473f42070ade9fc3d547eaa5fb8546b53c7df372d9d672915cdb465',
    'RGBD1K_Miss': 'ee80b125e0aec46bf9525089a233b460a0e821e91518b2e3edd00e3f27795d60',
}
RELEASE_HASHES = {
    'DepthTrack_Miss': 'ebab074345497c0052629b8cab34735db374dc0c20eacbc7bd271d7fce341e08',
    'RGBD1K_Miss': 'e8c196104e552bba6e39c7c5883f4e7146094a65516a4c3524ba5db7d0ae7347',
}
RELEASE_HASHES_BY_PROTOCOL = {"v4": V4_RELEASE_HASHES, "v5": RELEASE_HASHES}
RELEASE_SEED = 42


def release_name(dataset):
    for name in V4_RELEASE_HASHES:
        if dataset.casefold() in (name.casefold(), name.removesuffix('_Miss').casefold()):
            return name
    raise ValueError(f'Unknown fixed dataset {dataset!r}. Choose DepthTrack_Miss or RGBD1K_Miss.')


def _scalar(value):
    # A zero-dimensional NumPy array or tensor can supply a Python scalar without
    # making either framework a runtime dependency. Reject nested batches.
    if hasattr(value, 'ndim'):
        if value.ndim != 0:
            raise ValueError('Expected a scalar')
        return value.item()
    return value


def normalize_index(value):
    """Return a Python int for a zero-based scalar frame index."""
    if type(value) is not int:
        value = _scalar(value)
        if isinstance(value, bool):
            raise ValueError('A frame index must be an integer, received a boolean')
        try:
            value = index(value)
        except TypeError as exc:
            raise ValueError('A frame index must be an integer') from exc
    if value < 0:
        raise ValueError('Frame indices must be nonnegative')
    return value


def state_pair(value):
    try:
        bits = tuple(x if type(x) is int else index(_scalar(x)) for x in value)
    except TypeError as exc:
        raise ValueError('Expected two integer or boolean availability bits') from exc
    if len(bits) != 2 or any(x not in (0, 1) for x in bits):
        raise ValueError('Availability must be two bits in [RGB, Depth] order')
    if bits == (0, 0):
        raise ValueError('Both modalities missing is outside this protocol')
    return bits


def validate_design(row, *, protocol="v5"):
    """Independently check the declared temporal pattern against the saved frame decisions."""
    version = protocol_version(protocol)
    sid = row['sequence_id']
    mask = row['availability']
    pattern = row['pattern']
    design = row.get('design')
    offset = int(version == 'v5')
    budget = (len(mask)-offset) * row['rate_percent'] // 100
    if budget < 1:
        raise ValueError(f'{sid}: sequence too short for the requested missing rate')
    if not isinstance(design, dict) or design.get('interval_convention') != 'zero-based, half-open':
        raise ValueError(f'{sid}: missing or invalid design metadata')
    first = design.get('initial_missing_modality')
    if first not in ('rgb', 'depth'):
        raise ValueError(f'{sid}: invalid starting missing modality')

    structured_length = 0 if pattern == 'random' else budget
    if pattern in ('continuous_random', 'alternating_random'):
        structured_length = budget // 2
    alternating = pattern in ('alternating', 'alternating_random')
    blocks = min(4, structured_length) if alternating else 1
    segments = design.get('alternating_segments')
    if (alternating and (type(segments) is not int or segments != blocks or blocks < 2)) or (
            not alternating and segments is not None):
        raise ValueError(f'{sid}: invalid alternating segment count')
    interval = design.get('structured_interval')
    if pattern == 'random':
        if interval is not None:
            raise ValueError(f'{sid}: random condition has a structured interval')
        start = end = 0
    else:
        if (not isinstance(interval, list) or len(interval) != 2 or
                any(type(t) is not int for t in interval)):
            raise ValueError(f'{sid}: invalid structured interval')
        start, end = interval
        if not offset <= start < end <= len(mask) or end - start != structured_length:
            raise ValueError(f'{sid}: incorrect structured interval or structured budget')
        cursor = start
        hidden = 0 if first == 'rgb' else 1
        for block in range(blocks):
            length = structured_length // blocks + int(block < structured_length % blocks)
            if any(bits[hidden] != 0 for bits in mask[cursor:cursor+length]):
                raise ValueError(f'{sid}: wrong missing direction in structured block {block}')
            cursor += length
            hidden = 1 - hidden

    random_times = design.get('random_timestamps')
    if not isinstance(random_times, list) or any(type(t) is not int for t in random_times):
        raise ValueError(f'{sid}: invalid random timestamps')
    outside = [i for i, bits in enumerate(mask) if not start <= i < end and bits != [1, 1]]
    if random_times != outside or len(outside) != budget - structured_length:
        raise ValueError(f'{sid}: random timestamps must match all out-of-interval missing frames exactly')


@dataclass(frozen=True)
class FrameState:
    frame_index: int
    availability: tuple[int, int]

    def __post_init__(self):
        object.__setattr__(self, 'frame_index', normalize_index(self.frame_index))
        object.__setattr__(self, 'availability', state_pair(self.availability))

    @property
    def branch(self):
        return {COMPLETE: 'complete', RGB_ONLY: 'depth_missing', DEPTH_ONLY: 'rgb_missing'}[self.availability]

    @property
    def paired(self):
        return self.availability == COMPLETE


class AvailabilityManifest:
    """Evaluator-owned timeline. Pass only FrameState for the current frame to a tracker."""
    def __init__(self, path, *, expected_dataset=None, expected_split='test', expected_sha256=None):
        self.path = Path(path).resolve()
        self._read(self.path.read_bytes(), expected_dataset, expected_split, expected_sha256)

    @classmethod
    def from_release(cls, dataset, *, protocol="v5"):
        """Load the explicitly selected test assignment from the installed package."""
        version = protocol_version(protocol)
        name = release_name(dataset)
        file = resources.files(__package__).joinpath('data', name + '_' + version, 'manifest.json')
        instance = cls.__new__(cls)
        instance.path = file
        instance._read(file.read_bytes(), name, 'test', RELEASE_HASHES_BY_PROTOCOL[version][name])
        return instance

    def _read(self, payload, expected_dataset, expected_split, expected_sha256):
        self.sha256 = digest(payload)
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ValueError('Manifest SHA-256 mismatch')
        obj = json.loads(payload)
        if tuple(obj.get('availability_order', ())) != ORDER:
            raise ValueError('Expected [RGB, Depth]. Legacy manifests must be explicitly migrated, never guessed.')
        self.summary = validate_manifest(obj)
        self.protocol = protocol_version(obj['protocol'])
        if obj.get('frame_index_base') != 0:
            raise ValueError('Expected zero-based availability indexing')
        if expected_dataset is not None and obj['dataset'] != expected_dataset:
            raise ValueError('Dataset/manifest mismatch')
        if obj['split'] != expected_split:
            raise ValueError('Split/manifest mismatch')
        self.dataset = obj['dataset']
        self.split = obj['split']
        self.seed = obj.get('seed')
        self.provenance = obj.get('provenance', {})
        self._rows = {r['sequence_id']: r for r in obj['sequences']}
        for row in self._rows.values():
            validate_design(row, protocol=self.protocol)

    def verify_source_replay(self, inventory, assignment, seed, *, initial_directions=None):
        """Reproduce each test decision from independently supplied source metadata."""
        lengths = {row['sequence_id']: row['frame_count'] for row in inventory}
        if self.seed != seed or self.split != 'test':
            raise ValueError(f'{self.dataset}: unexpected release seed or split')
        if set(lengths) != set(self._rows) or set(assignment) != set(self._rows):
            raise ValueError(f'{self.dataset}: source inventory or assignment differs')
        first = directions(assignment, seed, self.dataset, self.split, initial_directions=initial_directions)
        for sid, row in self._rows.items():
            if lengths[sid] != row['frame_count'] or assignment[sid] != self.condition(sid):
                raise ValueError(f'{sid}: length or condition differs from source assignment')
            mask, design = generate_mask(lengths[sid], *assignment[sid], seed, self.dataset,
                                         self.split, sid, first[sid], protocol=self.protocol)
            if mask != row['availability'] or design != row['design']:
                raise ValueError(f'{sid}: source replay differs from saved timeline or design')

    def observation_report(self, per_sequence=False):
        first = Counter()
        totals = Counter()
        details = {}
        for sid, row in self._rows.items():
            stats = row['statistics']
            first[FrameState(0, tuple(stats['first_state'])).branch] += 1
            for term in ('complete_frames', 'rgb_missing_frames', 'depth_missing_frames'):
                totals[term] += stats[term]
            if per_sequence:
                first_pair = next((i for i, bits in enumerate(row['availability']) if bits == [1, 1]), None)
                details[sid] = dict(pattern=row['pattern'], rate_percent=row['rate_percent'],
                                    first_complete_opportunity=first_pair, **stats)
        missing_init = first['rgb_missing'] + first['depth_missing']
        n = self.summary['total_frames']
        missing = self.summary['missing_frames']
        result = dict(first_states=dict(first), frame_counts=dict(totals),
                      full_timeline_missing_rate=missing/n,
                      prediction_frame_missing_rate=(missing-missing_init)/(n-len(self._rows)))
        if per_sequence:
            result['per_sequence'] = details
        return result

    @property
    def sequence_ids(self):
        return tuple(self._rows)

    def frame_count(self, sequence_id):
        return self._rows[sequence_id]['frame_count']

    def condition(self, sequence_id):
        row = self._rows[sequence_id]
        return row['pattern'], row['rate_percent']

    def assert_frame_count(self, sequence_id, actual):
        expected = self.frame_count(sequence_id)
        if actual != expected:
            raise ValueError(f'{sequence_id}: {actual} frames, manifest expects {expected}; no truncation/fallback allowed')

    def frame(self, sequence_id, frame_index, *, mode='missing'):
        """Look up a single timestamp in the locked missing or matched complete run."""
        try:
            frame_index = normalize_index(frame_index)
        except ValueError as exc:
            raise IndexError('Invalid original frame index') from exc
        if frame_index >= self.frame_count(sequence_id):
            raise IndexError('Frame index outside the original timeline')
        if mode == 'complete':
            return FrameState(frame_index, COMPLETE)
        if mode != 'missing':
            raise ValueError("mode must be 'missing' or 'complete'")
        return FrameState(frame_index, tuple(self._rows[sequence_id]['availability'][frame_index]))


def load_release(dataset, *, protocol="v5"):
    """Load one official overlay. Call once per benchmark outside the tracker."""
    return AvailabilityManifest.from_release(dataset, protocol=protocol)


def verify_release(dataset, *, protocol="v5"):
    """Regenerate every frame from source metadata and verify the release sidecars."""
    manifest = load_release(dataset, protocol=protocol)
    frozen = load_release(dataset, protocol='v4') if manifest.protocol == 'v5' else manifest
    name = manifest.dataset
    data_root = resources.files(__package__).joinpath('data')
    released = data_root.joinpath(name + '_' + manifest.protocol)
    depthtrack = name == 'DepthTrack_Miss'
    source = data_root.joinpath('sources', 'DepthTrack_public_subgroups.json' if depthtrack
                                else 'RGBD1K_test_inventory.json')
    source_hash = digest(source.read_bytes())
    hash_key = 'source_sha256' if depthtrack else 'inventory_sha256'
    if source_hash != manifest.provenance[hash_key] or source_hash != frozen.provenance[hash_key]:
        raise ValueError(f'{name}: source metadata digest mismatch')
    with resources.as_file(source) as path:
        if depthtrack:
            rows, assignment = import_public_groups(path)
        else:
            rows, _ = load_inventory(path)
            assignment = allocate(rows, frozen.seed, name, 'test')
    if manifest.protocol == 'v5':
        # Audit historical grouping independently, then replay only new timelines
        # with the current seed. Directions and conditions remain locked to v4.
        frozen.verify_source_replay(rows, assignment, frozen.seed)
        initial = {sid: 0 if row['design']['initial_missing_modality'] == 'rgb' else 1
                   for sid, row in frozen._rows.items()}
        manifest.verify_source_replay(rows, assignment, RELEASE_SEED, initial_directions=initial)
    else:
        manifest.verify_source_replay(rows, assignment, manifest.seed)
    if json.loads(released.joinpath('summary.json').read_bytes()) != dict(
            manifest.summary, manifest_sha256=manifest.sha256):
        raise ValueError(f'{name}: summary differs from manifest')
    with io.StringIO(released.joinpath('assignment.csv').read_text(encoding='utf-8-sig'), newline='') as file:
        assignments = list(csv.DictReader(file))
    expected_assignments = [
        dict(sequence_id=sid, frame_count=str(row['frame_count']), pattern=row['pattern'],
             rate_percent=str(row['rate_percent']), missing_frames=str(row['statistics']['missing_frames']),
             mask_sha256=row['statistics']['mask_sha256'])
        for sid, row in manifest._rows.items()
    ]
    if manifest.protocol == 'v5':
        for item, row in zip(expected_assignments, manifest._rows.values()):
            stats = row['statistics']
            item.update(prediction_frames=str(row['frame_count']-1),
                        prediction_frame_rate=str(stats['prediction_frame_rate']),
                        full_timeline_realized_rate=str(stats['full_timeline_realized_rate']))
    if assignments != expected_assignments:
        raise ValueError(f'{name}: assignment table differs from manifest')
    return dict(dataset=name, protocol=manifest.summary['protocol'], seed=manifest.seed,
                manifest_sha256=manifest.sha256, source_sha256=source_hash,
                verified_sequences=len(rows), verified_frames=manifest.summary['total_frames'],
                missing_frames=manifest.summary['missing_frames'], **manifest.observation_report())
