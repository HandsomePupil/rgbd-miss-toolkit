"""Disk adapter for the two original RGB-D releases. Sensor reads return encoded bytes."""
import csv
import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from struct import unpack

from .availability import normalize_index

DATASETS = ('depthtrack', 'rgbd1k')
GT_FILES = {'depthtrack': 'groundtruth.txt', 'rgbd1k': 'groundtruth_rect.txt'}


def _child(root, name):
    if not isinstance(name, str) or not name or name in ('.', '..') or any(c in name for c in '/\\:'):
        raise ValueError(f'Expected a single path component, got {name!r}')
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f'{name!r} resolves outside {root}')
    return path


def _lines(path):
    return path.read_text(encoding='utf-8-sig').splitlines()


def _image_size(path):
    """Read PNG or JPEG dimensions without decoding pixels or importing an image library."""
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        header = stream.read(24)
        if len(header) == 24 and header.startswith(b'\x89PNG\r\n\x1a\n') and header[12:16] == b'IHDR':
            width, height = unpack('>II', header[16:])
            return (width, height) if width and height else None
        if not header.startswith(b'\xff\xd8'):
            return None
        stream.seek(2)
        while stream.read(1) == b'\xff':
            marker = stream.read(1)
            while marker == b'\xff':
                marker = stream.read(1)
            if not marker or marker in (b'\xd9', b'\xda'):
                break
            length = int.from_bytes(stream.read(2), 'big')
            if length < 2:
                break
            if 0xc0 <= marker[0] <= 0xcf and marker[0] not in (0xc4, 0xc8, 0xcc):
                frame = stream.read(5)
                if length >= 7 and len(frame) == 5:
                    height, width = unpack('>HH', frame[1:])
                    return (width, height) if width and height else None
                break
            stream.seek(length - 2, 1)
    return None


def _sequence_folder(root, sid, dataset, split):
    # SPT's published RGBD1K training list uses e.g. Adapter/adapter1.
    parts = sid.split('/')
    if len(parts) == 2 and dataset == 'rgbd1k' and split != 'test':
        return _child(_child(root, parts[0]), parts[1])
    return _child(root, sid)


def _box(line, path, index):
    if not line.strip():
        return None
    try:
        values = tuple(float(value) for value in line.split(','))
    except ValueError as error:
        raise ValueError(f'{path} at frame {index}: invalid xywh annotation') from error
    if len(values) != 4:
        raise ValueError(f'{path} at frame {index}: expected 4 xywh values')
    return values if all(map(math.isfinite, values)) and min(values[2:]) > 0 else None


@dataclass
class DiskSequence:
    dataset: str
    id: str
    folder: Path
    split: str
    presence_file: str | None = None
    native_file: str | None = None

    @classmethod
    def open(cls, root, dataset, sequence_id, *, split, presence_file=None, native_file=None):
        if dataset not in DATASETS or split not in ('train', 'validation', 'test'):
            raise ValueError('Expected depthtrack/rgbd1k and train/validation/test')
        return cls(dataset, sequence_id, _sequence_folder(root, sequence_id, dataset, split),
                   split, presence_file, native_file)

    @cached_property
    def boxes(self):
        return self._read_boxes(self.folder / GT_FILES[self.dataset])

    def _read_boxes(self, path):
        lines = _lines(path)
        if not lines or (self.split != 'test' and self.dataset == 'rgbd1k' and len(lines) > 600):
            raise ValueError(f'{path}: invalid released annotation range ({len(lines)} rows)')
        return tuple(_box(s, path, i) for i, s in enumerate(lines))

    @property
    def frame_count(self):
        return len(self.boxes)

    @cached_property
    def image_size(self):
        """Bounds for offline scoring, in the original registered RGB-D coordinates."""
        return (_image_size(self.folder / 'color/00000001.jpg') or
                _image_size(self.folder / 'depth/00000001.png'))

    @cached_property
    def presence(self):
        if self.presence_file is None:
            return tuple(1 if box else -1 for box in self.boxes)
        path = _child(self.folder, self.presence_file)
        rows = _lines(path)
        if len(rows) != self.frame_count:
            raise ValueError(f'{path}: presence/annotation lengths differ')
        labels = tuple(int(s.strip() or '-1') for s in rows)
        if any(v not in (-1, 0, 1) or (v == 1 and box is None) for v, box in zip(labels, self.boxes)):
            raise ValueError(f'{path}: invalid presence label or present frame without a box')
        return labels

    @property
    def init_box(self):
        if self.presence[0] != 1:
            raise ValueError(f'{self.id}: initialization requires a visible annotated target')
        return self.boxes[0]

    @cached_property
    def native(self):
        if self.native_file is None:
            return None
        path = _child(self.folder, self.native_file)
        rows = _lines(path)
        if len(rows) < self.frame_count or (not self._allow_tail and len(rows) != self.frame_count):
            raise ValueError(f'{path}: native/annotation lengths differ')
        states = []
        for i, row in enumerate(rows[:self.frame_count]):
            bits = tuple(s.strip() for s in row.split(','))
            if bits not in (('1', '0'), ('0', '1'), ('1', '1')):
                raise ValueError(f'{path}/{i}: invalid native RGB,Depth bits')
            states.append(tuple(map(int, bits)))
        return tuple(states)

    @property
    def _allow_tail(self):
        return self.dataset == 'rgbd1k' and self.split != 'test'

    def check_files(self, expected_frames=None):
        """Inspect source filenames and original IDs, without opening any pixel stream."""
        count = self.frame_count
        if expected_frames is not None and count != expected_frames:
            raise ValueError(f'{self.id}: {count} annotation rows, expected {expected_frames}')
        for channel, (name, suffix) in enumerate((('color', '.jpg'), ('depth', '.png'))):
            folder = self.folder / name
            found = set()
            for path in folder.glob('*' + suffix):
                stem = path.stem
                if (not path.is_file() or len(stem) != 8 or not stem.isascii() or
                        not stem.isdigit() or int(stem) < 1):
                    raise ValueError(f'{path}: invalid original frame filename')
                found.add(int(stem) - 1)
            required = {i for i in range(count) if self.native is None or self.native[i][channel]}
            missing = required - found
            if missing:
                raise ValueError(f'{folder}: missing original frame index {min(missing)}')
            if not self._allow_tail and any(i >= count for i in found):
                raise ValueError(f'{folder}: frame outside annotated timeline')

    def _read(self, i, channel, folder, suffix):
        try:
            i = normalize_index(i)
        except ValueError as error:
            raise IndexError(f'{self.id}: invalid original frame index {i!r}') from error
        if i >= self.frame_count:
            raise IndexError(f'{self.id}: invalid original frame index {i}')
        if self.native is not None and not self.native[i][channel]:
            raise ValueError(f'{self.id}/{i}: {folder} was unavailable at acquisition')
        return (self.folder / folder / f'{i + 1:08d}{suffix}').read_bytes()

    def read_rgb(self, index):
        return self._read(index, 0, 'color', '.jpg')

    def read_x(self, index):
        return self._read(index, 1, 'depth', '.png')


class ScoringSequence(DiskSequence):
    """Also accept the VOT-format RGBD1K annotation when scoring an export."""

    @cached_property
    def boxes(self):
        if self.dataset == 'rgbd1k' and not (self.folder / GT_FILES[self.dataset]).exists():
            return self._read_boxes(self.folder / 'groundtruth.txt')
        return super().boxes


def training_splits(config):
    """Open user-provided train/held-out lists. Reserve both pinned test inventories."""
    from .availability import load_release
    config = Path(config).resolve()
    spec = json.loads(config.read_text(encoding='utf-8-sig'))
    base = config.parent
    result = {'train': {}, 'validation': {}}
    paths, membership, groups = {}, {}, {}
    for name in DATASETS:
        options = spec['datasets'][name]
        train_root = base / options['train_root']
        test_root = base / options['test_root'] if options.get('test_root') else None
        manifest = load_release(name)
        for split in ('test', 'train', 'validation'):
            if split == 'test':
                ids = manifest.sequence_ids
                root = test_root
            else:
                lines = _lines(base / options[split + '_list'])
                ids = [s.strip() for s in lines if s.strip() and not s.lstrip().startswith('#')]
                if not ids:
                    raise ValueError(f'{name}/{split}: empty list')
                root = train_root
                result[split][name] = []
            for sid in ids:
                key = (name, sid.casefold())
                if key in membership:
                    raise ValueError(f'{name}/{sid}: repeated sequence across or within splits')
                membership[key] = split
                if root is not None:
                    folder = _sequence_folder(root, sid, name, split)
                    if folder in paths and paths[folder] != split:
                        raise ValueError(f'{folder}: directory appears in two splits')
                    paths[folder] = split
                if split != 'test':
                    result[split][name].append(DiskSequence.open(
                        root, name, sid, split=split, presence_file=options.get('presence_file'),
                        native_file=options.get('native_availability_file')))

    if spec.get('group_file'):
        seen = {}
        with (base / spec['group_file']).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'dataset', 'sequence_id', 'group_id'} <= set(reader.fieldnames or []):
                raise ValueError('Expected dataset,sequence_id,group_id CSV columns')
            for row in reader:
                key = row['dataset'].strip(), row['sequence_id'].strip().casefold()
                group = row['group_id'].strip()
                if key not in membership or not group:
                    raise ValueError(f'Group file line {reader.line_num}: unknown sequence or empty group')
                split = membership[key]
                if group in seen and seen[group] != split:
                    raise ValueError(f'{group}: recording or object overlaps {split} and {seen[group]}')
                seen[group] = split
                groups.setdefault(key, set()).add(group)
    return result, groups


def load_sources(config):
    """Load and cross-check both source lists before constructing the training or validation sampler."""
    from .training import TrainingSource
    splits, groups = training_splits(config)
    return {split: [
        TrainingSource(name, sequences, split=split,
                       group_ids={s.id: frozenset(groups[(name, s.id.casefold())])
                                  for s in sequences if (name, s.id.casefold()) in groups})
        for name, sequences in sources.items()] for split, sources in splits.items()}
