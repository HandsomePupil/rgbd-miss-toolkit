"""Audit and export existing, user-supplied train/validation membership."""
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import io
import json
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .availability import load_release
from .datasets import DATASETS, DiskSequence, training_splits


def _fingerprint(sequence, index):
    if sequence.native is not None and sequence.native[index] != (1, 1):
        return None
    rgb, depth = sequence.read_rgb(index), sequence.read_x(index)
    if not rgb or not depth:
        raise ValueError(f'{sequence.dataset}/{sequence.id}/{index}: empty image payload')
    return [hashlib.sha256(b).hexdigest() for b in (rgb, depth)]


def _identity_evidence(first, second, *, inspect_files):
    # The public report includes logical IDs only, never a machine-specific data root.
    pair = [first, second]
    result = {'sequences': [item[0] for item in pair], 'samples': []}
    if not inspect_files or any(sequence is None for _, sequence in pair):
        result['status'] = 'not_inspected' if not inspect_files else 'test_root_unconfigured'
        return result
    (_, left), (_, right) = pair
    count = min(left.frame_count, right.frame_count)
    for i in sorted({0, (count - 1) // 2, count - 1}):
        fingerprints = [_fingerprint(seq, i) for seq in (left, right)]
        if all(fingerprints) and fingerprints[0] == fingerprints[1]:
            raise ValueError(
                f"Identical paired RGB/depth payloads at original index {i} across splits: "
                f"{result['sequences']}. Resolve sequence identity before freezing.")
        result['samples'].append(dict(frame_index=i, paired_sha256=fingerprints))
    result['status'] = 'sampled_pairs_differ' if any(
        all(s['paired_sha256']) for s in result['samples']) else 'no_comparable_paired_sample'
    return result


def _audit(config, inspect_files):
    config = Path(config).resolve()
    settings = json.loads(config.read_text(encoding='utf-8-sig'))
    splits, groups = training_splits(config)
    by_basename = defaultdict(list)
    membership = {}
    test_hashes = {}
    test_lengths = {}
    grouped_ids = []
    for dataset in DATASETS:
        opts = settings['datasets'][dataset]
        manifest = load_release(dataset)
        test_hashes[dataset] = manifest.sha256
        for split in ('train', 'validation', 'test'):
            if split == 'test':
                ids = manifest.sequence_ids
                test_lengths.update({(dataset, sid): manifest.frame_count(sid) for sid in ids})
                test_root = opts.get('test_root')
                sequences = [
                    DiskSequence.open(config.parent / test_root, dataset, sid, split=split,
                                      presence_file=opts.get('test_presence_file'),
                                      native_file=opts.get('test_native_availability_file'))
                    if test_root else None for sid in ids]
            else:
                sequences = splits[split][dataset]
                ids = [s.id for s in sequences]
                membership[f'{dataset}_{split}.txt'] = ids
                if inspect_files:
                    for sequence in sequences:
                        sequence.check_files()
                        # Trigger annotation/native parsing even if a sequence has no alias.
                        _ = sequence.presence, sequence.native
                        if sequence.native is not None and sequence.native[0] != (1, 1):
                            raise ValueError(f'{sequence.id}/0: unavailable native sensor at v5 initialization')
            for sid, seq in zip(ids, sequences):
                ref = {'dataset': dataset, 'split': split, 'sequence_id': sid}
                by_basename[sid.rsplit('/', 1)[-1].casefold()].append((ref, seq))
                for group in sorted(groups.get((dataset, sid.casefold()), ())):
                    if (PureWindowsPath(group).anchor or '..' in PureWindowsPath(group).parts
                            or any(ord(c) < 32 for c in group)):
                        raise ValueError('Use public recording/object identifiers instead of machine paths')
                    grouped_ids.append((dataset, sid, group))

    collisions = []
    for name in sorted(by_basename):
        for a, b in combinations(by_basename[name], 2):
            if a[0]['split'] != b[0]['split']:
                if inspect_files:
                    for ref, seq in (a, b):
                        if ref['split'] == 'test' and seq is not None:
                            if seq.frame_count != test_lengths[(seq.dataset, seq.id)]:
                                raise ValueError(f'{seq.dataset}/{seq.id}: test timeline differs from v5')
                collisions.append(_identity_evidence(a, b, inspect_files=inspect_files))
    report = dict(format_version=1, protocol="v5", file_inventory_inspected=inspect_files,
                  counts={k: len(v) for k, v in membership.items()}, test_manifest_sha256=test_hashes,
                  group_mapped_sequences=len({row[:2] for row in grouped_ids}),
                  basename_collisions=collisions,
                  review_scope=('Authors must verify original sequence identities, recording/object groups '
                                'and official training pools before publishing a formal split. Sampled '
                                'hashes compare encoded RGB and depth bytes at matching indices only. '
                                'Different samples, missing group labels, or distinct names cannot rule '
                                'out a shared recording. Frame inventories do not establish decodability.'))
    return report, membership, grouped_ids


def audit_training(config, *, inspect_files=False):
    """Audit existing list order and split isolation; optionally check files and sampled aliases."""
    return _audit(config, inspect_files)[0]


def freeze_training(config, destination):
    """Export the configured memberships and their evidence to a new, portable directory."""
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError(f'Split export destination already exists: {dest}')
    report, membership, groups = _audit(config, inspect_files=True)
    payloads = {name: (''.join(sid + '\n' for sid in ids)).encode('utf-8')
                for name, ids in membership.items()}
    if groups:
        output = io.StringIO(newline='')
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['dataset', 'sequence_id', 'group_id'])
        writer.writerows(groups)
        payloads['groups.csv'] = output.getvalue().encode('utf-8')
    report['file_sha256'] = {name: hashlib.sha256(blob).hexdigest() for name, blob in payloads.items()}
    payloads['split_manifest.json'] = (json.dumps(report, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    payloads['.gitattributes'] = b'*.txt -text\n*.csv -text\n*.json -text\n'
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.parent / f'.split-export-{uuid4().hex}'
    stage.mkdir()
    try:
        for name, blob in payloads.items():
            (stage / name).write_bytes(blob)
        stage.rename(dest)
    finally:
        if stage.exists():
            for name in payloads:
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()
    return report


def verify_frozen(directory, *, expected_manifest_sha256=None):
    """Verify the exact exported list bytes, optional group file, and versioned test overlays.

    Pass an independently published manifest digest to authenticate the split version.
    The returned digest identifies exactly which evidence and file hashes were checked.
    """
    root = Path(directory).resolve()

    def read_file(name):
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise ValueError(f'Missing or invalid frozen split file: {name}')
        return path.read_bytes()

    payload = read_file('split_manifest.json')
    manifest_digest = hashlib.sha256(payload).hexdigest()
    if expected_manifest_sha256 is not None and manifest_digest != expected_manifest_sha256:
        raise ValueError('Frozen split manifest SHA-256 mismatch')
    report = json.loads(payload)
    if report.get('format_version') != 1 or report.get('file_inventory_inspected') is not True:
        raise ValueError('Expected a version 1 frozen split manifest')
    protocol = report.get('protocol', 'v4')
    official = {dataset: load_release(dataset, protocol=protocol).sha256 for dataset in DATASETS}
    if report.get('test_manifest_sha256') != official:
        raise ValueError(f'Frozen split refers to different {protocol} test manifests')
    lists = {f'{ds}_{split}.txt' for ds in DATASETS for split in ('train', 'validation')}
    counts = report.get('counts')
    digests = report.get('file_sha256')
    if not isinstance(counts, dict) or set(counts) != lists or not isinstance(digests, dict):
        raise ValueError('Frozen split must include all four training/validation lists')
    files = lists | ({'groups.csv'} if (root / 'groups.csv').exists() else set())
    if set(digests) != files or (report.get('group_mapped_sequences', 0) > 0) != ('groups.csv' in files):
        raise ValueError('Frozen split file inventory mismatch')
    for name in sorted(files):
        blob = read_file(name)
        if hashlib.sha256(blob).hexdigest() != digests[name]:
            raise ValueError(f'{name}: SHA-256 mismatch')
        if name in lists:
            ids = blob.decode('utf-8').splitlines()
            if (not ids or len(ids) != counts[name] or len(set(s.casefold() for s in ids)) != len(ids)
                    or any(not s or s != s.strip() for s in ids)):
                raise ValueError(f'{name}: invalid membership or sequence count')
    return dict(split_manifest_sha256=manifest_digest, verified_files=sorted(files),
                counts=counts, test_manifest_sha256=official)
