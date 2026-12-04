"""Diagnostic long-term Pr/Re/F on a fixed confidence grid. Values are fractions."""
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import accumulate
from math import isclose
from statistics import fmean

from .evaluation import _box, check_record
from .results import iter_results

THRESHOLDS = tuple(i * 0.01 for i in range(101))
DIRECTIONS = {(1, 0): 'missing_depth', (0, 1): 'missing_rgb'}


def intersection_over_union(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    overlap = max(0., right - left) * max(0., bottom - top)
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


def _curve(predictions, visible):
    predictions.sort()
    scores = [p[0] for p in predictions]
    sums = tuple(accumulate((p[1] for p in reversed(predictions)), initial=0.0))
    result = []
    for t in THRESHOLDS:
        kept = len(scores) - bisect_left(scores, t)
        result.append((sums[kept] / kept if kept else 1., sums[kept] / max(visible, 1)))
    return result


def _aggregate(curves):
    nonempty = [curve for curve in curves if curve is not None]
    best = dict(sequences=len(curves), eligible_sequences=len(nonempty), precision=None,
                recall=None, f_score=None, threshold=None)
    for t, points in zip(THRESHOLDS, zip(*nonempty)):
        p = fmean(x[0] for x in points)
        r = fmean(x[1] for x in points)
        f = 2 * p * r / (p + r) if p + r else 0.
        if best['f_score'] is None or f > best['f_score']:
            best.update(precision=p, recall=r, f_score=f, threshold=t)
    return best


def score_results(manifest, results_root, get_record, *, complete=False):
    """Score every sequence from a single release with offline original GT/presence.

    get_record(sequence_id) returns boxes, presence (-1 unknown, 0 absent,
    1 present) and frame_count. Shared confidence thresholds, equal weights
    for sequence curves, and the first maximum of their harmonic mean are used.
    """
    curves, cells = [], defaultdict(list)
    totals = Counter(visible=0, absent=0, unknown=0, initialization=0)
    direction_stats = defaultdict(list)
    tracker_id = None
    checkpoint = None
    for sid, trajectory in iter_results(manifest, results_root, complete=complete):
        tracker_id = trajectory['tracker_id']
        checkpoint = trajectory.get('checkpoint_sha256')
        rows = trajectory['frames']
        record = get_record(sid)
        check_record(manifest, sid, record)
        boxes, labels = record.boxes, record.presence
        manifest.assert_frame_count(sid, len(boxes))
        manifest.assert_frame_count(sid, len(labels))
        initial = _box(boxes[0])
        if labels[0] != 1 or not all(isclose(float(a), b, rel_tol=1e-6, abs_tol=1e-5)
                                     for a, b in zip(rows[0]['target_bbox'], initial)):
            raise ValueError(f'{sid}: initialization differs from supplied annotation')
        totals['initialization'] += 1
        predictions, directional = [], defaultdict(list)
        visible = known = 0
        for i, row in enumerate(rows[1:], start=1):
            label = labels[i]
            if label not in (-1, 0, 1):
                raise ValueError(f'{sid}/{i}: invalid presence label')
            if label == -1:
                totals['unknown'] += 1
                continue
            known += 1
            # Accumulate in Python integers even when a dataset returns int8 labels.
            visible += int(label)
            totals['visible' if label else 'absent'] += 1
            gt = _box(boxes[i]) if label else None
            box = row['target_bbox']
            overlap = 0.
            if box is not None:
                if label:
                    overlap = intersection_over_union(_box(box), gt)
                predictions.append((float(row['confidence']), overlap))
            direction = DIRECTIONS.get(tuple(row['availability']))
            if direction and label:
                directional[direction].append(overlap)
        curve = _curve(predictions, visible) if known else None
        curves.append(curve)
        if not complete:
            pattern, rate = manifest.condition(sid)
            cells[f'{pattern}/{rate}'].append(curve)
        for direction, values in directional.items():
            direction_stats[direction].append((fmean(values), fmean(v >= 0.5 for v in values), len(values)))
    diagnostics = {}
    for direction in DIRECTIONS.values():
        seqs = direction_stats[direction]
        diagnostics[direction] = dict(mean_iou=fmean(s[0] for s in seqs) if seqs else None,
                                      success_iou_0_5=fmean(s[1] for s in seqs) if seqs else None,
                                      sequences=len(seqs), frames=sum(s[2] for s in seqs),
                                      inapplicable_sequences=len(curves) - len(seqs))
    protocol = getattr(manifest, 'protocol', 'v4')
    return dict(evaluator='RGB-D Miss diagnostic PR grid v1', official_parity='unverified',
                protocol=protocol, missing_rate_denominator='T-1' if protocol == 'v5' else 'T',
                dataset=manifest.dataset, manifest_sha256=manifest.sha256, tracker_id=tracker_id,
                checkpoint_sha256=checkpoint.lower() if checkpoint else None,
                condition='complete' if complete else 'missing',
                conventions=dict(metric_scale='fraction', thresholds='0.00..1.00 step 0.01, >=',
                                 sequence_weight='equal', empty_prediction_precision=1.,
                                 empty_visible_recall=0., first_maximum=True,
                                 excluded='initialization, unknown labels, sequences without known post-init labels'),
                label_counts=dict(totals), overall=_aggregate(curves), direction_iou=diagnostics,
                pattern_rate={name: _aggregate(group) for name, group in sorted(cells.items())})
