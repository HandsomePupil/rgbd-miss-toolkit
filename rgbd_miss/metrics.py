"""VOT-LT and legacy diagnostic Pr/Re/F for saved RGB-D trajectories."""
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import accumulate
from math import inf, isclose, isfinite
from statistics import fmean
from struct import Struct

from .datasets import DiskSequence
from .evaluation import _box, check_record
from .results import iter_results

THRESHOLDS = tuple(i * 0.01 for i in range(101))
EVALUATORS = ('vot-lt', 'diagnostic-v1')
DIRECTIONS = {(1, 0): 'missing_depth', (0, 1): 'missing_rgb'}
_RECTANGLE = Struct('4f')


def intersection_over_union(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    overlap = max(0., right - left) * max(0., bottom - top)
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


def _pixel_box(box):
    """VOT stores xywh as float32 and rounds each component before rasterization."""
    left, top, width, height = map(round, _RECTANGLE.unpack(_RECTANGLE.pack(*box)))
    return left, top, left + width, top + height


def _vot_overlap(prediction, target, bounds):
    """Count pixels analytically on VOT's bounded, inclusive rectangle raster."""
    left, top, right, bottom = _pixel_box(prediction)
    gt_left, gt_top, gt_right, gt_bottom = _pixel_box(target)
    if bounds is not None:
        width, height = bounds
        left, top, right, bottom = max(left, 0), max(top, 0), min(right, width), min(bottom, height)
        gt_left, gt_top = max(gt_left, 0), max(gt_top, 0)
        gt_right, gt_bottom = min(gt_right, width), min(gt_bottom, height)
    if max(right, gt_right) - min(left, gt_left) <= 1 or max(bottom, gt_bottom) - min(top, gt_top) <= 1:
        return 0.
    shared_width = min(right, gt_right) - max(left, gt_left)
    shared_height = min(bottom, gt_bottom) - max(top, gt_top)
    if shared_width <= 0 or shared_height <= 0:
        return 0.
    intersection = shared_width * shared_height
    union = (right - left) * (bottom - top) + (gt_right - gt_left) * (gt_bottom - gt_top) - intersection
    return intersection / union


def _vot_thresholds(confidences):
    """Sample 98 descending ranks across the run, retaining ties and both endpoints."""
    scores = sorted(confidences, reverse=True)
    if len(scores) > 98:
        margin = len(scores) // 98
        step = (len(scores) - 2 * margin) / 97
        scores = [scores[round(margin + index * step)] for index in range(98)]
    return (inf, *scores, -inf)


def _curve(predictions, visible, thresholds):
    predictions.sort()
    scores = [p[0] for p in predictions]
    sums = tuple(accumulate((p[1] for p in reversed(predictions)), initial=0.0))
    result = []
    for t in thresholds:
        kept = len(scores) - bisect_left(scores, t)
        result.append((sums[kept] / kept if kept else 1., sums[kept] / max(visible, 1)))
    return result


def _aggregate(curves, thresholds):
    nonempty = [curve for curve in curves if curve is not None]
    best = dict(sequences=len(curves), eligible_sequences=len(nonempty), precision=None,
                recall=None, f_score=None, threshold=None)
    for t, points in zip(thresholds, zip(*nonempty)):
        p = fmean(x[0] for x in points)
        r = fmean(x[1] for x in points)
        f = 2 * p * r / (p + r) if p + r else 0.
        if best['f_score'] is None or f > best['f_score']:
            best.update(precision=p, recall=r, f_score=f, threshold=t)
    if best['threshold'] is not None and not isfinite(best['threshold']):
        best['threshold_endpoint'] = '+inf' if best['threshold'] > 0 else '-inf'
        best['threshold'] = None
    return best


def score_results(manifest, results_root, get_record, *, complete=False, evaluator='vot-lt'):
    """Score every sequence from a single release with offline original GT/presence.

    VOT-LT uses a shared confidence grid and averages sequence curves before
    maximizing F. The legacy diagnostic excludes initialization and unknown GT.
    """
    if evaluator not in EVALUATORS:
        raise ValueError(f'Unknown evaluator: {evaluator}')
    vot = evaluator == 'vot-lt'
    sequences, cells = [], defaultdict(list)
    unbounded = []
    custom_presence = False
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
        bounds = getattr(record, 'image_size', None) if vot else None
        if vot and bounds is None:
            unbounded.append(sid)
        if vot and isinstance(record, DiskSequence) and record.presence_file is None:
            labels = tuple(int(box is not None) for box in boxes)
        elif vot:
            custom_presence = True
        manifest.assert_frame_count(sid, len(boxes))
        manifest.assert_frame_count(sid, len(labels))
        initial = _box(boxes[0])
        if labels[0] != 1 or not all(isclose(float(a), b, rel_tol=1e-6, abs_tol=1e-5)
                                     for a, b in zip(rows[0]['target_bbox'], initial)):
            raise ValueError(f'{sid}: initialization differs from supplied annotation')
        totals['initialization'] += 1
        predictions = [(0., 0.)] if vot else []
        directional = defaultdict(list)
        visible = int(vot)
        known = 0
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
                    prediction = _box(box)
                    overlap = _vot_overlap(prediction, gt, bounds) if vot else intersection_over_union(prediction, gt)
                predictions.append((float(row['confidence']), overlap))
            elif vot:
                predictions.append((0., 0.))
            direction = DIRECTIONS.get(tuple(row['availability']))
            if direction and label:
                directional[direction].append(intersection_over_union(prediction, gt) if box is not None else 0.)
        sequences.append((sid, predictions if known else None, visible))
        for direction, values in directional.items():
            direction_stats[direction].append((fmean(values), fmean(v >= 0.5 for v in values), len(values)))
    thresholds = (_vot_thresholds(score for _, predictions, _ in sequences if predictions for score, _ in predictions)
                  if vot else THRESHOLDS)
    curves = []
    for sid, predictions, visible in sequences:
        curve = _curve(predictions, visible, thresholds) if predictions is not None else None
        curves.append(curve)
        if not complete:
            pattern, rate = manifest.condition(sid)
            cells[f'{pattern}/{rate}'].append(curve)
    diagnostics = {}
    for direction in DIRECTIONS.values():
        seqs = direction_stats[direction]
        diagnostics[direction] = dict(mean_iou=fmean(s[0] for s in seqs) if seqs else None,
                                      success_iou_0_5=fmean(s[1] for s in seqs) if seqs else None,
                                      sequences=len(seqs), frames=sum(s[2] for s in seqs),
                                      inapplicable_sequences=len(curves) - len(seqs))
    protocol = getattr(manifest, 'protocol', 'v4')
    conventions = dict(metric_scale='fraction', thresholds='0.00..1.00 step 0.01, >=',
                       sequence_weight='equal', empty_prediction_precision=1.,
                       empty_visible_recall=0., first_maximum=True,
                       excluded='initialization, unknown labels, sequences without known post-init labels')
    if vot:
        conventions.update(thresholds='pooled confidence ranks, descending, >=', threshold_count=len(thresholds),
                           reference='vot-toolkit 0.5.3 / votrgbd2021', unbounded_sequences=unbounded,
                           initialization='visible GT, special region, zero confidence and overlap',
                           excluded='explicit unknown labels, sequences without known post-init labels')
    return dict(evaluator=evaluator, official_parity=vot and not unbounded and not custom_presence,
                protocol=protocol, missing_rate_denominator='T-1' if protocol == 'v5' else 'T',
                dataset=manifest.dataset, manifest_sha256=manifest.sha256, tracker_id=tracker_id,
                checkpoint_sha256=checkpoint.lower() if checkpoint else None,
                condition='complete' if complete else 'missing',
                conventions=conventions,
                label_counts=dict(totals), overall=_aggregate(curves, thresholds), direction_iou=diagnostics,
                pattern_rate={name: _aggregate(group, thresholds) for name, group in sorted(cells.items())})
