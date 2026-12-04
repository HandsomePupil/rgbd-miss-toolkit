"""Causal runner for third-party trackers. The second sensor is depth on the two benchmarks."""
from dataclasses import dataclass
from math import isfinite

from .availability import COMPLETE, ORDER, normalize_index, state_pair


@dataclass(frozen=True)
class Observation:
    frame_index: int
    availability: tuple[int, int]
    rgb: object
    x: object


def read_observation(frame_index, availability, read_rgb, read_x):
    """Call each observed sensor reader once. An unavailable field contains None."""
    frame_index = normalize_index(frame_index)
    bits = state_pair(availability)
    rgb = read_rgb(frame_index) if bits[0] else None
    x = read_x(frame_index) if bits[1] else None
    if (bits[0] and rgb is None) or (bits[1] and x is None):
        raise ValueError(f'Frame {frame_index}: a visible sensor loader returned None')
    return Observation(frame_index, bits, rgb, x)


def _box(values):
    try:
        values = tuple(float(value) for value in values)
    except (ValueError, TypeError) as error:
        raise ValueError('Expected a finite (x,y,width,height) box') from error
    if len(values) != 4 or not all(map(isfinite, values)) or min(values[2:]) <= 0:
        raise ValueError('Expected a finite (x,y,width,height) box with positive area')
    return values


@dataclass(frozen=True)
class Prediction:
    """Tracker output per prediction frame. Use Prediction(None, None) for an absent output."""
    box: tuple[float, float, float, float] | None
    confidence: float | None

    def __post_init__(self):
        if self.box is None:
            if self.confidence is not None:
                raise ValueError('An absent prediction must have null confidence')
            return
        object.__setattr__(self, 'box', _box(self.box))
        if self.confidence is None:
            raise ValueError('A predicted box requires a confidence score in [0,1]')
        score = float(self.confidence)
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Expected finite confidence in [0,1]')
        object.__setattr__(self, 'confidence', score)


def check_record(manifest, sid, record):
    manifest.assert_frame_count(sid, record.frame_count)
    if getattr(record, 'id', sid) != sid or getattr(record, 'split', 'test') != 'test':
        raise ValueError(f'{sid}: expected this sequence in the test split')
    expected_dataset = manifest.dataset.removesuffix('_Miss').lower()
    if getattr(record, 'dataset', expected_dataset) != expected_dataset:
        raise ValueError(f'{sid}: record source differs from the mask dataset')


def run_sequence(manifest, sequence_id, record, tracker_factory, *, complete=False, tracker_id):
    """Run one reset-free sequence under a single condition using a fresh tracker.

    The factory takes no arguments. The tracker implements initialize(observation,
    init_box) and track(observation) -> Prediction. The evaluator supplies the
    box in original image coordinates only on the initialization frame.
    """
    if not isinstance(tracker_id, str) or not tracker_id.strip():
        raise ValueError('Specify an identifier for this tracker, configuration and weights')
    if type(complete) is not bool:
        raise ValueError('complete must be a boolean')
    check_record(manifest, sequence_id, record)
    count = record.frame_count
    protocol = getattr(manifest, "protocol", "v4")
    if protocol == "v5" and (count <= 1 or manifest.frame(sequence_id, 0).availability != COMPLETE):
        raise ValueError("v5 initialization must already be complete in the manifest")
    timeline = ([COMPLETE] * count if complete else
                [manifest.frame(sequence_id, i).availability for i in range(count)])
    native = getattr(record, 'native', None)
    if native is not None:
        if len(native) != count:
            raise ValueError(f'{sequence_id}: native availability length differs')
        for i, (plan, original) in enumerate(zip(timeline, native)):
            if any(want > have for want, have in zip(plan, state_pair(original))):
                raise ValueError(f'{sequence_id}/{i}: protocol requests a sensor absent at acquisition')
    init_box = _box(record.init_box)
    tracker = tracker_factory()
    rows = []
    for i, bits in enumerate(timeline):
        observation = read_observation(i, bits, record.read_rgb, record.read_x)
        if i == 0:
            tracker.initialize(observation, init_box)
            box, confidence = init_box, None
        else:
            prediction = tracker.track(observation)
            if not isinstance(prediction, Prediction):
                raise TypeError('track(observation) must return a Prediction')
            box, confidence = prediction.box, prediction.confidence
        rows.append(dict(frame_index=i, availability=list(bits),
                         target_bbox=list(box) if box is not None else None, confidence=confidence))
    missing = sum(bits != COMPLETE for bits in timeline)
    after_init = missing - int(timeline[0] != COMPLETE)
    sampling = dict(rate_denominator_kind="prediction_frames" if protocol == "v5" else "original_frames",
                    rate_denominator=count-1 if protocol == "v5" else count, first_state=list(timeline[0]), original_frames=count, missing_frames=missing,
                    full_timeline_rate=missing / count, prediction_frames=count - 1,
                    prediction_missing_frames=after_init,
                    prediction_frame_rate=after_init / (count - 1) if count > 1 else None)
    return dict(protocol=protocol, dataset=manifest.dataset, sequence_id=sequence_id, manifest_sha256=manifest.sha256,
                availability_order=list(ORDER), complete_control=complete, tracker_id=tracker_id,
                sampling=sampling, frames=rows)
