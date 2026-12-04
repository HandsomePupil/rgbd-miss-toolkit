"""Training-time availability and causal replay sampling, independent of any model.

Index each opportunity by (seed, epoch, index). A worker or distributed rank should
receive a slice of the same global index range. No mutable RNG state is shared.
"""
from bisect import bisect_left
from dataclasses import dataclass, field
from operator import index as integer
from typing import Mapping, Protocol, Sequence

from .availability import COMPLETE, normalize_index, state_pair
from .protocol import PATTERNS, RATES, generate_mask, rng_for


class SequenceInfo(Protocol):
    """Original timeline. Optionally expose native[i] with acquisition-time [RGB, X] bits."""

    id: str
    frame_count: int
    presence: Sequence[int]   # 1=visible with valid xywh, 0=absent, -1=unknown


@dataclass(frozen=True)
class TrainingSource:
    """One ordered split list, preserving the file order used by the reference sampler."""

    name: str
    sequences: Sequence[SequenceInfo]
    split: str = 'train'
    group_ids: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self):
        if self.split not in ('train', 'validation') or not self.sequences or not self.name:
            raise ValueError('Provide a named, nonempty train or validation source')
        seen = set()
        for seq in self.sequences:
            if not seq.id or seq.id.casefold() in seen:
                raise ValueError(f'{self.name}: empty or duplicate sequence ID {seq.id!r}')
            if (getattr(seq, 'split', self.split) != self.split or
                    getattr(seq, 'dataset', self.name) != self.name):
                raise ValueError(f'{self.name}/{seq.id}: sequence has a different split or source')
            seen.add(seq.id.casefold())


STAGES = ('A', 'B_D', 'B_R', 'B_mix', 'C')
GAP_RANGES = ((1, 32), (33, 128), (129, 512))


def require_native_timeline(planned, native, sid):
    """Reject a requested native sensor that was unavailable, even outside the sampled clip."""
    if native is None:
        return
    if len(planned) != len(native):
        raise ValueError(f'{sid}: acquisition metadata and protocol lengths differ')
    for i, (bits, actual) in enumerate(zip(planned, native)):
        try:
            actual = state_pair(actual)
        except ValueError as error:
            raise ValueError(f'{sid}/{i}: invalid native sensor bits {actual!r}') from error
        if any(want and not have for want, have in zip(bits, actual)):
            raise ValueError(f'{sid}/{i}: planned {bits} requests unavailable native sensor {actual}')


@dataclass(frozen=True)
class ReplayAvailability:
    states: tuple[tuple[int, int], ...]
    pattern: str
    rate: int

    def at(self, frame_ids):
        try:
            return tuple(self.states[normalize_index(i)] for i in frame_ids)
        except (ValueError, IndexError) as error:
            raise IndexError('Frame outside the sampled replay timeline') from error


def sample_replay(frame_count, *, seed, dataset, sequence_id, epoch, sample_index, stage='A', native=None):
    """Draw one full-timeline mask for a sequence. Use .at() for all template/search frames.

    A, C and the B_mix control sample the five patterns. B_D only hides depth/X,
    B_R only hides RGB. Both use random, continuous and continuous_random.
    The original first frame is complete. Budgets use the remaining T-1 frames.
    Subsampled frames retain these states, including frames used as templates.
    """
    frame_count = normalize_index(frame_count)
    seed = integer(seed)
    epoch, sample_index = normalize_index(epoch), normalize_index(sample_index)
    if native is not None and (len(native) == 0 or state_pair(native[0]) != COMPLETE):
        raise ValueError(f'{sequence_id}/0: unavailable native sensor at v5 initialization')
    if stage not in STAGES or frame_count < 1:
        raise ValueError('Provide a valid replay stage and positive frame count')
    salt = f'train/{stage}/{epoch}/{sample_index}'
    rng = rng_for(seed, dataset, sequence_id, salt, 'condition')
    private = stage in ('B_D', 'B_R')
    patterns = ('random', 'continuous', 'continuous_random') if private else PATTERNS
    pattern, rate = rng.choice(patterns), rng.choice(RATES)
    mask, _ = generate_mask(frame_count, pattern, rate, seed, dataset, salt, sequence_id, rng.randrange(2))
    if private:
        outage = (1, 0) if stage == 'B_D' else (0, 1)
        states = tuple(outage if bits != [1, 1] else COMPLETE for bits in mask)
    else:
        states = tuple(map(tuple, mask))
    require_native_timeline(states, native, sequence_id)
    return ReplayAvailability(states, pattern, rate)


def select_times(states, starts, steps, rng):
    """Sample contiguous frames or a processed complete → missing pair in a given gap bin."""
    if not starts or any(states[i] != COMPLETE for i in starts):
        raise ValueError('Replay starts must be existing complete observations')
    gap = rng.choice(GAP_RANGES) if rng.randrange(2) else None
    if gap is not None and steps >= 2:
        lo, hi = gap
        missing = [i for i, bits in enumerate(states) if bits != COMPLETE]
        candidates = []
        for pair in range(starts[0] + 1, len(states)):
            if states[pair] != COMPLETE:
                continue
            left = bisect_left(missing, pair + lo)
            right = bisect_left(missing, pair + hi + 1, lo=left)
            if left < right and bisect_left(starts, pair) > 0:
                candidates.append((pair, left, right))
        if candidates:
            pair, left, right = rng.choice(candidates)
            outage = missing[rng.randrange(left, right)]
            stop = bisect_left(starts, pair)
            start = starts[rng.randrange(max(0, stop - steps), stop)]
            end = min(len(states) - 1, max(start + steps, outage + steps - 2))
            others = [i for i in range(start + 1, end + 1) if i != pair and i != outage]
            indices = sorted([start, pair, outage, *rng.sample(others, steps - 2)])
            return tuple(indices), gap, outage - pair
    # Keep the drawn timeline if this gap cannot be realized.
    start = rng.choice(starts)
    return tuple(range(start, start + steps + 1)), gap, None


@dataclass(frozen=True)
class Replay:
    dataset: str
    sequence_id: str
    sequence_index: int
    indices: tuple[int, ...]
    availability: tuple[tuple[int, int], ...]
    loss_eligible: tuple[bool, ...]
    pattern: str
    rate: int
    requested_gap: tuple[int, int] | None
    opportunity_gap: int | None
    gap_fallbacks: int
    protocol: str = 'AFRTrack-fixed-mix-v5'


def draw_replay(sources, *, seed, epoch, index, stage='A', steps=8):
    """Return one causal training opportunity. None consumes the opportunity without replacement.

    Sources are sampled uniformly, then sequences uniformly within a source.
    Use [DepthTrack, RGBD1K] and the original split-list order for seed parity.
    indices[0] initializes the tracker. loss_eligible is for tracking supervision
    (an absent label supervises classification only). Always advance causal state
    for every selected frame, including B-stage complete context with gradients
    and head training statistics disabled. Read only available sensors.
    """
    if not sources or any(s.split != 'train' for s in sources):
        raise ValueError('Training requires nonempty training sources')
    if len({s.name for s in sources}) != len(sources):
        raise ValueError('Each training source must occur exactly once')
    steps = normalize_index(steps)
    seed = integer(seed)
    epoch, index = normalize_index(epoch), normalize_index(index)
    if stage not in STAGES or steps < 1:
        raise ValueError('Provide a valid replay stage and positive prediction step count')
    rng = rng_for(seed, 'causal-replay', epoch, index)
    source = rng.choice(sources)
    seq_index = rng.randrange(len(source.sequences))
    seq = source.sequences[seq_index]
    n = seq.frame_count
    native = getattr(seq, 'native', None)
    if native is not None and (len(native) != n or len(native) == 0 or state_pair(native[0]) != COMPLETE):
        raise ValueError(f'{seq.id}/0: unavailable native sensor or invalid timeline at v5 initialization')
    presence = seq.presence
    if len(presence) != n or any(p not in (-1, 0, 1) for p in presence):
        raise ValueError(f'{seq.id}: invalid per-frame presence metadata')
    starts = [i for i in range(max(0, n - steps)) if presence[i] == 1]
    if not starts:
        return None
    try:
        ledger = sample_replay(n, seed=seed, dataset=source.name, sequence_id=seq.id,
                               epoch=epoch, sample_index=index, stage=stage, native=native)
    except ValueError as error:
        if 'short' in str(error).lower():
            return None
        raise
    starts = [i for i in starts if ledger.states[i] == COMPLETE]
    if not starts:
        return None
    indices, requested, actual = select_times(ledger.states, starts, steps, rng)
    bits = ledger.at(indices)
    loss_eligible = tuple(bool(k and presence[i] >= 0 and
                               (not stage.startswith('B_') or state != COMPLETE))
                          for k, (i, state) in enumerate(zip(indices, bits)))
    return Replay(source.name, seq.id, seq_index, indices, bits, loss_eligible,
                  ledger.pattern, ledger.rate, requested, actual, int(requested is not None and actual is None))
