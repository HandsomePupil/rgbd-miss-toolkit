"""Create the reference held-out validation plan before evaluating any checkpoints."""
from .protocol import PATTERNS, RATES, rng_for
from .training import require_native_timeline


STATE_BITS = {'B': (1, 1), 'R': (1, 0), 'D': (0, 1)}


def _panel(source, seed):
    seqs = sorted(source.sequences, key=lambda seq: seq.id)
    rng = rng_for(seed, 'heldout-panel', source.name)
    rng.shuffle(seqs)
    seqs.sort(key=lambda seq: seq.frame_count)
    selected, seen = [], set()
    strata = min(20, len(seqs))
    for j in range(strata):
        pool = seqs[j * len(seqs) // strata:(j + 1) * len(seqs) // strata]
        seq = min(pool, key=lambda s: len(seen.intersection(source.group_ids.get(s.id, ()))))
        selected.append(seq.id)
        seen.update(source.group_ids.get(seq.id, ()))
    # Smaller panels are fixed prefixes of the length-stratified standard panel.
    order, bands = [], [selected]
    while bands:
        band = bands.pop(0)
        if band:
            mid = len(band) // 2
            order.append(band[mid])
            bands.extend((band[:mid], band[mid + 1:]))
    return order


def validation_sweep(length, pattern, seed, dataset, sid, first_direction):
    """Yield (rate, codes, interval) sharing relative placement and random priorities across rates."""
    if pattern not in PATTERNS or first_direction not in (0, 1):
        raise ValueError('Invalid validation pattern or missing direction')
    if type(length) is not int or length <= 1:
        raise ValueError('Unsupported short validation timeline')
    length -= 1
    rng = rng_for(seed, 'heldout-validation', dataset, sid, pattern, 'rate-sweep')
    relative_start = rng.random()
    priority = list(range(length))
    rng.shuffle(priority)
    scatter_code = [rng.choice('RD') for _ in priority]
    for rate in RATES:
        budget = length * rate // 100
        mixed = pattern in ('continuous_random', 'alternating_random')
        alternating = pattern in ('alternating', 'alternating_random')
        structured = 0 if pattern == 'random' else budget // 2 if mixed else budget
        if not budget or (mixed and not structured) or (alternating and structured < 2):
            raise ValueError(f'Unsupported short validation condition: {dataset}/{sid}, {pattern}/{rate}')
        start = int(relative_start * (length - structured + 1)) if structured else 0
        end = start + structured
        codes = ['B'] * length
        if structured:
            blocks = min(4, structured) if alternating else 1
            width, remainder = divmod(structured, blocks)
            cursor = start
            for k in range(blocks):
                count = width + int(k < remainder)
                codes[cursor:cursor + count] = ['DR'[(first_direction + k) % 2]] * count
                cursor += count
        scattered = [j for j in priority if not start <= j < end][:budget - structured]
        for j in scattered:
            codes[j] = scatter_code[j]
        yield rate, 'B' + ''.join(codes), (start+1, end+1) if structured else (0, 0)


def validation_plan(sources, seed, panel_size=20):
    """Return a JSON-serializable held-out grid (six panel and sixteen full-grid conditions).

    Panel inference uses complete/0 and each pattern/60 for the listed panel IDs.
    Full inference uses every condition on every listed sequence. Supply validation
    sources only. This namespace is independent of the fixed public test masks.
    """
    if not sources or any(s.split != 'validation' for s in sources):
        raise ValueError('Selection requires held-out validation sources')
    if len({s.name for s in sources}) != len(sources):
        raise ValueError('Each validation source must occur exactly once')
    if type(panel_size) is not int or not 1 <= panel_size <= 20:
        raise ValueError('Development panel size must be between 1 and 20')
    plan = {'protocol': 'AFRTrack-fixed-mix-v5', 'rate_denominator': 'T-1',
            'initialization': 'first original frame stored as [1,1]; no additional full-input prefix',
            'version': 'AFRTrack-heldout-rate-sweep-v2-first-frame-full', 'seed': seed,
            'availability_order': ['rgb', 'depth'], 'state_codes': dict(STATE_BITS),
            'namespace': 'heldout-validation', 'datasets': {}}
    for source in sources:
        panel = _panel(source, seed)
        by_id = {seq.id: seq for seq in source.sequences}
        ids = sorted(by_id)
        timelines, intervals = {}, {}
        for sid in ids:
            seq = by_id[sid]
            length = seq.frame_count
            if len(seq.presence) != length or length < 1 or seq.presence[0] != 1:
                raise ValueError(f'Invalid task initialization for validation: {sid}')
            # The complete control requires both native sensors at all timestamps.
            require_native_timeline([(1, 1)] * length, getattr(seq, 'native', None), sid)
            timelines[sid] = {'complete/0': 'B' * length}
            intervals[sid] = {}
        for pattern in PATTERNS:
            rng = rng_for(seed, 'heldout-validation', source.name, 'direction', pattern)
            outside = sorted(set(ids) - set(panel))
            rng.shuffle(outside)
            for j, sid in enumerate(panel + outside):
                if j % 2 == 0:
                    first = rng.randrange(2)
                direction = (j + first) % 2
                for rate, codes, interval in validation_sweep(by_id[sid].frame_count, pattern, seed,
                                                              source.name, sid, direction):
                    key = f'{pattern}/{rate}'
                    timelines[sid][key] = codes
                    intervals[sid][key] = interval
        unmapped = [s for s in ids if not source.group_ids.get(s)]
        plan['datasets'][source.name] = {
            'panel': panel[:panel_size], 'sequences': timelines,
            'structured_intervals_zero_based_half_open': intervals,
            'group_metadata': {'sequences_with_known_group': len(ids) - len(unmapped),
                               'unmapped_sequences': unmapped}}
    return plan
