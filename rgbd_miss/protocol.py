"""Build fixed, sequence-grouped RGB-D missing-modality manifests.

Python standard library only. Does not modify images or train/run a tracker.
Availability columns are [RGB, Depth], where 1 means observed.
"""
from __future__ import annotations

from collections import Counter
import csv
from decimal import Decimal
import hashlib
from importlib import resources
import json
from pathlib import Path
import random
import sys

VERSION = "AFRTrack-fixed-mix-v5"
PROTOCOLS = ("v4", "v5")

def protocol_version(value):
    version = value.removeprefix("AFRTrack-fixed-mix-") if isinstance(value, str) else value
    if version not in PROTOCOLS:
        raise ValueError("Expected protocol v4 or v5")
    return version

# Retained to replay historical masks with their original seeds.
RNG_NAMESPACE = "AFRTrack-fixed-mix-v3"
PATTERNS = ("random", "continuous", "alternating", "continuous_random", "alternating_random")
RATES = (30, 60, 90)
PUBLIC_PATTERNS = {
    "random_missing": "random",
    "long_term_missing": "continuous",
    "swap_missing": "alternating",
    "long_term_and_random_missing": "continuous_random",
    "swap_and_random_missing": "alternating_random",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def rng_for(seed, *parts):
    key = encode([RNG_NAMESPACE, seed, *parts])
    return random.Random(int(digest(key), 16))


def check_inventory(rows):
    if not rows:
        raise ValueError("Inventory is empty")
    result, seen = [], set()
    for row in rows:
        sid = str(row["sequence_id"]).strip()
        raw = row["frame_count"]
        if not sid or sid.casefold() in seen:
            raise ValueError(f"Empty or duplicate sequence ID: {sid!r}")
        if isinstance(raw, bool) or not str(raw).isdigit() or int(raw) < 2:
            raise ValueError(f"Invalid frame count for {sid}: {raw!r}")
        seen.add(sid.casefold())
        item = dict(row, sequence_id=sid, frame_count=int(raw))
        if "frame_ids" in item and len(item["frame_ids"]) != item["frame_count"]:
            raise ValueError(f"Frame-ID/count mismatch: {sid}")
        result.append(item)
    return sorted(result, key=lambda r: r["sequence_id"])


def load_inventory(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        info = {"verification": "User-supplied counts; image files not checked by this command"}
    else:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = obj["sequences"]
        info = {k:v for k,v in obj.items() if k != "sequences"}
    return check_inventory(rows), info


def import_public_groups(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows, assignment = [], {}
    for subgroups in obj.values():
        for group in subgroups.values():
            pattern = PUBLIC_PATTERNS[group["missing_function"]]
            for sid, metadata, rate in group["sequences"]:
                if sid in assignment:
                    raise ValueError(f"Duplicate public assignment: {sid}")
                percent = Decimal(str(rate)) * 100
                if percent != int(percent) or int(percent) not in RATES:
                    raise ValueError(f"Unsupported public rate: {rate}")
                assignment[sid] = (pattern, int(percent))
                rows.append({"sequence_id":sid, "frame_count":metadata["frames"]})
    return check_inventory(rows), assignment


def allocate(rows, seed, dataset, split):
    """IPL-style length-ranked blocks; each sequence receives one condition.

    The rate allocation balances incomplete final triples across pattern groups.
    This rounding refinement is declared; it is not the original IPL script.
    """
    rows = check_inventory(rows)
    by_pattern = {p:[] for p in PATTERNS}
    ordered = sorted(rows, key=lambda r: (-r["frame_count"], r["sequence_id"]))
    prng = rng_for(seed, dataset, split, "pattern-assignment")
    for start in range(0, len(ordered), len(PATTERNS)):
        choices = list(PATTERNS)
        prng.shuffle(choices)
        # Counts differ by at most one; sorting affects only the incomplete block.
        choices.sort(key=lambda p: len(by_pattern[p]))
        for row, pattern in zip(ordered[start:start+5], choices):
            by_pattern[pattern].append(row)
    counts, assignment = Counter(), {}
    for pattern in PATTERNS:
        group = sorted(by_pattern[pattern], key=lambda r: (-r["frame_count"], r["sequence_id"]))
        prng = rng_for(seed, dataset, split, "rate-assignment", pattern)
        local = Counter()
        for start in range(0, len(group), 3):
            choices = list(RATES)
            prng.shuffle(choices)
            choices.sort(key=lambda rate: (local[rate], counts[rate]))
            for row, rate in zip(group[start:start+3], choices):
                assignment[row["sequence_id"]] = (pattern, rate)
                counts[rate] += 1
                local[rate] += 1
    return assignment


def directions(assignment, seed, dataset, split, *, initial_directions=None):
    """Return missing-channel indices, optionally preserving a locked assignment.

    An explicit mapping uses 0=hide RGB and 1=hide Depth for every sequence.
    It lets a new timeline seed retain the grouping and directions of a release.
    """
    if initial_directions is not None:
        if set(initial_directions) != set(assignment):
            raise ValueError("Initial directions must cover exactly the assigned sequence IDs")
        if any(type(v) is not int or v not in (0, 1) for v in initial_directions.values()):
            raise ValueError("Initial directions must be 0=hide RGB or 1=hide Depth")
        return dict(initial_directions)
    result = {}
    for pattern in PATTERNS:
        ids = sorted(k for k,v in assignment.items() if v[0] == pattern)
        prng = rng_for(seed, dataset, split, "initial-direction", pattern)
        prng.shuffle(ids)
        offset = prng.randrange(2)
        for i, sid in enumerate(ids):
            # Map the historical RNG draw to the new modality column convention.
            result[sid] = 1 - ((i + offset) % 2)  # 0=hide RGB; 1=hide Depth
    return result


def _generate_tail(n, pattern, rate, seed, dataset, split, sid, first_direction):
    if pattern not in PATTERNS or rate not in RATES or first_direction not in (0,1):
        raise ValueError("Unsupported pattern, rate, or missing direction")
    budget = n * rate // 100
    if budget == 0:
        raise ValueError(f"Too short to realize nonzero missingness: {sid}")
    mask = [[1,1] for _ in range(n)]
    prng = rng_for(seed, dataset, split, sid, pattern, rate, "timeline")
    structure, random_times = [], []
    mixed = pattern in ("continuous_random", "alternating_random")
    alternating = pattern in ("alternating", "alternating_random")
    structured_budget = budget // 2 if mixed else budget
    if pattern == "random":
        random_times = prng.sample(range(n), budget)
    else:
        if structured_budget == 0 or (alternating and structured_budget < 2):
            raise ValueError(f"Unsupported short sequence/pattern: {sid}, {pattern}")
        start = prng.randrange(n-structured_budget+1)
        structure = list(range(start, start+structured_budget))
        segments = min(4, structured_budget) if alternating else 1
        cursor = start
        for segment in range(segments):
            length = structured_budget//segments + (segment < structured_budget%segments)
            direction = (first_direction+segment)%2 if alternating else first_direction
            for t in range(cursor, cursor+length):
                mask[t][direction] = 0
            cursor += length
        if mixed:
            candidates = list(range(start)) + list(range(start+structured_budget,n))
            random_times = prng.sample(candidates, budget-structured_budget)
    for t in random_times:
        # Reverse the historical draw so v4 preserves v3 physical missing events.
        mask[t][1-prng.randrange(2)] = 0
    design = {
        "structured_interval": [structure[0], structure[-1]+1] if structure else None,
        "interval_convention":"zero-based, half-open",
        "random_timestamps":sorted(random_times),
        "initial_missing_modality":"rgb" if first_direction == 0 else "depth",
        "alternating_segments":min(4,structured_budget) if alternating else None,
    }
    return mask, design


def generate_mask(n, pattern, rate, seed, dataset, split, sid, first_direction, *, protocol='v5'):
    """Generate a complete original timeline. v5 samples only indices 1 through T-1.

    T <= 1 and conditions whose nonzero or alternating budgets cannot be
    realized are rejected. v4 remains an explicit cold-start protocol.
    """
    version = protocol_version(protocol)
    if type(n) is not int or n <= 1:
        raise ValueError(f"Unsupported short timeline: {sid}; at least two frames required")
    offset = int(version == 'v5')
    mask, design = _generate_tail(n-offset, pattern, rate, seed, dataset, split, sid, first_direction)
    if offset:
        mask.insert(0, [1, 1])
        if design['structured_interval'] is not None:
            design['structured_interval'] = [i+1 for i in design['structured_interval']]
        design['random_timestamps'] = [i+1 for i in design['random_timestamps']]
    return mask, design


def summarize_mask(mask, rate, *, protocol="v5"):
    version = protocol_version(protocol)
    if any(not isinstance(x,list) or len(x)!=2 or any(type(v) is not int or v not in (0,1) for v in x) or x==[0,0] for x in mask):
        raise ValueError("Mask must contain only integer [1,1], [0,1], [1,0] states")
    counts = Counter(tuple(x) for x in mask)
    n = len(mask)
    missing = n-counts[(1,1)]
    if n < 2 or missing != (n-int(version == "v5"))*rate//100:
        raise ValueError("Exact missing budget is violated")
    if version == "v5" and mask[0] != [1,1]:
        raise ValueError("v5 initialization must be [1,1] in the saved timeline")
    longest, run, switches = 0, 0, 0
    for t, state in enumerate(mask):
        run = run+1 if state != [1,1] else 0
        longest = max(longest, run)
        if t and state != [1,1] and mask[t-1] != [1,1] and state != mask[t-1]:
            switches += 1
    stats = {
        "frames":n, "missing_frames":missing, "actual_rate":missing/n,
        "prediction_frame_rate":(missing-int(mask[0]!=[1,1]))/(n-1),
        "first_state":mask[0], "complete_frames":counts[(1,1)],
        "depth_missing_frames":counts[(1,0)], "rgb_missing_frames":counts[(0,1)],
        "longest_jointly_unpaired_run":longest,
        "adjacent_missing_direction_switches":switches,
        "mask_sha256":digest(encode(mask)),
    }
    if version == "v5":
        stats.update(rate_denominator=n-1, rate_denominator_kind="prediction_frames",
                     requested_rate_percent=rate, full_timeline_realized_rate=missing/n)
    return stats


def make_manifest(rows, assignment, seed, dataset, split, provenance, *, protocol="v5", initial_directions=None):
    version = protocol_version(protocol)
    rows = check_inventory(rows)
    if set(assignment) != {r["sequence_id"] for r in rows}:
        raise ValueError("Assignments and inventory must have exactly the same sequence IDs")
    initial = directions(assignment, seed, dataset, split, initial_directions=initial_directions)
    sequences = []
    for row in rows:
        sid, n = row["sequence_id"], row["frame_count"]
        pattern, rate = assignment[sid]
        mask, design = generate_mask(n,pattern,rate,seed,dataset,split,sid,initial[sid],protocol=version)
        record = {"sequence_id":sid, "frame_count":n,"pattern":pattern,"rate_percent":rate,
                  "availability":mask,"design":design,"statistics":summarize_mask(mask,rate,protocol=version)}
        if "frame_ids" in row:
            record["frame_ids"] = row["frame_ids"]
        sequences.append(record)
    return {"protocol":"AFRTrack-fixed-mix-"+version,"dataset":dataset,"split":split,"seed":seed,
            "availability_order":["rgb","depth"],"frame_index_base":0,
            "coverage":"one fixed pattern/rate per sequence",
            "initialization":("first frame fixed [1,1]; missing budget uses T-1 prediction frames"
                              if version == "v5" else "follow first-frame availability; no complete-prefix override"),
            "generator":{"source_sha256":digest(resources.files(__package__).joinpath("protocol.py").read_bytes()),"python":sys.version.split()[0],
                         "rng_namespace":RNG_NAMESPACE,
                         "rng":"Python random.Random (MT19937), SHA-256-derived per-purpose seeds"},
            "provenance":provenance,"sequences":sequences}


def validate_manifest(manifest):
    version = protocol_version(manifest["protocol"])
    if manifest["availability_order"] != ["rgb","depth"]:
        raise ValueError("Protocol/order mismatch")
    rows = check_inventory(manifest["sequences"])
    counts_pattern, counts_rate, cells = Counter(), Counter(), Counter()
    total, missing = 0, 0
    for row in rows:
        if row["pattern"] not in PATTERNS or row["rate_percent"] not in RATES:
            raise ValueError("Unsupported condition")
        if len(row["availability"]) != row["frame_count"]:
            raise ValueError("Mask length differs from original timeline length")
        stats = summarize_mask(row["availability"], row["rate_percent"], protocol=version)
        if row["statistics"] != stats:
            raise ValueError("Statistics or mask checksum mismatch")
        counts_pattern[row["pattern"]] += 1
        counts_rate[str(row["rate_percent"])] += 1
        cells[f'{row["pattern"]}/{row["rate_percent"]}'] += 1
        total += stats["frames"]
        missing += stats["missing_frames"]
    result = {"protocol":manifest["protocol"],"dataset":manifest["dataset"],"sequences":len(rows),
            "patterns":dict(counts_pattern),"rates":dict(counts_rate),"cells":dict(cells),
            "total_frames":total,"missing_frames":missing,"frame_weighted_missing_rate":missing/total,
            "double_missing_frames":0,"missing_runs_per_checkpoint":len(rows),
            "additional_complete_runs_per_checkpoint":len(rows),
            "checks":["unique sequence IDs","one condition per sequence",
                      "exact floor(rho*(T-1)) budgets" if version == "v5" else "exact floor(rho*T) budgets",
                      "no double absence","unchanged timeline lengths","per-sequence checksums"]}

    if version == "v5":
        result.update(rate_denominator_kind="prediction_frames", prediction_frames=total-len(rows),
                      prediction_frame_missing_rate=missing/(total-len(rows)),
                      full_timeline_realized_rate=missing/total)
        result["checks"].append("initial frame stored as [1,1]")
    return result
