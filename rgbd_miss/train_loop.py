"""Train a third-party tracker with causal, observed-only replays."""
from pathlib import Path
from tempfile import NamedTemporaryFile

from .datasets import load_sources
from .evaluation import read_observation
from .results import publish_file
from .training import STAGES, draw_replay


def train_epoch(sources, trainer, *, seed, epoch, opportunities, stage='A', steps=8, statistics=None):
    """Process global replay indices. Return the number of calls to trainer.optimize."""
    by_name = {source.name: source for source in sources}
    updates = 0
    counts = dict(opportunities=0, skipped_replays=0, processed_replays=0, unsupervised_replays=0)
    for index in opportunities:
        counts['opportunities'] += 1
        replay = draw_replay(sources, seed=seed, epoch=epoch, index=index, stage=stage, steps=steps)
        if replay is None:
            counts['skipped_replays'] += 1
            continue
        counts['processed_replays'] += 1
        seq = by_name[replay.dataset].sequences[replay.sequence_index]
        losses = []
        for step, (i, bits, eligible) in enumerate(zip(replay.indices, replay.availability, replay.loss_eligible)):
            frame = read_observation(i, bits, seq.read_rgb, seq.read_x)
            if step == 0:
                trainer.initialize(frame, seq.boxes[i])
                continue
            context_only = stage.startswith('B_') and bits == (1, 1)
            output = trainer.predict(frame, context_only=context_only)
            if eligible:
                presence = int(seq.presence[i])
                losses.append(trainer.loss(output, presence, seq.boxes[i] if presence == 1 else None))
        if losses:
            trainer.optimize(losses)
            updates += 1
        else:
            counts['unsupervised_replays'] += 1
    if statistics is not None:
        statistics.update(counts, optimizer_calls=updates)
    return updates


def train(config, make_trainer, *, output, epochs, replays_per_epoch, seed=20261124, stage='A', steps=8,
          checkpoint=None):
    """Train one stage; the adapter configures gradients, decodes inputs and owns optimization."""
    if stage not in STAGES or any(type(v) is not int or v < 1 for v in (epochs, replays_per_epoch, steps)):
        raise ValueError('Expected a supported stage and positive epochs, replays_per_epoch and steps')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    sources = load_sources(config)['train']
    trainer = make_trainer(stage=stage, seed=seed, checkpoint=checkpoint)
    for name in ('initialize', 'predict', 'loss', 'optimize', 'save'):
        if not callable(getattr(trainer, name, None)):
            raise TypeError(f'The training adapter must implement {name}()')
    sampling = [{} for _ in range(epochs)]
    updates = [train_epoch(sources, trainer, seed=seed, epoch=epoch, opportunities=range(replays_per_epoch),
                           stage=stage, steps=steps, statistics=sampling[epoch]) for epoch in range(epochs)]
    if not any(updates):
        raise ValueError('No replay provided eligible training supervision for this run')
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as temp:
        staged = Path(temp.name)
    try:
        trainer.save(staged)
        if staged.stat().st_size == 0:
            raise ValueError('Trainer.save(path) must write its checkpoint into the supplied file')
        publish_file(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return dict(protocol='AFRTrack-fixed-mix-v5', rate_denominator='T-1', stage=stage, seed=seed, epochs=epochs, replays_per_epoch=replays_per_epoch, steps=steps,
                optimizer_calls_per_epoch=updates, sampling_per_epoch=sampling, output=str(output))
