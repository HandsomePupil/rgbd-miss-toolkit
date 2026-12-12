"""Offline entry point for the RGB-D missing-modality benchmark."""
import argparse
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from .availability import load_release, verify_release
from .datasets import DATASETS, DiskSequence, ScoringSequence, load_sources
from .evaluation import run_sequence
from .metrics import EVALUATORS, score_results
from .results import export_vot, save_trajectory
from .training import STAGES, draw_replay
from .validation import validation_plan


def _json(value, output=None):
    content = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    if output is None:
        print(content.decode('utf-8').rstrip())
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('xb') as stream:
            stream.write(content)
        print(f'{output}  sha256={sha256(content).hexdigest()}')


def _cli():
    p = argparse.ArgumentParser(prog='python -m rgbd_miss', description=__doc__)
    cmds = p.add_subparsers(dest='command', required=True)
    verify = cmds.add_parser('verify', help='Check packaged hashes and regenerate every mask offline')
    verify.add_argument('--dataset', choices=DATASETS)
    verify.add_argument('--protocol', choices=('v4', 'v5'), default='v5')
    frozen = cmds.add_parser('verify-splits', help='Verify frozen ordered lists without the raw dataset')
    frozen.add_argument('--directory', type=Path, required=True)
    frozen.add_argument('--sha256', help='Published SHA-256 of split_manifest.json')
    train = cmds.add_parser('train', help='Train a third-party model on observed-only causal replays')
    train.add_argument('--config', required=True, type=Path, help='Dataset roots and ordered split lists')
    train.add_argument('--trainer', required=True, help='Python module:factory(stage=..., seed=..., checkpoint=...)')
    train.add_argument('--checkpoint', type=Path, help='Optional starting weights for the adapter to load')
    train.add_argument('--output', required=True, type=Path, help='New final checkpoint file')
    train.add_argument('--epochs', required=True, type=int)
    train.add_argument('--replays-per-epoch', required=True, type=int, help='Number of sampling opportunities')
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--stage', choices=STAGES, default='A')
    train.add_argument('--steps', type=int, default=8, help='Prediction frames after initialization')
    for name in ('audit-splits', 'freeze-splits', 'train-plan', 'validation-plan'):
        sub = cmds.add_parser(name)
        sub.add_argument('--config', type=Path, required=True)
        if name == 'audit-splits':
            sub.add_argument('--inspect-files', action='store_true')
        elif name == 'freeze-splits':
            sub.add_argument('--output', type=Path, required=True, help='New portable split directory')
        else:
            sub.add_argument('--seed', type=int, default=42)
            if name == 'train-plan':
                sub.add_argument('--epoch', type=int, default=0)
                sub.add_argument('--index', type=int, default=0)
                sub.add_argument('--steps', type=int, default=8)
                sub.add_argument('--stage', choices=STAGES, default='A')
            else:
                sub.add_argument('--panel-size', type=int, default=20)
                sub.add_argument('--output', required=True, type=Path)
    for name in ('run', 'score', 'export-vot'):
        sub = cmds.add_parser(name)
        sub.add_argument('--dataset', choices=DATASETS, required=True)
        sub.add_argument('--protocol', choices=('v4', 'v5'), default='v5')
        sub.add_argument('--results', type=Path, required=True)
        if name != 'export-vot':
            sub.add_argument('--root', required=True, type=Path, help='Original test split directory')
            sub.add_argument('--presence-file', help='Optional per-sequence file: 1 visible, 0 absent, -1 unknown')
        if name == 'run':
            sub.add_argument('--condition', choices=('both', 'missing', 'complete'), default='both')
            sub.add_argument('--sequence', help='Run a single test sequence by its exact ID')
            sub.add_argument('--native-file', help='Optional per-sequence acquisition mask CSV')
            sub.add_argument('--tracker', required=True, help='Importable tracker factory, e.g. my_adapter:make_tracker')
            sub.add_argument('--checkpoint', type=Path,
                             help='Pass this weights file to the tracker factory as checkpoint=path')
            sub.add_argument('--tracker-id', required=True, help='Identity including configuration and weights')
        else:
            sub.add_argument('--condition', choices=('missing', 'complete'), default='missing')
            sub.add_argument('--output', type=Path, required=(name == 'export-vot'))
            if name == 'score':
                sub.add_argument('--evaluator', choices=EVALUATORS, default='vot-lt',
                                 help='VOT-LT (default) or the v0.3.1 diagnostic grid')
    return p


def main(argv=None):
    parser = _cli()
    args = parser.parse_args(argv)
    if args.command == 'train':
        from .train_loop import train
        module, sep, factory = args.trainer.partition(':')
        if not sep or not module or not factory:
            parser.error('Use --trainer module:factory')
        _json(train(args.config, getattr(import_module(module), factory), output=args.output, epochs=args.epochs,
                    replays_per_epoch=args.replays_per_epoch, seed=args.seed, stage=args.stage,
                    steps=args.steps, checkpoint=args.checkpoint))
        return
    if args.command == 'verify':
        _json({name: verify_release(name, protocol=args.protocol) for name in ((args.dataset,) if args.dataset else DATASETS)})
        return
    if args.command == 'verify-splits':
        from .splits import verify_frozen
        _json(verify_frozen(args.directory, expected_manifest_sha256=args.sha256))
        return
    if args.command in ('audit-splits', 'freeze-splits'):
        from .splits import audit_training, freeze_training
        if args.command == 'audit-splits':
            _json(audit_training(args.config, inspect_files=args.inspect_files))
        else:
            freeze_training(args.config, args.output)
            print(args.output / 'split_manifest.json')
        return
    if args.command in ('train-plan', 'validation-plan'):
        sources = load_sources(args.config)
        if args.command == 'validation-plan':
            _json(validation_plan(sources['validation'], seed=args.seed, panel_size=args.panel_size), args.output)
        else:
            if min(args.index, args.epoch) < 0:
                parser.error('epoch and index must be nonnegative')
            replay = draw_replay(sources['train'], seed=args.seed, epoch=args.epoch, index=args.index,
                                 stage=args.stage, steps=args.steps)
            _json(asdict(replay) if replay is not None else None)
        return

    manifest = load_release(args.dataset, protocol=args.protocol)
    complete = args.condition == 'complete'
    if args.command == 'export-vot':
        export_vot(manifest, args.results, args.output, complete=complete)
        print(args.output)
        return

    def get_record(sid):
        source = ScoringSequence if args.command == 'score' else DiskSequence
        return source.open(args.root, args.dataset, sid, split='test',
                           presence_file=args.presence_file, native_file=getattr(args, 'native_file', None))

    if args.command == 'score':
        from .results import _directory
        if args.output and args.output.resolve().parent == _directory(
                args.results, manifest.dataset, complete, manifest.protocol).resolve():
            parser.error('Save the score report outside the trajectory directory')
        _json(score_results(manifest, args.results, get_record, complete=complete,
                            evaluator=args.evaluator), args.output)
        return
    module, sep, factory = args.tracker.partition(':')
    if not sep or not module or not factory:
        parser.error('Use --tracker module:factory')
    make_tracker = getattr(import_module(module), factory)
    if args.sequence and args.sequence not in manifest.sequence_ids:
        parser.error(f'Unknown test sequence {args.sequence!r}')
    checkpoint_digest = None
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.resolve(strict=True)
        with checkpoint.open('rb') as stream:
            digest = sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        checkpoint_digest = digest.hexdigest()
        make_tracker = partial(make_tracker, checkpoint=checkpoint)
    for sid in ((args.sequence,) if args.sequence else manifest.sequence_ids):
        record = get_record(sid)
        record.check_files(manifest.frame_count(sid))
        for control in ((False, True) if args.condition == 'both' else (complete,)):
            trajectory = run_sequence(manifest, sid, record, make_tracker, complete=control, tracker_id=args.tracker_id)
            if checkpoint_digest is not None:
                trajectory['checkpoint_sha256'] = checkpoint_digest
            print(save_trajectory(args.results, trajectory), flush=True)


if __name__ == '__main__':
    main()
