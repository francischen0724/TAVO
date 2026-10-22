from __future__ import annotations
import argparse
import json
from pathlib import Path
from .protocol import load_config, splits_for


def main(argv=None):
    p = argparse.ArgumentParser(prog='tavo')
    sub = p.add_subparsers(dest='command', required=True)
    split = sub.add_parser('split')
    split.add_argument('--dataset', choices=['brats', 'mamamia', 'officehome'], required=True)
    split.add_argument('--target', required=True)
    split.add_argument('--domain-csv', required=True)
    split.add_argument('--output', required=True)
    prepare = sub.add_parser('preprocess')
    for key in ('raw', 'preprocessed', 'results'):
        prepare.add_argument('--' + key, required=True)
    prepare.add_argument('--dataset-id', type=int, required=True)
    export = sub.add_parser('export-brats')
    export.add_argument('--preprocessed', required=True)
    export.add_argument('--output', required=True)
    for command in ('check', 'warmup', 'extract', 'score', 'search', 'select', 'train', 'evaluate'):
        cmd = sub.add_parser(command)
        cmd.add_argument('--config', required=True)
        if command != 'check':
            cmd.add_argument('--output', required=True)
        if command in ('extract', 'evaluate'):
            cmd.add_argument('--checkpoint', required=True)
        if command == 'score':
            cmd.add_argument('--evidence', required=True)
        if command in ('score', 'search', 'select'):
            cmd.add_argument('--budget', required=True, type=int)
        if command in ('search', 'select'):
            cmd.add_argument('--rankings', required=command == 'search')
        if command == 'select':
            cmd.add_argument('--method', required=True)
            cmd.add_argument('--seed', type=int, default=0)
        if command == 'train':
            cmd.add_argument('--selection', required=True, help='source manifest, full, or target-only')
            cmd.add_argument('--seeds', nargs='+', type=int)
            cmd.add_argument('--source-only', action='store_true', help='source-only ERM baseline; omit target training support')
        if command == 'evaluate':
            cmd.add_argument('--split', choices=['target_val', 'target_test'], default='target_test')
    smoke = sub.add_parser('smoke')
    smoke.add_argument('--output', required=True)
    smoke.add_argument('--device', default='cuda')
    real = sub.add_parser('verify-real', help='bounded real-data integration, not full paper reproduction')
    real.add_argument('--config', required=True)
    real.add_argument('--output', required=True)
    args = p.parse_args(argv)
    from . import workflow as w
    if args.command == 'split':
        result = w.create_splits(args.dataset, args.target, args.domain_csv, args.output)
    elif args.command == 'preprocess':
        from .preprocessing import preprocess
        result = preprocess(args.raw, args.preprocessed, args.results, args.dataset_id)
    elif args.command == 'export-brats':
        from .preprocessing import export_brats
        result = export_brats(args.preprocessed, args.output)
    elif args.command == 'smoke':
        from .smoke import run_smoke
        result = run_smoke(args.output, args.device)
    elif args.command == 'verify-real':
        from .smoke import run_real_smoke
        result = run_real_smoke(load_config(args.config), args.output)
    else:
        cfg = load_config(args.config)
        if args.command == 'check':
            result = dict(status='manifests_validated', counts={k: len(v) for k, v in splits_for(cfg).items()},
                          training=cfg['training'], search=cfg['search'])
        elif args.command in ('warmup', 'train'):
            selection = getattr(args, 'selection', 'full')
            if selection not in ('full', 'target-only'):
                selection = str(Path(selection).resolve())
            result = w.final_train(cfg, selection, args.output,
                getattr(args, 'seeds', None), warmup=args.command == 'warmup', source_only=getattr(args, 'source_only', False))
        elif args.command == 'extract':
            from .runtime import extract
            result = extract(cfg, splits_for(cfg, include_test=False), str(Path(args.checkpoint).resolve()), args.output)
        elif args.command == 'score':
            result = w.score(cfg, args.evidence, args.budget, args.output)
            result = dict(methods=result['methods'], budget=args.budget, output=args.output)
        elif args.command == 'search':
            result = w.search(cfg, args.rankings, args.budget, args.output)
        elif args.command == 'select':
            if args.method != 'random' and not args.rankings:
                p.error('--rankings is required for criterion selection')
            result = w.baseline(cfg, args.method, args.budget, args.output, args.rankings, args.seed)
        else:
            result = w.evaluate_checkpoint(cfg, args.checkpoint, args.split, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
