from __future__ import annotations
import csv
import json
import random
from pathlib import Path
import numpy as np
from .protocol import SPLIT_COUNTS, SPLIT_SEED, METHODS, resolve, splits_for, digest_object, digest_file, selected_cases, evidence_signature
from .common import write_json, write_lines
from .tavo import search_rankings, select_topk


def create_splits(dataset, target, mapping, output):

    output = Path(output)
    if output.exists():
        raise FileExistsError('split directory already exists; manifests are immutable')
    with Path(mapping).open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'case_id', 'domain'}.issubset(rows[0]):
        raise ValueError('domain CSV must contain case_id,domain (and label for OfficeHome)')
    ids = [r['case_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate case IDs in domain mapping')
    rng = random.Random(SPLIT_SEED)
    source = sorted([r for r in rows if r['domain'] != target], key=lambda r: r['case_id'])
    held = sorted([r for r in rows if r['domain'] == target], key=lambda r: r['case_id'])
    if not held or not source:
        raise ValueError('target or source domain empty')
    if dataset == 'officehome':
        splits = dict(source_pool=[r['case_id'] + ' ' + r['label'] for r in source], target_train=[], target_val=[], target_test=[])
        labels = sorted(set(r['label'] for r in held), key=int)
        if labels != [str(i) for i in range(65)]:
            raise ValueError('OfficeHome requires labels 0..64')
        for label in labels:
            group = [r['case_id'] + ' ' + label for r in held if r['label'] == label]
            if len(group) <= 5:
                raise ValueError(f'insufficient target images in class {label}')
            rng.shuffle(group)
            for name, values in zip(('target_train', 'target_val', 'target_test'), (group[:3], group[3:5], group[5:])):
                splits[name].extend(values)
    else:
        ntr, nv, nt, ns = SPLIT_COUNTS[dataset][target]
        if len(held) != ntr + nv + nt or len(source) != ns:
            raise ValueError(f'case counts differ from paper: target={len(held)}, source={len(source)}; expected {ntr+nv+nt}, {ns}')
        held = [r['case_id'] for r in held]
        rng.shuffle(held)
        splits = dict(source_pool=[r['case_id'] for r in source], target_train=held[:ntr],
                      target_val=held[ntr:ntr+nv], target_test=held[ntr+nv:])
    for name, values in splits.items():
        write_lines(output / (name + '.txt'), sorted(values))
    provenance = dict(seed=SPLIT_SEED, mapping_sha256=digest_file(mapping),
        manifest_sha256={k: digest_file(output / (k + '.txt')) for k in splits},
        note='Regenerated from supplied metadata. Import archived experiment manifests for exact historical reproduction.')
    write_json(output / 'provenance.json', provenance)
    return {k: len(v) for k, v in splits.items()}


def load_evidence(cfg, path):
    splits = splits_for(cfg, include_test=False)
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    meta = json.loads(str(arrays['metadata']))
    if meta['dataset'] != cfg['dataset'] or meta['target'] != cfg['target']:
        raise ValueError('evidence dataset/target does not match configuration')
    if meta['split_sha256'] != digest_object(splits):
        raise ValueError('stale evidence: split manifests changed')
    if meta.get('configuration_sha256') != evidence_signature(cfg):
        raise ValueError('stale evidence: model, preprocessing, or warm-up configuration changed')
    if sorted(arrays['source_ids'].tolist()) != sorted(splits['source_pool']) or sorted(arrays['query_ids'].tolist()) != sorted(splits['target_train']):
        raise ValueError('evidence IDs do not match source pool / target TRAINING support')
    if meta.get('engineering_test', False) != cfg.get('engineering_test', False):
        raise ValueError('synthetic evidence cannot be used in a paper run')
    return arrays, meta


def score(cfg, evidence, budget, output):
    from .ranking import medical_criteria
    arrays, meta = load_evidence(cfg, evidence)
    if cfg['dataset'] == 'officehome':
        from .classification_ranking import classification_criteria
        result = classification_criteria(arrays, budget, cfg['init_seed'], cfg['training']['lr'])
    else:
        result = medical_criteria(arrays['source_ids'].tolist(), arrays['pool_features'], arrays['query_features'],
            arrays['pool_gradients'], arrays['query_gradients'], budget, cfg['init_seed'])
    result.update(budget=budget, evidence_metadata=meta, evidence_sha256=digest_file(evidence))
    if Path(output).exists():
        raise FileExistsError(output)
    write_json(output, result)
    return result


def load_rankings(cfg, path, budget):
    result = json.loads(Path(path).read_text())
    splits = splits_for(cfg, include_test=False)
    meta = result['evidence_metadata']
    if result['budget'] != budget or meta['dataset'] != cfg['dataset'] or meta['target'] != cfg['target']:
        raise ValueError('rankings belong to a different budget/dataset/target')
    if meta['split_sha256'] != digest_object(splits):
        raise ValueError('stale rankings: split manifests changed')
    if meta.get('configuration_sha256') != evidence_signature(cfg):
        raise ValueError('stale rankings: evidence configuration changed')
    from .matrix import OFFICEHOME_SCORE_METHODS_8D
    methods = OFFICEHOME_SCORE_METHODS_8D if cfg['dataset'] == 'officehome' else METHODS
    if result['methods'] != list(methods):
        raise ValueError('criterion order does not match the dataset')
    scores = {m: result['rankings'][m] for m in result['methods']}
    if any(set(d) != set(splits['source_pool']) for d in scores.values()):
        raise ValueError('rankings must cover the entire source pool')
    if meta.get('engineering_test', False) != cfg.get('engineering_test', False):
        raise ValueError('synthetic rankings cannot be used in a paper run')
    return scores, splits


def search(cfg, rankings, budget, output):
    from .runtime import train
    scores, splits = load_rankings(cfg, rankings, budget)
    classes = {i: int(i.rsplit(' ', 1)[1]) for i in splits['source_pool']} if cfg['dataset'] == 'officehome' else None
    initial_hashes = set()
    def evaluate(selected, steps, seed, run):
        result = train(cfg, splits['target_train'] + selected, splits['target_val'], run, seed, steps=steps)
        initial_hashes.add(result['initial_hash'])
        if len(initial_hashes) != 1:
            raise RuntimeError('candidate initialization changed across proxy runs')
        return result['utility']
    result = search_rankings(scores, budget, evaluate, output, settings=cfg['search'], classes=classes)
    result['initial_hash'] = next(iter(initial_hashes))
    result['rankings_sha256'] = digest_file(rankings)
    write_json(Path(output) / 'search.json', result)
    return result


def baseline(cfg, method, budget, output, rankings=None, seed=0):
    splits = splits_for(cfg, include_test=False)
    classes = {i: int(i.rsplit(' ', 1)[1]) for i in splits['source_pool']} if cfg['dataset'] == 'officehome' else None
    if method == 'random':
        rng = random.Random(seed)
        utility = {i: rng.random() for i in sorted(splits['source_pool'])}
    else:
        scores, _ = load_rankings(cfg, rankings, budget)
        utility = scores[method]
    chosen = select_topk(utility, budget, classes)
    if Path(output).exists():
        raise FileExistsError(output)
    write_lines(output, chosen)
    return {'selected': len(chosen), 'output': str(output)}


def final_train(cfg, selection, output, seeds=None, warmup=False, source_only=False):
    from .runtime import train
    splits = splits_for(cfg, include_test=False)
    source = selected_cases(cfg, 'full' if warmup else selection, splits)
    training_ids = source if source_only else source + splits['target_train']
    if not training_ids or (warmup and source_only):
        raise ValueError('invalid empty training set or source-only warm-up')
    seeds = [cfg['init_seed']] if warmup else (seeds or cfg['seeds'])
    return {seed: train(cfg, training_ids, splits['target_val'],
                       Path(output) / f'seed{seed}', seed, warmup=warmup) for seed in seeds}


def evaluate_checkpoint(cfg, checkpoint, split, output):
    import torch
    from .runtime import make_model, evaluate_model
    splits = splits_for(cfg, include_test=split == 'target_test')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    saved = state.get('config', {})
    if any(saved.get(key) != cfg.get(key) for key in ('dataset', 'target')):
        raise ValueError('checkpoint belongs to a different dataset or target')
    if state.get('evidence_signature') != evidence_signature(cfg):
        raise ValueError('checkpoint model/preprocessing configuration does not match evaluation config')
    if cfg['dataset'] == 'mamamia':
        from .nnunet_backend import build_trainer, full_validation
        import tempfile
        with tempfile.TemporaryDirectory(prefix='tavo_eval_') as temp:
            trainer = build_trainer(cfg, splits['target_train'], splits['target_val'], temp)
            trainer.network.load_state_dict(state['network_weights'], strict=True)
            result = full_validation(trainer, splits[split])
    else:
        model = make_model(cfg)
        model.load_state_dict(state['network_weights'], strict=True)
        result = evaluate_model(cfg, model, splits[split])
    result.update(split=split, checkpoint_sha256=digest_file(checkpoint))
    write_json(output, result)
    return result
