from __future__ import annotations
from pathlib import Path
import numpy as np
from .common import read_json, write_json, write_lines
from .protocol import METHODS, SEARCH

METHODS_8D = METHODS

def rank_normalize(scores):
    from .ranking import normalized_ranks
    return normalized_ranks(sorted(scores), utilities=scores)

def align_score_dicts(score_dicts):
    if not score_dicts:
        raise ValueError('no score dictionaries')
    ids = set(next(iter(score_dicts.values())))
    if not ids or any(set(d) != ids for d in score_dicts.values()):
        raise ValueError('criteria must cover the identical full source pool; missing cases cannot be discarded')
    if any(not np.isfinite(list(d.values())).all() for d in score_dicts.values()):
        raise ValueError('criterion scores must be finite')
    return {name: {key: float(d[key]) for key in sorted(ids)} for name, d in score_dicts.items()}

def project_simplex(values):
    z = np.asarray(values, dtype=float)
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError('weights must be a finite vector')
    z = np.maximum(z, 0.)
    return z / z.sum() if z.sum() else np.ones(len(z)) / len(z)

def fuse_scores(score_dicts, weights):
    scores = align_score_dicts(score_dicts)
    w = project_simplex(weights)
    if len(w) != len(scores):
        raise ValueError('weight dimension does not match criteria')
    return {key: float(sum(w[i] * d[key] for i, d in enumerate(scores.values())))
            for key in next(iter(scores.values()))}

def select_topk(scores, k, classes=None):
    if k < 1:
        raise ValueError('budget must be positive')
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    if classes is None:
        if k > len(ordered):
            raise ValueError('source pool is smaller than budget')
        return ordered[:k]
    if set(classes) != set(scores):
        raise ValueError('class labels must cover every source item')
    selected = []
    for label in sorted(set(classes.values())):
        group = [key for key in ordered if classes[key] == label]
        if len(group) < k:
            raise ValueError(f'class {label} has fewer than {k} source images')
        selected.extend(group[:k])
    return selected

def load_score_jsons(score_paths, normalize=True):
    loaded = align_score_dicts({name: read_json(path) for name, path in score_paths.items()})
    return {n: rank_normalize(d) for n, d in loaded.items()} if normalize else loaded

def write_selection(score_paths, weights, budget, output, normalize=True):
    selected = select_topk(fuse_scores(load_score_jsons(score_paths, normalize), weights), budget)
    write_lines(output, selected)
    return selected

def search_rankings(scores, budget, evaluator, output_dir, *, settings=None, classes=None):

    import cma
    settings = {**SEARCH, **(settings or {})}
    scores = align_score_dicts(scores)
    dim = len(scores)
    if evaluator is None:
        raise ValueError('TAVO search requires a real target-validation evaluator')
    if not 1 <= settings['mu'] <= settings['popsize'] or settings['refine_steps'] <= settings['coarse_steps']:
        raise ValueError('invalid CMA parent count or proxy horizons')
    if settings['refine_topk'] < 1 or not settings['coarse_seeds'] or not settings['refine_seeds']:
        raise ValueError('refinement and seed sets must be nonempty')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'evaluations.json').exists():
        raise FileExistsError(f'search output already exists: {out}; use a new run directory')
    evaluations = []

    def evaluate(w, stage):
        w = project_simplex(w)
        selected = select_topk(fuse_scores(scores, w), budget, classes)
        index = len(evaluations)
        seeds = settings['coarse_seeds'] if stage == 'coarse' else settings['refine_seeds']
        steps = settings['coarse_steps'] if stage == 'coarse' else settings['refine_steps']
        metrics = {}
        for seed in seeds:
            run = out / f'{index:04d}_{stage}' / f'seed{seed}'
            run.mkdir(parents=True, exist_ok=True)
            value = float(evaluator(selected, steps, int(seed), run))
            if not np.isfinite(value):
                raise ValueError(f'nonfinite validation utility for {run}')
            metrics[str(seed)] = value
        record = dict(index=index, stage=stage, weights=w.tolist(), selected=selected,
                      steps=steps, seeds=metrics, score=float(np.median(list(metrics.values()))))
        evaluations.append(record)
        write_json(out / 'evaluations.json', evaluations)
        return record

    for w in [*np.eye(dim), np.ones(dim) / dim]:
        evaluate(w, 'coarse')

    sampling_rng = np.random.RandomState(int(settings['seed']) + 1)
    es = cma.CMAEvolutionStrategy(np.ones(dim) / dim, settings['sigma0'],
        {'popsize': settings['popsize'], 'CMA_mu': settings['mu'],
         'seed': int(settings['seed']) + 1, 'randn': sampling_rng.randn,
         'verbose': -9, 'verb_log': 0})

    for _ in range(settings['generations']):
        raw = es.ask()
        fitness = [evaluate(z, 'coarse')['score'] for z in raw]
        es.tell(raw, [-v for v in fitness])
    seen, refined = set(), []
    for record in sorted(evaluations.copy(), key=lambda r: (-r['score'], r['index'])):
        key = tuple(np.round(record['weights'], 12))
        if key in seen:
            continue
        seen.add(key)
        refined.append(evaluate(record['weights'], 'refine'))
        if len(refined) == settings['refine_topk']:
            break
    best = max(refined, key=lambda r: (r['score'], -r['index']))
    write_lines(out / f'selection_{budget}.txt', best['selected'])
    result = dict(best=best, settings=settings, methods=list(scores), budget=budget,
                  candidate_training_runs=sum(len(r['seeds']) for r in evaluations),
                  coarse_evaluations=sum(r['stage'] == 'coarse' for r in evaluations),
                  refinement_evaluations=len(refined), status='completed')
    write_json(out / 'search.json', result)
    return result

def run_score_file_search(score_paths, budget, output_dir, *, evaluator=None, settings=None, **kwargs):
    if evaluator is None:
        raise ValueError('score-only optimization is not TAVO; provide --config and a real proxy evaluator')
    return search_rankings(load_score_jsons(score_paths), budget, evaluator, output_dir, settings=settings)
