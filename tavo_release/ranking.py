from __future__ import annotations
import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from .protocol import METHODS

def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def normalized_ranks(ids, *, utilities=None, prefix=None):

    if not ids or len(ids) != len(set(ids)):
        raise ValueError('source IDs must be nonempty and unique')
    if (utilities is None) == (prefix is None):
        raise ValueError('provide exactly one of utilities or ordered prefix')
    n = len(ids)
    if utilities is not None:
        if set(utilities) != set(ids) or not np.isfinite(list(utilities.values())).all():
            raise ValueError('utilities must cover the full source pool with finite values')
        from scipy.stats import rankdata
        ranks = rankdata(-np.asarray([utilities[i] for i in ids]), method='average')
    else:
        if len(prefix) != len(set(prefix)) or not set(prefix).issubset(ids):
            raise ValueError('invalid greedy prefix')
        rank = {key: j + 1 for j, key in enumerate(prefix)}
        ranks = np.asarray([rank.get(key, (len(prefix) + 1 + n) / 2) for key in ids])
    vals = (n - ranks) / (n - 1) if n > 1 else np.ones(1)
    return {key: float(vals[j]) for j, key in enumerate(ids)}

def greedy_facility(similarity, budget, cap=None):
    n = len(similarity)
    covered, selected = np.zeros(n), []
    for _ in range(budget):
        new = np.maximum(covered[:, None], similarity)
        if cap is not None:
            new = np.minimum(new, cap[:, None])
        gains = (new - covered[:, None]).sum(0)
        gains[selected] = -np.inf
        idx = int(np.argmax(gains))
        selected.append(idx)
        covered = new[:, idx]
    return selected

def farthest_first(x, budget, first):
    selected = [int(first)]
    nearest = np.sum((x - x[first]) ** 2, axis=1)
    while len(selected) < budget:
        nearest[selected] = -np.inf
        idx = int(np.argmax(nearest))
        selected.append(idx)
        nearest = np.minimum(nearest, np.sum((x - x[idx]) ** 2, axis=1))
    return selected

def gradmatch(g, target, budget):
    g = unit(g)
    target = unit(np.asarray(target).reshape(1, -1))[0]
    residual, selected = target.copy(), []
    for _ in range(budget):
        corr = g @ residual
        corr[selected] = -np.inf
        selected.append(int(np.argmax(corr)))
        weights, _ = nnls(g[selected].T, target, maxiter=max(1000, 10 * len(selected)))
        residual = target - weights @ g[selected]
    return selected

def medical_criteria(ids, pool_features, query_features, pool_gradients, query_gradients, budget, seed=2026):
    if not 1 <= budget <= len(ids):
        raise ValueError('budget must be between 1 and source pool size')
    order = np.argsort(np.asarray(ids))
    ids = [ids[i] for i in order]
    features = np.asarray(pool_features, dtype=np.float64)[order]
    gradients = np.asarray(pool_gradients, dtype=np.float64)[order]
    qf, qg = np.asarray(query_features), np.asarray(query_gradients)
    for array in (features, gradients, qf, qg):
        if array.ndim != 2 or not len(array) or not np.isfinite(array).all():
            raise ValueError('evidence must be nonempty finite matrices')
    if len(features) != len(ids) or len(gradients) != len(ids):
        raise ValueError('evidence IDs/rows mismatch')
    xf, xg = unit(features), unit(gradients)
    from scipy.special import softmax
    grad_sim = xg @ unit(qg).T
    raw = {'rds': dict(utilities=dict(zip(ids, (xf @ unit(qf).T).max(axis=1).tolist()))),
           'less': dict(utilities=dict(zip(ids, (softmax(20 * grad_sim, axis=1) * grad_sim).sum(axis=1).tolist())))}
    sim = np.maximum(0., xf @ xf.T)
    cap = np.maximum(0., xf @ unit(qf).T).max(axis=1)
    native = {'orient': greedy_facility(sim, budget, cap),
              'gradmatch': gradmatch(gradients, qg.mean(0), budget)}
    distance = cdist(gradients, gradients)
    native['craig'] = greedy_facility(distance.max() - distance, budget)
    km = KMeans(n_clusters=budget, random_state=seed, n_init=10).fit(features)
    centers = sorted(range(budget), key=lambda k: tuple(km.cluster_centers_[k]))
    chosen = []
    for k in centers:
        d = np.sum((features - km.cluster_centers_[k]) ** 2, axis=1)
        d[chosen] = np.inf
        chosen.append(int(np.argmin(d)))
    native['kmeans'] = chosen
    native['kcenter'] = farthest_first(features, budget, int(np.argmin(np.sum((features - features.mean(0)) ** 2, axis=1))))
    native['diversity'] = farthest_first(features, budget, int(np.random.default_rng(seed).integers(len(ids))))
    for name, indices in native.items():
        raw[name] = {'prefix': [ids[i] for i in indices]}
    ranked = {name: normalized_ranks(ids, **raw[name]) for name in METHODS}
    return {'source_ids': ids, 'methods': list(METHODS), 'raw': raw, 'rankings': ranked,
            'adapter_parameters': {'rds': 'max target-train cosine', 'less': 'softmax(beta=20) weighted target-train head-gradient cosine',
             'orient': 'FLMI; nonnegative cosine; eta=1', 'gradmatch': 'OMP with nonnegative refit',
             'craig': 'facility location on max-distance minus gradient Euclidean distance',
             'kmeans': 'n_init=10; unique nearest centroids; lexicographic centroid order',
             'kcenter': 'farthest-first; mean-nearest initial case',
             'diversity': 'farthest-first; seeded initial case', 'seed': seed}}
