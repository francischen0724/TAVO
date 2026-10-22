import numpy as np
from scipy.special import softmax
from .ranking import medical_criteria, unit, greedy_facility, normalized_ranks
from .matrix import OFFICEHOME_SCORE_METHODS_8D


def moment_greedy(source, query, budget):
    x, q = unit(source), unit(query).mean(0)
    q /= max(np.linalg.norm(q), 1e-12)
    selected, total = [], np.zeros(x.shape[1])
    for k in range(budget):
        distance = np.sum(((total + x) / (k + 1) - q) ** 2, axis=1)
        distance[selected] = np.inf
        idx = int(np.argmin(distance))
        selected.append(idx)
        total += x[idx]
    return selected


def glister_head(features, labels, source_gradients, weight, bias, budget, lr):

    theta = np.concatenate([weight.ravel(), bias])
    selected, total = [], np.zeros_like(theta)
    for _ in range(budget):
        updated = theta - lr * total / max(1, len(selected))
        w, b = updated[:weight.size].reshape(weight.shape), updated[weight.size:]
        error = softmax(features @ w.T + b, axis=1)
        error[np.arange(len(labels)), labels] -= 1
        gradient = np.concatenate([(error.T @ features / len(features)).ravel(), error.mean(0)])
        gains = source_gradients @ gradient
        gains[selected] = -np.inf
        pick = int(np.argmax(gains))
        selected.append(pick)
        total += source_gradients[pick]
    return selected


def classification_criteria(a, budget, seed, lr):
    ids, qids = a['source_ids'].tolist(), a['query_ids'].tolist()
    labels = np.array([int(i.rsplit(' ', 1)[1]) for i in ids])
    qlabels = np.array([int(i.rsplit(' ', 1)[1]) for i in qids])
    methods = list(OFFICEHOME_SCORE_METHODS_8D)
    ranked, raw = {m: {} for m in methods}, {m: {} for m in methods}
    for label in sorted(set(labels)):
        ix, qx = np.flatnonzero(labels == label), np.flatnonzero(qlabels == label)
        source = [ids[i] for i in ix]
        f, qf = a['pool_features'][ix], a['query_features'][qx]
        g, qg = a['pool_gradients'][ix], a['query_gradients'][qx]
        common = medical_criteria(source, unit(f), unit(qf), g, qg, budget, seed)
        prefixes = {m: common['raw'][m]['prefix'] for m in ('kmeans', 'kcenter', 'craig')}
        prefixes['facilitylocation'] = [source[i] for i in greedy_facility(np.maximum(0., unit(f) @ unit(f).T), budget)]
        prefixes['orient'] = [source[i] for i in greedy_facility(np.maximum(0., unit(g) @ unit(g).T), budget,
            np.maximum(0., unit(g) @ unit(qg).T).max(1))]
        prefixes['targetmmd'] = [source[i] for i in moment_greedy(f, qf, budget)]
        prefixes['targetgradmatch'] = [source[i] for i in moment_greedy(g, qg, budget)]
        prefixes['glister'] = [source[i] for i in glister_head(qf, qlabels[qx], g,
            a['classifier_weight'], a['classifier_bias'], budget, lr)]
        for m in methods:
            ranked[m].update(normalized_ranks(source, prefix=prefixes[m]))
            raw[m][str(label)] = prefixes[m]
    return dict(source_ids=ids, methods=methods, rankings=ranked, raw=raw,
        adapter_parameters=dict(normalization='within class', query='target_train',
            glister='one-step head update; refresh query gradient each selection', glister_lr=lr,
            targetmmd='greedy feature mean matching', targetgradmatch='greedy gradient mean matching',
            orient='gradient FLMI, eta=1', seed=seed))
