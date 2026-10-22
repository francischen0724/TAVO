from __future__ import annotations
import hashlib
import json
from copy import deepcopy
from pathlib import Path
import yaml

METHODS = ('rds', 'less', 'orient', 'gradmatch', 'craig', 'kmeans', 'kcenter', 'diversity')
SPLIT_SEED = 2026
BUDGETS = (50, 150, 250, 500)
SPLIT_COUNTS = {
    'brats': {'C4': (10, 5, 15, 1221), 'C5': (12, 10, 25, 1204),
              'TCGA_LGG': (15, 10, 40, 1186), 'TCGA_GBM': (27, 15, 60, 1149)},
    'mamamia': {'NACT': (13, 6, 45, 1442), 'ISPY1': (34, 17, 120, 1335),
                'DUKE': (58, 25, 208, 1215), 'ISPY2': (196, 28, 756, 526)},
}
SEARCH = dict(generations=12, popsize=20, mu=10, sigma0=0.30, refine_topk=8,
              coarse_steps=500, refine_steps=1500, coarse_seeds=[0], refine_seeds=[0, 1, 2],
              seed=0, validation='full_target_val', checkpoint='final')
TRAINING = {
    'brats': dict(epochs=20, batch_size=4, lr=1e-4, weight_decay=1e-5,
                  optimizer='adamw', scheduler='cosine', eta_min=1e-6, image_size=512, skip_empty_train=True),
    'mamamia': dict(epochs=100, batch_size=16, lr=1e-2, weight_decay=3e-5,
                    optimizer='sgd', momentum=0.99, nesterov=True, scheduler='poly',
                    iterations_per_epoch=250, validation_iterations=50,
                    oversample_foreground_percent=0.33, deep_supervision=True),
    'officehome': dict(epochs=30, batch_size=64, lr=3e-4, weight_decay=1e-4,
                       optimizer='adamw', scheduler='cosine', eta_min=0., image_size=224),
}

def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict) or cfg.get('dataset') not in TRAINING:
        raise ValueError('config must declare dataset: brats, mamamia, or officehome')
    cfg = deepcopy(cfg)
    cfg['_config_path'], cfg['_base'] = str(path), str(path.parent)
    cfg['training'] = {**TRAINING[cfg['dataset']], **cfg.get('training', {})}
    cfg['search'] = {**SEARCH, **cfg.get('search', {})}
    cfg.setdefault('init_seed', 2026)
    cfg.setdefault('seeds', [0, 1, 2])
    cfg.setdefault('device', 'cuda')
    cfg.setdefault('num_workers', 0)
    if not cfg.get('engineering_test', False):
        if cfg['training'] != TRAINING[cfg['dataset']] or cfg['search'] != SEARCH:
            raise ValueError('camera-ready hyperparameters must match protocol.py; use engineering_test only for explicit synthetic/debug runs')
        if not cfg.get('strict_paper_splits', True):
            raise ValueError('paper runs require strict_paper_splits')
    return cfg

def resolve(cfg, value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (Path(cfg.get('_base', '.')) / p).resolve()

def read_manifest(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    values = [x.strip() for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f'empty or duplicate entries in {p}')
    return values

def identity(item, dataset):
    return item.rsplit(' ', 1)[0] if dataset == 'officehome' else item

def splits_for(cfg, *, include_test=True):
    root = resolve(cfg, cfg['split_dir'])
    names = ['source_pool', 'target_train', 'target_val'] + (['target_test'] if include_test else [])
    result = {name: read_manifest(root / (name + '.txt')) for name in names}
    seen = set()
    for name, rows in result.items():
        ids = [identity(x, cfg['dataset']) for x in rows]
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f'duplicate cases or split overlap in {name}')
        seen.update(ids)
    if cfg.get('strict_paper_splits', True) and cfg['dataset'] in SPLIT_COUNTS:
        expected = SPLIT_COUNTS[cfg['dataset']][cfg['target']]
        for name, count in zip(('target_train', 'target_val', 'target_test', 'source_pool'), expected):
            if name in result and len(result[name]) != count:
                raise ValueError(f'{name}: expected paper count {count}, got {len(result[name])}')
    if cfg.get('strict_paper_splits', True) and cfg['dataset'] == 'officehome':
        from collections import Counter
        for name, required in [('target_train', 3), ('target_val', 2), ('source_pool', None)]:
            counts = Counter(int(x.rsplit(' ', 1)[1]) for x in result[name])
            if set(counts) != set(range(65)) or (required and set(counts.values()) != {required}):
                raise ValueError(f'OfficeHome {name}: expected 65 classes and {required or "nonzero"} examples per class')
    return result

def selected_cases(cfg, selection, splits):
    if selection == 'full':
        return list(splits['source_pool'])
    if selection == 'target-only':
        return []
    rows = read_manifest(resolve(cfg, selection))
    if not set(rows).issubset(splits['source_pool']):
        raise ValueError('selected source manifest contains cases outside source_pool')
    return rows


def evidence_signature(cfg):
    fields = {k: cfg.get(k) for k in ('dataset', 'target', 'init_seed', 'training', 'gradient_dimension',
        'brats_raw_label4', 'num_classes', 'engineering_test', 'random_initialization_for_test')}
    for key in ('pretrained_weights', 'plans', 'dataset_json'):
        if cfg.get(key):
            fields[key] = digest_file(resolve(cfg, cfg[key]))
    fields['format'] = 'case-evidence-v2-per-image-dice-resnet-v2'
    return digest_object(fields)
