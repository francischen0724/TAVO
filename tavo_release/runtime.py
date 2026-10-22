from __future__ import annotations
import hashlib
import random
import re
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from .protocol import resolve, digest_file, digest_object, evidence_signature
from .common import write_json


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def state_digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class BraTSModel(nn.Module):

    def __init__(self, weights=None):
        super().__init__()
        import efficientvit.seg_model_zoo as zoo
        if hasattr(zoo, 'create_efficientvit_seg_model'):
            self.model = zoo.create_efficientvit_seg_model('efficientvit-seg-l1-ade20k',
                pretrained=weights is not None, weight_url=weights)
        else:
            self.model = zoo.create_seg_model('l1', dataset='ade20k',
                pretrained=weights is not None, weight_url=weights)
        old = self.model.backbone.stages[0].op_list[0].conv
        conv = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():
            conv.weight[:, :3].copy_(old.weight)
            conv.weight[:, 3].copy_(old.weight.mean(1))
        self.model.backbone.stages[0].op_list[0].conv = conv
        channels = self.model.backbone.stages[-1].op_list[-1].context_module.main.proj.conv.out_channels
        self.decoder = nn.Sequential(nn.Conv2d(channels, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.final_head = nn.Conv2d(128, 4, 1)

    def forward(self, x):
        z = list(self.model.backbone(x).values())[-1]
        self.evidence_features = z.mean((2, 3))
        z = F.interpolate(self.decoder(z), scale_factor=32, mode='bilinear', align_corners=False)
        return F.interpolate(self.final_head(z), x.shape[-2:], mode='bilinear', align_corners=False)


def segmentation_loss(logits, labels):
    ce = F.cross_entropy(logits, labels)
    prob = logits.softmax(1)
    target = F.one_hot(labels, logits.shape[1]).movedim(-1, 1).float()
    dims = (2, 3)
    dice = (2 * (prob * target).sum(dims) + 1e-5) / (prob.sum(dims) + target.sum(dims) + 1e-5)
    return .5 * ce + .5 * (1 - dice.mean())


@lru_cache(maxsize=4)
def slice_inventory(root_string):
    root = Path(root_string)
    index = root / 'slice_index.csv'
    if index.is_file():
        with index.open(newline='') as f:
            records = list(csv.DictReader(f))
        return [(root / 'imagesTr' / Path(r['image_path']).name,
                 root / 'labelsTr' / Path(r['label_path']).name, r['subject'],
                 bool(int(r['has_lesion']))) for r in records]
    rows = []
    for image in sorted((root / 'imagesTr').glob('*.npy')):
        case = re.sub(r'_slice\d+$', '', image.stem)
        label = root / 'labelsTr' / image.name
        alternative = root / 'labelsTr' / (image.stem + '_seg.npy')
        if not label.is_file() and alternative.is_file():
            label = alternative
        rows.append((image, label, case, None))
    return rows


class SliceData(Dataset):
    def __init__(self, cfg, cases, training=False):
        self.cfg, self.rows = cfg, []
        root = resolve(cfg, cfg['data_root'])
        allowed = set(cases)
        found = set()
        for image, label, case, foreground in slice_inventory(str(root)):
            if case not in allowed:
                continue
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError(label)
            found.add(case)
            if training and cfg['training'].get('skip_empty_train', True):
                if foreground is False or (foreground is None and not (np.load(label) > 0).any()):
                    continue
            self.rows.append((image, label, case))
        if found != allowed:
            raise ValueError(f'missing BraTS cases: {sorted(allowed - found)[:10]}')
        if not self.rows:
            raise ValueError('no usable BraTS slices')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, label, case = self.rows[index]
        x, y = np.load(image).astype('float32'), np.load(label).astype('int64')
        if x.ndim != 3 or x.shape[-1] != 4 or y.ndim != 2 or x.shape[:2] != y.shape:
            raise ValueError(f'expected H,W,4 image and H,W label: {image}')
        if self.cfg.get('brats_raw_label4', False):
            y[y == 4] = 3
        if not np.isfinite(x).all() or y.min() < 0 or y.max() > 3:
            raise ValueError(f'invalid image/labels: {image}')
        x = (x - x.min()) / max(float(x.max() - x.min()), 1e-8)
        size = self.cfg['training']['image_size']
        x = F.interpolate(torch.from_numpy(x).permute(2, 0, 1)[None], (size, size), mode='bilinear', align_corners=False)[0]
        y = F.interpolate(torch.from_numpy(y)[None, None].float(), (size, size), mode='nearest')[0, 0].long()
        return x, y, case


class ImageData(Dataset):
    def __init__(self, cfg, rows, training=False):
        from torchvision import transforms as T
        self.root, self.rows = resolve(cfg, cfg['data_root']), rows
        self.transform = T.Compose([T.Resize(256), T.RandomCrop(224) if training else T.CenterCrop(224),
            *([T.RandomHorizontalFlip()] if training else []), T.ToTensor(),
            T.Normalize([.485, .456, .406], [.229, .224, .225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        path, label = self.rows[index].rsplit(' ', 1)
        with Image.open(self.root / path) as image:
            x = self.transform(image.convert('RGB'))
        return x, int(label), self.rows[index]


def make_model(cfg):
    seed_all(cfg['init_seed'])
    smoke = cfg.get('engineering_test', False) and cfg.get('random_initialization_for_test', False)
    if cfg['dataset'] == 'brats':
        weights = cfg.get('pretrained_weights')
        if not weights and not smoke:
            raise ValueError('BraTS requires pretrained_weights pointing to the ADE20K L1 checkpoint')
        if weights:
            weights = str(resolve(cfg, weights))
            if not Path(weights).is_file():
                raise FileNotFoundError(weights)
        model = BraTSModel(weights)
    else:
        from torchvision.models import resnet50, ResNet50_Weights
        model = resnet50(weights=None if smoke else ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, cfg.get('num_classes', 65))
        def capture(module, inputs, output):
            model.evidence_features = output.flatten(1)
        model.avgpool.register_forward_hook(capture)
    return model.to(cfg['device'])


def make_data(cfg, cases, training=False):
    return SliceData(cfg, cases, training) if cfg['dataset'] == 'brats' else ImageData(cfg, cases, training)


def case_dice(pred, truth, dataset):
    regions = [(3,), (1, 3), (1, 2, 3)] if dataset == 'brats' else [(1,)]
    result = []
    for region in regions:
        p, t = np.isin(pred, region), np.isin(truth, region)
        den = int(p.sum() + t.sum())
        result.append(2 * float((p & t).sum()) / den if den else 1.)
    return result


@torch.no_grad()
def evaluate_model(cfg, model, cases):
    model.eval()
    loader = DataLoader(make_data(cfg, cases), batch_size=cfg['training']['batch_size'], shuffle=False,
                        num_workers=cfg['num_workers'])
    counts, correct, total = {}, 0, 0
    for x, y, ids in loader:
        prediction = model(x.to(cfg['device'])).argmax(1).cpu()
        if cfg['dataset'] == 'officehome':
            correct += int((prediction == y).sum())
            total += len(y)
        else:

            for p, t, key in zip(prediction.numpy(), y.numpy(), ids):
                values = counts.setdefault(key, np.zeros((3, 2), dtype=np.float64))
                for i, region in enumerate([(3,), (1, 3), (1, 2, 3)]):
                    a, b = np.isin(p, region), np.isin(t, region)
                    values[i] += [2 * (a & b).sum(), a.sum() + b.sum()]
    if cfg['dataset'] == 'officehome':
        return {'utility': correct / total, 'accuracy': correct / total, 'n_images': total}
    per_case = {k: np.divide(v[:, 0], v[:, 1], out=np.ones(3), where=v[:, 1] != 0).tolist() for k, v in counts.items()}
    return {'utility': float(np.mean(list(per_case.values()))), 'per_case_dice': per_case,
            'region_order': ['ET', 'TC', 'WT'], 'n_cases': len(per_case)}


def train_torch(cfg, train_cases, val_cases, output, seed, *, steps=None, warmup=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'final.pt').exists():
        raise FileExistsError(f'training already exists: {output}')
    model = make_model(cfg)
    initial_hash = state_digest(model)
    seed_all(seed)
    hp = cfg['training']
    loader = DataLoader(make_data(cfg, train_cases, True), batch_size=hp['batch_size'], shuffle=True,
                        num_workers=cfg['num_workers'], drop_last=False)
    epochs = 5 if warmup else hp['epochs']
    if cfg.get('engineering_test') and warmup:
        epochs = cfg.get('test_warmup_epochs', 1)
    total_steps = int(steps) if steps is not None else epochs * len(loader)
    if total_steps < 1:
        raise ValueError('training must perform at least one update')
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])


    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
        T_max=total_steps if steps is not None else epochs, eta_min=hp['eta_min'])
    loss_fn = segmentation_loss if cfg['dataset'] == 'brats' else F.cross_entropy
    iterator, history, best = iter(loader), [], -float('inf')
    model.train()
    for update in range(1, total_steps + 1):
        try:
            x, y, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y, _ = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x.to(cfg['device']))
        loss = loss_fn(logits, y.to(cfg['device']))
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite training loss')
        loss.backward()
        optimizer.step()
        if steps is not None or update % len(loader) == 0:
            scheduler.step()
        if update == 1 or update % 100 == 0 or update == total_steps:
            print(f'train update={update}/{total_steps} seed={seed} loss={float(loss.detach()):.6f}', flush=True)

        if steps is None and not warmup and (update % len(loader) == 0 or update == total_steps):
            metric = evaluate_model(cfg, model, val_cases)
            history.append(dict(update=update, loss=float(loss.detach()), **metric))
            if metric['utility'] > best:
                best = metric['utility']
                torch.save({'network_weights': model.state_dict(), 'initial_hash': initial_hash,
                            'updates': update, 'config': cfg, 'seed': seed, 'warmup': False,
                            'train_ids': train_cases, 'evidence_signature': evidence_signature(cfg)}, output / 'best.pt')
            model.train()
    final_hash = state_digest(model)
    torch.save({'network_weights': model.state_dict(), 'initial_hash': initial_hash, 'final_hash': final_hash,
                'updates': total_steps, 'config': cfg, 'seed': seed, 'warmup': warmup,
                'train_ids': train_cases, 'warmup_epochs': epochs if warmup and steps is None else None,
                'evidence_signature': evidence_signature(cfg)}, output / 'final.pt')
    metric = {} if warmup else evaluate_model(cfg, model, val_cases)
    result = dict(updates=total_steps, seed=seed, initial_hash=initial_hash, final_hash=final_hash,
                  checkpoint=str(output / 'final.pt'), history=history, **metric)
    write_json(output / 'training.json', result)
    return result


def train(cfg, train_cases, val_cases, output, seed, *, steps=None, warmup=False):
    if cfg['dataset'] == 'mamamia':
        from .nnunet_backend import train_native
        return train_native(cfg, train_cases, val_cases, output, seed, steps=steps, warmup=warmup)
    return train_torch(cfg, train_cases, val_cases, output, seed, steps=steps, warmup=warmup)


def countsketch(vector, dimension, seed):

    rng = np.random.default_rng(seed)
    bucket = rng.integers(dimension, size=len(vector))
    signs = rng.choice(np.array([-1., 1.]), size=len(vector))
    return np.bincount(bucket, weights=vector * signs, minlength=dimension).astype('float32')


def evidence_rows(cfg, model, data, head_parameters, *, sketch=False):
    model.eval()
    rows = {}
    for x, y, ids in DataLoader(data, batch_size=1, shuffle=False, num_workers=0):
        model.zero_grad(set_to_none=True)
        output = model(x.to(cfg['device']))
        if isinstance(output, (tuple, list)):
            output = output[0]
        loss = F.cross_entropy(output, y.to(cfg['device'])) if cfg['dataset'] == 'officehome' else segmentation_loss(output, y.to(cfg['device']))
        grads = torch.autograd.grad(loss, head_parameters, allow_unused=True)
        vector = torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(head_parameters, grads)]).detach().cpu().numpy()
        if sketch:
            vector = countsketch(vector, cfg.get('gradient_dimension', 4096), cfg['init_seed'])
        feature = model.evidence_features.detach().cpu().numpy()[0]
        key = ids[0]
        if key not in rows:
            if len(rows) % 25 == 0:
                print(f'extract case={len(rows)+1}', flush=True)
            rows[key] = [feature.astype('float64'), vector.astype('float64'), 1]
        else:
            rows[key][0] += feature
            rows[key][1] += vector
            rows[key][2] += 1
    keys = sorted(rows)
    return keys, np.stack([rows[k][0] / rows[k][2] for k in keys]), np.stack([rows[k][1] / rows[k][2] for k in keys])


def extract(cfg, splits, checkpoint, output):
    output = Path(output)
    if output.suffix != '.npz':
        raise ValueError('evidence output must end in .npz')
    if output.exists():
        raise FileExistsError(output)
    checkpoint = resolve(cfg, checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    expected = sorted(splits['source_pool'] + splits['target_train'])
    if not state.get('warmup') or sorted(state.get('train_ids', [])) != expected:
        raise ValueError('evidence checkpoint must be fixed warm-up on exactly target_train + source_pool')
    if not cfg.get('engineering_test', False) and state.get('warmup_epochs') != 5:
        raise ValueError('paper evidence requires the fixed epoch-5 warm-up checkpoint')
    if evidence_signature(cfg) != state.get('evidence_signature'):
        raise ValueError('warm-up configuration does not match extraction configuration')
    extra = {}
    if cfg['dataset'] == 'mamamia':
        from .nnunet_backend import native_evidence
        keys, features, gradients = native_evidence(cfg, expected, state)
    else:
        model = make_model(cfg)
        model.load_state_dict(state['network_weights'], strict=True)
        head = model.final_head if cfg['dataset'] == 'brats' else model.fc
        keys, features, gradients = evidence_rows(cfg, model, make_data(cfg, expected), list(head.parameters()))
        if cfg['dataset'] == 'officehome':
            extra = dict(classifier_weight=head.weight.detach().cpu().numpy(), classifier_bias=head.bias.detach().cpu().numpy())
    positions = {key: i for i, key in enumerate(keys)}
    pool, query = sorted(splits['source_pool']), sorted(splits['target_train'])
    metadata = dict(dataset=cfg['dataset'], target=cfg['target'], checkpoint_sha256=digest_file(checkpoint),
                    source_ids=pool, query_ids=query, split_sha256=digest_object(splits),
                    init_seed=cfg['init_seed'], evidence='case mean backbone GAP and head gradients',
                    gradient_dimension=cfg.get('gradient_dimension', 4096), engineering_test=cfg.get('engineering_test', False),
                    configuration_sha256=evidence_signature(cfg))
    output.parent.mkdir(parents=True, exist_ok=True)
    import json
    np.savez_compressed(output, source_ids=np.array(pool), query_ids=np.array(query),
        pool_features=features[[positions[k] for k in pool]], query_features=features[[positions[k] for k in query]],
        pool_gradients=gradients[[positions[k] for k in pool]], query_gradients=gradients[[positions[k] for k in query]],
        metadata=np.array(json.dumps(metadata)), **extra)
    write_json(output.with_suffix('.json'), metadata)
    return metadata
