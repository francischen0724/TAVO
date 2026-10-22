from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .protocol import resolve, evidence_signature
from .common import write_json
from .runtime import seed_all, state_digest, case_dice, evidence_rows


def build_trainer(cfg, training, validation, output, *, warmup=False):
    root = resolve(cfg, cfg['nnunet_preprocessed'])
    plans = json.loads(resolve(cfg, cfg['plans']).read_text())
    dataset = json.loads(resolve(cfg, cfg['dataset_json']).read_text())
    if len(dataset['channel_names']) != 3:
        raise ValueError('MAMA-MIA requires exactly three DCE channels')
    os.environ['nnUNet_preprocessed'] = str(root.parent)
    os.environ['nnUNet_results'] = str(Path(output).resolve().parent)
    os.environ['nnUNet_raw'] = str(root.parent / 'raw')
    os.environ['nnUNet_compile'] = 'false'
    os.environ['nnUNet_n_proc_DA'] = str(cfg.get('augmentation_workers', 0))

    import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as module
    module.nnUNet_preprocessed = os.environ['nnUNet_preprocessed']
    module.nnUNet_results = os.environ['nnUNet_results']
    class ManifestTrainer(module.nnUNetTrainer):
        def do_split(self):
            return list(training), list(validation)
    seed_all(cfg['init_seed'])
    trainer = ManifestTrainer(plans, '2d', 0, dataset, torch.device(cfg['device']))
    trainer.output_folder = str(Path(output).resolve())
    Path(trainer.output_folder).mkdir(parents=True, exist_ok=True)
    trainer.preprocessed_dataset_folder_base = str(root)
    trainer.preprocessed_dataset_folder = str(root / trainer.configuration_manager.data_identifier)
    hp = cfg['training']
    trainer.configuration_manager.configuration['batch_size'] = hp['batch_size']
    trainer.num_epochs = (cfg.get('test_warmup_epochs', 1) if cfg.get('engineering_test') else 5) if warmup else hp['epochs']
    trainer.initial_lr = hp['lr']
    trainer.weight_decay = hp['weight_decay']
    trainer.num_iterations_per_epoch = hp['iterations_per_epoch']
    trainer.num_val_iterations_per_epoch = hp['validation_iterations']
    trainer.oversample_foreground_percent = hp['oversample_foreground_percent']
    trainer.enable_deep_supervision = hp['deep_supervision']
    trainer.initialize()
    if trainer.num_input_channels != 3 or len(trainer.configuration_manager.patch_size) != 2:
        raise ValueError('expected native nnU-Net 2D with three DCE channels')
    return trainer


@torch.no_grad()
def full_validation(trainer, cases):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    trainer.network.eval()
    trainer.set_deep_supervision_enabled(False)
    predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=True,
        perform_everything_on_device=trainer.device.type == 'cuda', device=trainer.device,
        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.manual_initialization(trainer.network, trainer.plans_manager, trainer.configuration_manager,
        None, trainer.dataset_json, 'ManifestTrainer', (0, 1))
    dataset = trainer.dataset_class(trainer.preprocessed_dataset_folder, cases)
    metrics = {}
    try:
        for key in cases:
            image, label, _, _ = dataset.load_case(key)
            logits = predictor.predict_sliding_window_return_logits(torch.from_numpy(np.asarray(image).copy()))
            prediction = logits.argmax(0).cpu().numpy()
            metrics[key] = case_dice(prediction, np.asarray(label)[0], 'mamamia')[0]
    finally:
        trainer.set_deep_supervision_enabled(trainer.enable_deep_supervision)
    return {'utility': float(np.mean(list(metrics.values()))), 'per_case_dice': metrics, 'n_cases': len(metrics),
            'test_time_mirroring_axes': [0, 1]}


def save_state(trainer, cfg, path, initial_hash, updates, seed, warmup, train_ids):

    torch.save(dict(network_weights=trainer.network.state_dict(), config=cfg, initial_hash=initial_hash,
        final_hash=state_digest(trainer.network), updates=updates, seed=seed, warmup=warmup,
        train_ids=train_ids, plans=trainer.plans_manager.plans, dataset_json=trainer.dataset_json,
        warmup_epochs=(updates / trainer.num_iterations_per_epoch) if warmup else None,
        evidence_signature=evidence_signature(cfg)), path)


def train_native(cfg, train_cases, val_cases, output, seed, *, steps=None, warmup=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'final.pt').exists():
        raise FileExistsError(f'training already exists: {output}')
    trainer = build_trainer(cfg, train_cases, train_cases if warmup else val_cases, output, warmup=warmup)
    initial_hash = state_digest(trainer.network)
    seed_all(seed)
    trainer.dataloader_train, trainer.dataloader_val = trainer.get_dataloaders()
    total = int(steps) if steps is not None else trainer.num_epochs * trainer.num_iterations_per_epoch
    if total < 1:
        raise ValueError('training must perform at least one update')
    best, history = -float('inf'), []
    try:
        for update in range(1, total + 1):
            epoch = (update - 1) // trainer.num_iterations_per_epoch
            trainer.current_epoch = epoch
            if steps is not None:
                lr = trainer.initial_lr * (1 - (update - 1) / total) ** .9
                for group in trainer.optimizer.param_groups:
                    group['lr'] = lr
            elif (update - 1) % trainer.num_iterations_per_epoch == 0:
                trainer.lr_scheduler.step(epoch)
            trainer.network.train()
            loss = trainer.train_step(next(trainer.dataloader_train))['loss']
            if not np.isfinite(loss):
                raise FloatingPointError('nonfinite nnU-Net training loss')
            if update == 1 or update % 100 == 0 or update == total:
                print(f'train update={update}/{total} seed={seed} loss={float(loss):.6f}', flush=True)
            if steps is None and not warmup and (update % trainer.num_iterations_per_epoch == 0 or update == total):
                trainer.network.eval()
                with torch.no_grad():
                    patch_loss = float(np.mean([trainer.validation_step(next(trainer.dataloader_val))['loss']
                        for _ in range(trainer.num_val_iterations_per_epoch)]))
                metric = full_validation(trainer, val_cases)
                history.append(dict(update=update, loss=float(loss), patch_val_loss=patch_loss, **metric))
                if metric['utility'] > best:
                    best = metric['utility']
                    save_state(trainer, cfg, output / 'best.pt', initial_hash, update, seed, False, train_cases)
        save_state(trainer, cfg, output / 'final.pt', initial_hash, total, seed, warmup, train_cases)
        metric = {} if warmup else full_validation(trainer, val_cases)
        result = dict(updates=total, seed=seed, initial_hash=initial_hash,
                      final_hash=state_digest(trainer.network), checkpoint=str(output / 'final.pt'), history=history, **metric)
        write_json(output / 'training.json', result)
        return result
    finally:
        for loader in (trainer.dataloader_train, trainer.dataloader_val):
            if hasattr(loader, '_finish'):
                loader._finish()


class EvidenceTiles(Dataset):

    def __init__(self, trainer, cases):
        self.dataset = trainer.dataset_class(trainer.preprocessed_dataset_folder, cases)
        self.patch = tuple(trainer.configuration_manager.patch_size)
        self.rows, self.cached_key, self.cached = [], None, None
        for key in sorted(cases):
            image, label, _, _ = self.dataset.load_case(key)
            _, depth, height, width = image.shape
            for z in range(depth):
                for y in range(0, height, self.patch[0]):
                    for x in range(0, width, self.patch[1]):
                        self.rows.append((key, z, y, x))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        key, z, y, x = self.rows[index]
        if key != self.cached_key:
            self.cached = self.dataset.load_case(key)
            self.cached_key = key
        data, seg, _, _ = self.cached
        h, w = self.patch
        image, label = np.zeros((3, h, w), 'float32'), np.zeros((h, w), 'int64')
        a, b = np.asarray(data[:, z, y:y+h, x:x+w]), np.asarray(seg[0, z, y:y+h, x:x+w])
        image[:, :a.shape[1], :a.shape[2]] = a
        label[:b.shape[0], :b.shape[1]] = np.maximum(b, 0)
        return torch.from_numpy(image), torch.from_numpy(label), key


def native_evidence(cfg, cases, state):
    import tempfile
    with tempfile.TemporaryDirectory(prefix='tavo_extract_') as output:
        trainer = build_trainer(cfg, cases, cases, output)
        model = trainer.network
        model.load_state_dict(state['network_weights'], strict=True)
        trainer.set_deep_supervision_enabled(False)
        def capture(module, inputs, outputs):
            last = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
            model.evidence_features = last.mean(tuple(range(2, last.ndim)))
        hook = model.encoder.register_forward_hook(capture)
        try:

            heads = list(model.decoder.seg_layers.parameters())
            return evidence_rows(cfg, model, EvidenceTiles(trainer, cases), heads, sketch=True)
        finally:
            hook.remove()
