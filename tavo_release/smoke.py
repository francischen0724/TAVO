import json
import pickle
from pathlib import Path
import numpy as np
import yaml
from .common import write_json, write_lines
from .protocol import load_config, splits_for


def synthetic_config(root, dataset, device):
    root = Path(root)
    root.mkdir(parents=True)
    cfg = dict(dataset=dataset, target='C5' if dataset == 'brats' else ('NACT' if dataset == 'mamamia' else 'Art'),
        engineering_test=True, random_initialization_for_test=True, strict_paper_splits=False,
        device=device, split_dir='splits', data_root='data', init_seed=2026, seeds=[0], test_warmup_epochs=1,
        training=dict(epochs=1, batch_size=2),
        search=dict(generations=1, popsize=4, mu=2, refine_topk=2, coarse_steps=1, refine_steps=2,
                    coarse_seeds=[0], refine_seeds=[0, 1, 2]))
    splits = dict(source_pool=['s0', 's1', 's2', 's3'], target_train=['t0', 't1'], target_val=['v0'], target_test=['x0'])
    rng = np.random.default_rng(76)
    if dataset == 'brats':
        cfg['training']['image_size'] = 64
        for sub in ('imagesTr', 'labelsTr'):
            (root / 'data' / sub).mkdir(parents=True)
        for key in sum(splits.values(), []):
            for z in range(2):
                x = rng.random((64, 64, 4), dtype=np.float32)
                y = np.zeros((64, 64), dtype=np.int64)
                y[8:40, 8:40] = 1
                y[16:32, 16:32] = 2
                y[20:28, 20:28] = 3
                np.save(root / 'data' / 'imagesTr' / f'{key}_slice{z:03}.npy', x)
                np.save(root / 'data' / 'labelsTr' / f'{key}_slice{z:03}_seg.npy', y)
    elif dataset == 'officehome':
        from PIL import Image
        cfg['num_classes'] = 2
        (root / 'data').mkdir()
        splits['target_val'] += ['v1']
        splits['target_test'] += ['x1']
        for group, values in list(splits.items()):
            splits[group] = [f'{key}.png {i % 2}' for i, key in enumerate(values)]
            for key in values:
                Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(root / 'data' / f'{key}.png')
    else:
        cfg['training'].update(iterations_per_epoch=2, validation_iterations=1)
        cfg.update(nnunet_preprocessed='data/Dataset999_Smoke', plans='data/Dataset999_Smoke/nnUNetPlans.json',
                   dataset_json='data/Dataset999_Smoke/dataset.json', gradient_dimension=64)
        folder = root / 'data' / 'Dataset999_Smoke'
        pre = folder / 'nnUNetPlans_2d'
        pre.mkdir(parents=True)
        architecture = dict(network_class_name='dynamic_network_architectures.architectures.unet.PlainConvUNet',
            arch_kwargs=dict(n_stages=3, features_per_stage=[8, 16, 32], conv_op='torch.nn.Conv2d',
                kernel_sizes=[[3, 3]] * 3, strides=[[1, 1], [2, 2], [2, 2]], n_conv_per_stage=[2]*3,
                n_conv_per_stage_decoder=[2]*2, conv_bias=True, norm_op='torch.nn.InstanceNorm2d',
                norm_op_kwargs=dict(eps=1e-5, affine=True), dropout_op=None, dropout_op_kwargs=None,
                nonlin='torch.nn.LeakyReLU', nonlin_kwargs=dict(inplace=True)),
            _kw_requires_import=['conv_op', 'norm_op', 'dropout_op', 'nonlin'])
        plans = dict(dataset_name='Dataset999_Smoke', plans_name='nnUNetPlans',
            original_median_spacing_after_transp=[1., 1., 1.], original_median_shape_after_transp=[2, 32, 32],
            image_reader_writer='SimpleITKIO', transpose_forward=[0, 1, 2], transpose_backward=[0, 1, 2],
            experiment_planner_used='ExperimentPlanner', label_manager='LabelManager',
            foreground_intensity_properties_per_channel={}, configurations={'2d': dict(
                data_identifier='nnUNetPlans_2d', preprocessor_name='DefaultPreprocessor', batch_size=2,
                patch_size=[32, 32], median_image_size_in_voxels=[32, 32], spacing=[1., 1.],
                normalization_schemes=['ZScoreNormalization']*3, use_mask_for_norm=[False]*3,
                architecture=architecture, batch_dice=True)})
        write_json(folder / 'nnUNetPlans.json', plans)
        write_json(folder / 'dataset.json', dict(channel_names={'0':'dce_0000', '1':'dce_0001', '2':'dce_0002'},
            labels={'background':0, 'tumor':1}, numTraining=8, file_ending='.nii.gz'))
        for key in sum(splits.values(), []):
            x = rng.normal(size=(3, 2, 32, 32)).astype('float32')
            y = np.zeros((1, 2, 32, 32), dtype='int16')
            y[:, :, 8:24, 8:24] = 1
            np.savez_compressed(pre / f'{key}.npz', data=x, seg=y)
            properties = dict(class_locations={1: np.argwhere(y == 1)}, spacing=[1., 1., 1.])
            with (pre / f'{key}.pkl').open('wb') as f:
                pickle.dump(properties, f)
    for name, ids in splits.items():
        write_lines(root / 'splits' / (name + '.txt'), ids)
    path = root / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return load_config(path)


def run_smoke(output, device='cuda'):
    from . import workflow as w
    from .runtime import extract
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('use a new smoke output directory')
    results = {}
    for dataset in ('mamamia', 'brats', 'officehome'):
        root = output / dataset
        cfg = synthetic_config(root, dataset, device)
        warm = w.final_train(cfg, 'full', root / 'warmup', warmup=True)
        checkpoint = warm[cfg['init_seed']]['checkpoint']
        extract(cfg, splits_for(cfg, include_test=False), checkpoint, root / 'evidence.npz')
        budget = 1 if dataset == 'officehome' else 2
        w.score(cfg, root / 'evidence.npz', budget, root / 'rankings.json')
        search = w.search(cfg, root / 'rankings.json', budget, root / 'search')
        selection = str(root / 'search' / f'selection_{budget}.txt')
        final = w.final_train(cfg, selection, root / 'final', seeds=[0])
        metric = w.evaluate_checkpoint(cfg, root / 'final' / 'seed0' / 'best.pt', 'target_test', root / 'test.json')
        if final[0]['initial_hash'] != search['initial_hash'] or final[0]['initial_hash'] == final[0]['final_hash']:
            raise AssertionError('initialization / parameter update invariant failed')
        results[dataset] = dict(status='passed', search_runs=search['candidate_training_runs'],
            updates=final[0]['updates'], changed_parameters=True, test=metric)
        write_json(output / 'report.json', dict(scope='synthetic engineering integration; not numerical reproduction', results=results))
    return results


def run_real_smoke(cfg, output):

    import copy
    import time
    import torch
    from .runtime import train, extract
    from . import workflow as w
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('use a new real-data validation directory')
    output.mkdir(parents=True)
    start = time.time()
    dataset = cfg['dataset']
    splits = splits_for(cfg, include_test=False)
    source = splits['source_pool'][:50]
    if dataset == 'officehome':
        source = [next(i for i in splits['source_pool'] if int(i.rsplit(' ', 1)[1]) == c) for c in range(65)]
    print(f'Verify {dataset}: real inputs, paper batch size/model, bounded updates, full validation', flush=True)
    first = train(cfg, source + splits['target_train'], splits['target_val'], output/'proxy_seed0', 0, steps=2)
    second = train(cfg, source + splits['target_train'], splits['target_val'], output/'proxy_seed1', 1, steps=3)
    assert first['initial_hash'] == second['initial_hash']
    assert first['initial_hash'] != first['final_hash'] and second['initial_hash'] != second['final_hash']
    assert first.get('n_cases', first.get('n_images')) == len(splits['target_val'])
    write_json(output/'full_validation.json', dict(first=first, second=second,
        full_target_validation_count=len(splits['target_val']), scope='real inputs, 2/3 updates, full validation'))
    debug = copy.deepcopy(cfg)
    debug.update(engineering_test=True, random_initialization_for_test=False, strict_paper_splits=False,
                 num_workers=0, test_warmup_epochs=1)
    debug['training']['epochs'] = 1
    if dataset == 'officehome':
        reduced = {name: sum(([i for i in ids if int(i.rsplit(' ', 1)[1]) == c][:3 if name == 'source_pool' else 1]
                   for c in (0, 1)), []) for name, ids in splits.items()}
        budget = 1
    else:
        reduced = {name: ids[:4 if name == 'source_pool' else (2 if name == 'target_train' else 1)]
                   for name, ids in splits.items()}
        budget = 2
    for name, ids in reduced.items():
        write_lines(output/'debug_splits'/(name+'.txt'), ids)
    debug['split_dir'] = str(output/'debug_splits')
    debug['search'].update(generations=1, popsize=4, mu=2, refine_topk=2, coarse_steps=1, refine_steps=2,
                           coarse_seeds=[0], refine_seeds=[0, 1, 2])

    from .protocol import resolve
    for key in ('data_root', 'pretrained_weights', 'nnunet_preprocessed', 'plans', 'dataset_json'):
        if debug.get(key):
            debug[key] = str(resolve(cfg, debug[key]))
    debug_path = output/'debug_config.yaml'
    debug_path.write_text(yaml.safe_dump({k: v for k, v in debug.items() if not k.startswith('_')}))
    debug = load_config(debug_path)
    warm = train(debug, reduced['source_pool'] + reduced['target_train'], reduced['target_val'],
                 output/'evidence_warmup', 2026, steps=2, warmup=True)
    extract(debug, reduced, warm['checkpoint'], output/'evidence.npz')
    w.score(debug, output/'evidence.npz', budget, output/'rankings.json')
    search = w.search(debug, output/'rankings.json', budget, output/'search')
    assert search['candidate_training_runs'] == 19 and search['initial_hash'] == first['initial_hash']
    final = w.final_train(debug, str(output/'search'/f'selection_{budget}.txt'), output/'final', seeds=[0])
    assert final[0]['initial_hash'] == search['initial_hash']
    assert final[0]['initial_hash'] != final[0]['final_hash']
    reloaded = w.evaluate_checkpoint(debug, output/'final/seed0/best.pt', 'target_val', output/'reloaded_validation.json')
    assert reloaded.get('n_cases', reloaded.get('n_images')) == len(reduced['target_val'])
    result = dict(status='passed', dataset=dataset, target=cfg['target'], wall_seconds=time.time()-start,
        device=torch.cuda.get_device_name(0) if cfg['device'].startswith('cuda') else cfg['device'],
        real_data=True, full_validation_count=len(splits['target_val']), source_budget_for_proxy=len(source),
        proxy_updates=[2, 3], integration_search_runs=19, initialization_consistent=True,
        final_training_updates=final[0]['updates'], checkpoint_reload_passed=True,
        final_training_validation_count=len(reduced['target_val']),
        scope='bounded real-data integration; full validation probes; reduced support/horizons for search and final training; no test access')
    write_json(output/'report.json', result)
    return result
