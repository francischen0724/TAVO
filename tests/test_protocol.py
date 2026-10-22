import json
import numpy as np
import pytest
from tavo_release.protocol import METHODS, SEARCH, TRAINING, SPLIT_COUNTS, load_config, splits_for
from tavo_release.ranking import normalized_ranks, medical_criteria
from tavo_release.tavo import align_score_dicts, project_simplex, select_topk, search_rankings
from tavo_release.runtime import countsketch


def test_paper_constants():
    assert METHODS == ('rds', 'less', 'orient', 'gradmatch', 'craig', 'kmeans', 'kcenter', 'diversity')
    assert SEARCH['coarse_steps'] == 500 and SEARCH['refine_steps'] == 1500
    assert (SEARCH['generations'], SEARCH['popsize'], SEARCH['mu'], SEARCH['refine_topk']) == (12, 20, 10, 8)
    assert [TRAINING[k]['epochs'] for k in ('brats','mamamia','officehome')] == [20,100,30]
    assert SPLIT_COUNTS['mamamia']['DUKE'] == (58,25,208,1215)
    assert SPLIT_COUNTS['mamamia']['ISPY2'] == (196,28,756,526)


def test_average_ties_and_native_greedy_order():
    ids = ['a','b','c','d']
    ranks = normalized_ranks(ids, utilities=dict(a=3,b=3,c=1,d=0))
    assert ranks['a'] == ranks['b'] == pytest.approx(5/6)
    greedy = normalized_ranks(ids, prefix=['c','a'])
    assert greedy['c'] == 1 and greedy['a'] == pytest.approx(2/3)
    assert greedy['b'] == greedy['d'] == pytest.approx(1/6)
    assert select_topk(greedy,3) == ['c','a','b']


def test_reject_missing_pool_and_nonfinite():
    with pytest.raises(ValueError):
        align_score_dicts({'a':{'x':1,'y':2},'b':{'x':1}})
    with pytest.raises(ValueError):
        project_simplex([1,np.nan])
    with pytest.raises(ValueError):
        select_topk({'x':1},2)
    assert project_simplex([-1,-2]).tolist() == [.5,.5]


def test_class_budget():
    scores = {'a':4, 'b':3, 'c':2, 'd':1}
    assert select_topk(scores,1,{'a':0,'b':0,'c':1,'d':1}) == ['a','c']
    with pytest.raises(ValueError):
        select_topk(scores,3,{'a':0,'b':0,'c':1,'d':1})


def test_real_cma_schedule_and_refinement(tmp_path):
    scores = {m:{str(i):float((i+j)%11)/10 for i in range(11)} for j,m in enumerate(METHODS)}
    calls=[]
    def evaluate(ids,steps,seed,path):
        calls.append((steps,seed,list(ids)))
        return sum(map(int,ids))/100 + seed/1000
    result = search_rankings(scores,3,evaluate,tmp_path)
    assert result['candidate_training_runs'] == 273
    assert result['coarse_evaluations'] == 249 and result['refinement_evaluations'] == 8
    assert len(calls)==273
    assert all(step==500 and seed==0 for step,seed,_ in calls[:249])
    assert [seed for _,seed,_ in calls[249:]] == [0,1,2]*8
    records=json.loads((tmp_path/'evaluations.json').read_text())
    refined=records[-8:]
    assert len({tuple(r['weights']) for r in refined}) == 8
    assert all(r['score']==pytest.approx(r['seeds']['1']) for r in refined)
    assert all(len(c[2])==3 for c in calls)


def test_shared_medical_adapters_complete_pool_and_budget():
    rng=np.random.default_rng(3)
    ids=[f'case{i}' for i in range(8)]
    args=(ids,rng.normal(size=(8,5)),rng.normal(size=(2,5)),rng.normal(size=(8,6)),rng.normal(size=(2,6)))
    a=medical_criteria(*args,3)
    b=medical_criteria(*args,5)
    assert a['methods']==list(METHODS)
    assert all(set(r)==set(ids) for r in a['rankings'].values())
    assert all(len(a['raw'][m]['prefix'])==3 for m in METHODS[2:])
    assert all(len(b['raw'][m]['prefix'])==5 for m in METHODS[2:])
    assert all(0<=v<=1 for rank in a['rankings'].values() for v in rank.values())


def test_cma_sampling_independent_of_training_numpy_rng(tmp_path):
    scores={m:{str(i):float((i+j)%11) for i in range(11)} for j,m in enumerate(METHODS)}
    settings=dict(generations=3,popsize=4,mu=2,refine_topk=2)
    def pure(ids,steps,seed,path):
        return sum(map(int,ids))/100
    def reset_global_rng(ids,steps,seed,path):
        np.random.seed(998+seed)
        np.random.normal(size=300)
        return pure(ids,steps,seed,path)
    for name,evaluator in [('pure',pure),('reset',reset_global_rng)]:
        search_rankings(scores,3,evaluator,tmp_path/name,settings=settings)
    a=json.loads((tmp_path/'pure/evaluations.json').read_text())
    b=json.loads((tmp_path/'reset/evaluations.json').read_text())
    assert [x['weights'] for x in a]==[x['weights'] for x in b]


def test_countsketch_shared_linear_map():
    a=np.arange(101,dtype='float32')
    b=np.cos(a)
    np.testing.assert_allclose(countsketch(a+b,17,2026),countsketch(a,17,2026)+countsketch(b,17,2026),rtol=1e-5,atol=1e-4)
    assert not np.array_equal(countsketch(a,17,2026),countsketch(a,17,2027))


def test_brats_loss_preserves_per_image_dice():
    import torch
    from tavo_release.runtime import segmentation_loss
    torch.manual_seed(11)
    logits=torch.randn(2,4,8,8)
    labels=torch.zeros(2,8,8,dtype=torch.long)
    labels[1,2:7,2:7]=3
    batched=segmentation_loss(logits,labels)
    individual=(segmentation_loss(logits[:1],labels[:1])+segmentation_loss(logits[1:],labels[1:]))/2
    assert torch.allclose(batched,individual,atol=1e-6)


def test_split_overlap_and_unapproved_protocol(tmp_path):
    cfgpath=tmp_path/'config.yaml'
    cfgpath.write_text('dataset: brats\ntarget: C5\nsplit_dir: .\ntraining:\n  epochs: 50\n')
    with pytest.raises(ValueError,match='hyperparameters'):
        load_config(cfgpath)
    cfgpath.write_text('dataset: brats\ntarget: C5\nsplit_dir: .\nengineering_test: true\nstrict_paper_splits: false\n')
    for name,ids in dict(source_pool='s',target_train='t',target_val='t',target_test='x').items():
        (tmp_path/(name+'.txt')).write_text(ids+'\n')
    with pytest.raises(ValueError,match='overlap'):
        splits_for(load_config(cfgpath))


def test_no_test_manifest_needed_for_search_support(tmp_path):
    for name,ids in dict(source_pool='s',target_train='t',target_val='v').items():
        (tmp_path/(name+'.txt')).write_text(ids+'\n')
    cfg=dict(dataset='brats',target='C5',split_dir=str(tmp_path),strict_paper_splits=False)
    assert set(splits_for(cfg,include_test=False))=={'source_pool','target_train','target_val'}
    with pytest.raises(FileNotFoundError):
        splits_for(cfg,include_test=True)


def test_budget500_all_medical_methods_cover_pool():
    rng=np.random.default_rng(31)
    ids=[f'case{i:04d}' for i in range(526)]
    result=medical_criteria(ids,rng.normal(size=(526,12)),rng.normal(size=(4,12)),
        rng.normal(size=(526,16)),rng.normal(size=(4,16)),500)
    assert all(set(v)==set(ids) for v in result['rankings'].values())
    for method in METHODS[2:]:
        prefix=result['raw'][method]['prefix']
        assert len(prefix)==len(set(prefix))==500
        assert select_topk(result['rankings'][method],500)==prefix


def test_evidence_rejects_validation_used_in_warmup(tmp_path):
    import torch
    from tavo_release.runtime import extract
    checkpoint=tmp_path/'bad.pt'
    torch.save(dict(warmup=True,train_ids=['s','t','v']),checkpoint)
    with pytest.raises(ValueError,match='exactly target_train'):
        extract(dict(dataset='brats'),dict(source_pool=['s'],target_train=['t'],target_val=['v']),checkpoint,tmp_path/'e.npz')


def test_native_brats_export_preserves_channels_and_maps_padding(tmp_path):
    import pickle
    from tavo_release.preprocessing import export_brats
    from tavo_release.runtime import SliceData
    native=tmp_path/'native'
    native.mkdir()
    image=np.arange(4*2*8*8,dtype='float32').reshape(4,2,8,8)
    labels=np.zeros((1,2,8,8),dtype='int16')
    labels[:,:,0,:]=-1
    labels[:,:,2:5,2:5]=3
    np.savez_compressed(native/'case.npz',data=image,seg=labels)
    with (native/'case.pkl').open('wb') as f:
        pickle.dump({},f)
    output=tmp_path/'slices'
    assert export_brats(native,output)['slices']==2
    np.testing.assert_array_equal(np.load(output/'imagesTr/case_slice0000.npy'),image[:,0].transpose(1,2,0))
    cfg=dict(data_root=str(output),training=dict(image_size=8,skip_empty_train=True))
    data=SliceData(cfg,['case'],training=True)
    assert len(data)==2
    x,y,key=data[0]
    assert tuple(x.shape)==(4,8,8) and int(y.min())==0 and int(y.max())==3
    assert key=='case' and not bool(y[0].any())


def test_extract_rejects_implicit_npz_extension_and_existing_output(tmp_path):
    from tavo_release.runtime import extract
    with pytest.raises(ValueError,match='end in .npz'):
        extract({}, {}, tmp_path/'missing.pt', tmp_path/'cache')
    path=tmp_path/'cache.npz'
    path.write_bytes(b'keep existing evidence')
    with pytest.raises(FileExistsError):
        extract({}, {}, tmp_path/'missing.pt', path)
    assert path.read_bytes()==b'keep existing evidence'


def test_evaluation_rejects_wrong_target_or_preprocessing_without_test_manifest(tmp_path):
    import torch
    from tavo_release.workflow import evaluate_checkpoint
    from tavo_release.protocol import evidence_signature
    for name,ids in dict(source_pool='s',target_train='t',target_val='v').items():
        (tmp_path/(name+'.txt')).write_text(ids+'\n')
    cfg=dict(dataset='brats',target='C5',split_dir=str(tmp_path),strict_paper_splits=False)
    checkpoint=tmp_path/'wrong.pt'
    torch.save(dict(config={**cfg,'target':'C4'},evidence_signature=evidence_signature(cfg)),checkpoint)
    with pytest.raises(ValueError,match='different dataset or target'):
        evaluate_checkpoint(cfg,checkpoint,'target_val',tmp_path/'result.json')
    torch.save(dict(config=cfg,evidence_signature='wrong-preprocessing'),checkpoint)
    with pytest.raises(ValueError,match='model/preprocessing'):
        evaluate_checkpoint(cfg,checkpoint,'target_val',tmp_path/'result.json')
