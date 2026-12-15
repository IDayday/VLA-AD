"""Independent coverage/selection/EC acceptance, preserving the noise axis."""
from pathlib import Path
import argparse
import math
import sys
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path.insert(0,str(B16/'frozen/train_v1'))
from b13_v2_policy_math import compose


def main(config,scope):
    cfg=read(config);run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/scope
    done=read(run/'COMPLETE.json');init=read(run/'INITIALIZATION.json')
    assert done['status']=='COMPLETE_S2_OWN_NOISE_F'
    assert init['updated']==['attention','heads'] and init['views']=='current front only'
    assert init['no_noise_index_average'] and init['no_historical_learned_init']
    assert done['per_execution_selection'] and done['native_G_frozen']
    assert init['noise_rule']=='(global_scene_index + epoch - 1) % 5'
    for epoch in range(1,5):
        row=read(run/f'epoch{epoch}/COMPLETE.json')
        assert row['distributed_world']==16 and row['all_rank_weights_equal']
        assert row['exposed']==(128 if scope=='real16' else 85813)
        assert any(t['gradient']>0 for t in row['trace'])
        assert all(math.isfinite(t[k]) for t in row['trace'] for k in ['loss','gradient'])
    if scope=='real16':
        assert done['engineering_only']
        save(ROOT/f'resources/{cfg["name"]}_REAL16_GATE_V1.json',dict(
            status='PASS_S2_NOISE_MATCHED_F_REAL16',config=ref(config),source=ref(run/'COMPLETE.json'),
            ranks=16,global_batch=64,exposure_each_epoch=128,four_epochs=True,
            no_formal_TEST_or_TUNE_used=True))
        print('OWN_NOISE_F_REAL16_ACCEPTED',cfg['name'],flush=True);return
    assert not done['engineering_only']
    selection=read(run/'SELECTION.json');assert not selection['uses_TEST']
    curves=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)]
    best=max(curves,key=lambda row:(row['ePDMS'],-row['epoch']))
    assert best['epoch']==done['main_epoch']==selection['epoch']
    proof=read(cfg['feedback']);arrays=proof['arrays'];K=cfg['K']+1
    terms=np.load(arrays['terms'],mmap_mode='r');edges=np.load(arrays['edge'],mmap_mode='r');previous=np.load(proof['previous'])
    metadata=read(B16.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    baseline=read(B16/'resources/NEW_BASELINE.json');rows={};difference=None
    for population in ['TRAIN','TUNE','TEST']:
        path=run/f'epoch{best["epoch"]}/evaluation'/population/'COMPLETE.json'
        row=read(path);artifact=np.load(row['result']['path']);ids=np.asarray(metadata['indices'][population])
        assert np.array_equal(artifact['indices'],ids)
        assert artifact['scores'].shape==(len(ids),5,K)
        assert artifact['component_logits'].shape==(len(ids),5,K,6)
        assert np.isfinite(artifact['scores']).all() and np.isfinite(artifact['component_logits']).all()
        assert np.array_equal(artifact['choice'],artifact['scores'].argmax(-1))
        assert row['reselect_each_noise'] and not row['choice_fixed_for_S0_S4']
        lookup={int(index):i for i,index in enumerate(ids)}
        p=np.asarray([lookup.get(int(previous[index]),-1) for index in ids])
        t,e=np.asarray(terms[ids,:K]),np.asarray(edges[ids,:,:K,:K])
        selected=np.column_stack([compose(t[:,:,n:n+1],e[:,n:n+1],p,artifact['choice'][:,n])[:,0] for n in range(5)])
        base=compose(t,e,p,np.zeros(len(ids),np.int64))
        assert np.max(abs(selected-artifact['selected_per_noise']))<1e-10
        assert np.max(abs(base-artifact['Base_per_noise']))<1e-10
        assert abs(float(selected.mean())-row['ePDMS'])<1e-10
        main=read(Path(baseline['scorer']['path']).parent/'evaluation'/population/'COMPLETE.json')
        assert abs(float(base.mean())-main['Base_ePDMS'])<1e-8
        rows[population]=dict(ePDMS=float(selected.mean()),Base_ePDMS=float(base.mean()),
            delta_Base=float((selected-base).mean()),delta_main=float(selected.mean()-main['ePDMS']),
            per_noise=selected.mean(0).tolist(),source=ref(path))
        if population=='TEST':
            difference=(selected-np.load(main['result']['path'])['selected_per_noise']).mean(1)
            sessions=np.asarray([metadata['rows'][int(index)]['session'] for index in ids])
    unique=np.unique(sessions);sums=np.asarray([difference[sessions==ss].sum() for ss in unique])
    counts=np.asarray([(sessions==ss).sum() for ss in unique])
    draws=np.random.default_rng(20261116).integers(0,len(unique),(5000,len(unique)))
    boot=sums[draws].sum(1)/counts[draws].sum(1)
    save(ROOT/'accepted'/(cfg['name']+'.json'),dict(
        status='PASS_B16_S2_OWN_NOISE_F_FULL_POLICY',config=ref(config),population_metrics=rows,
        seed=cfg['seed'],epoch=best['epoch'],candidate_count=K,ordinary=True,
        candidate_source=cfg['query_source'],reselect_each_noise=True,
        main_TEST_delta=float(difference.mean()),TEST_session_paired_95pct=np.quantile(boot,[.025,.975]).tolist(),
        same_front_native_F_recipe=True,no_A_training_or_execution=True,no_TEST_selection=True,
        comparison_to_main_has_different_decision_timing=True,
        source_comparison_requires_OTHER_own_noise_F=True))
    print('OWN_NOISE_F_FULL_POLICY_ACCEPTED',cfg['name'],rows,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal')
    a=p.parse_args();main(a.config,a.scope)
