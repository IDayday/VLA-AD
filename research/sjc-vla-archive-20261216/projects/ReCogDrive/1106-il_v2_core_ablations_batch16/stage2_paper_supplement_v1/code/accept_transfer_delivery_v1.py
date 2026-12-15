"""Independent final binding and paired-array review after NAV/HUG acceptance."""
from pathlib import Path
import argparse
import numpy as np
from s201_actual_matching_v1 import read,ref,save

def main(root,family):
    root=Path(root).resolve()
    final=read(root/'resources/FINAL_MODEL.json')
    manifest=read(root/'resources/MODEL_FINAL.json')
    assert len(manifest['policies'])==1
    policy=manifest['policies'][0]
    for key in ['config','auxiliary','scorer']:
        assert policy[key]==final[key] and ref(final[key]['path'])==final[key]
    navpath=root/'resources/NAVHARD_ACCEPTANCE.json';nav=read(navpath)
    assert nav['groups']==225 and nav['observations']==5912 and nav['noises']==list(range(5))
    assert nav['final_model']==ref(root/'resources/FINAL_MODEL.json')
    source=read(nav['source']['path']) if nav['status']=='PASS_FINAL_K32_NAVHARD_IDENTITY_REUSE' else nav
    if 'source' in nav:assert ref(nav['source']['path'])==nav['source']
    assert source['official_reactive_traffic'] and source['official_two_stage_aggregation_and_formula_checked']
    assert source['same_scene_expert_fixed_all5noises'] and source['no_NAVHARD_training_or_selection']
    assert source[f'actual_selected_original_{family}_G']
    assert ref(source['group_result']['path'])==source['group_result']
    values=np.load(source['group_result']['path'])
    chosen,base=values['selected'],values['Base']
    assert chosen.shape==base.shape==(5,225) and np.isfinite(chosen).all() and np.isfinite(base).all()
    assert abs(float(chosen.mean())-nav['ePDMS'])<1e-10
    baseline_key=f'{family}_Base_ePDMS'
    assert abs(float(base.mean())-nav[baseline_key])<1e-9
    assert abs(float((chosen-base).mean())-nav['delta'])<1e-9
    assert len(source['rows'])==5
    for n,row in enumerate(source['rows']):
        assert row['noise']==n and abs(chosen[n].mean()-row['ePDMS'])<1e-9
        assert ref(row['CSV']['path'])==row['CSV']
    delta=(chosen-base).mean(0)
    draws=np.random.default_rng(20261116).integers(0,225,(5000,225))
    interval=np.quantile(delta[draws].mean(1),[.025,.975]).tolist()
    hp=root/'resources/HUGSIM_ACCEPTANCE.json';hug=read(hp)
    assert hug['status']=='PASS_FINAL_K32_HUGSIM_FULL_DOUBLE_CONTROLLER'
    assert hug['episodes']==4360 and hug['model']==ref(root/'resources/MODEL_FINAL.json')
    assert hug['all_sources_and_hashes_verified'] and hug['no_HUGSIM_based_training_or_selection']
    assert ref(hug['arrays']['path'])==hug['arrays'] and ref(hug['receipts']['path'])==hug['receipts']
    arrays=np.load(hug['arrays']['path'])
    for row in hug['summary']:
        mode=row['controller'];v=arrays[mode+'__REPAIR'];b=arrays[mode+'__BASE']
        assert v.shape==b.shape==(436,5,7) and np.isfinite(v).all() and np.isfinite(b).all()
        assert abs(v[:,:,6].mean()*100-row['HDscore_times100'])<1e-10
        assert abs(b[:,:,6].mean()*100-row['Base_HDscore_times100'])<1e-10
        assert abs((v[:,:,6]-b[:,:,6]).mean()*100-row['delta'])<1e-10
    save(root/'resources/TRANSFER_DELIVERY_ACCEPTANCE_V1.json',dict(
        status='PASS_B16_FROZEN_MODEL_FULL_NAVHARD_AND_HUGSIM_DELIVERY',family=family,
        final_model=ref(root/'resources/FINAL_MODEL.json'),model=ref(root/'resources/MODEL_FINAL.json'),
        navhard=ref(navpath),hugsim=ref(hp),
        NAVHARD=dict(ePDMS=nav['ePDMS'],Base_ePDMS=nav[baseline_key],delta=nav['delta'],
                     groups=225,observations=5912,noises=list(range(5)),
                     paired_mapping_group_bootstrap_95pct=interval,
                     interval_unit='225 mapping groups; not a training-seed confidence interval',
                     per_noise_ePDMS=chosen.mean(1).tolist()),
        HUGSIM=hug['summary'],HUGSIM_units='official HDscore x100, not ePDMS',
        transfer_has_no_training_or_model_selection=True,
        all_reported_array_means_and_source_hashes_independently_verified=True))
    print('FULL_FROZEN_TRANSFER_DELIVERY_ACCEPTED',family,root.name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True)
    p.add_argument('--family',choices=['IL','RL'],required=True)
    a=p.parse_args();main(a.root,a.family)
