"""Frozen-model transfer details, retaining their actual metric and CI unit."""
import numpy as np
from pathlib import Path
from comprehensive_data_v1 import read,ref,X

def one(root,label,family):
    root=Path(root);npth=root/'resources/NAVHARD_ACCEPTANCE.json';hpth=root/'resources/HUGSIM_ACCEPTANCE.json'
    nav,hug=read(npth),read(hpth);source=nav
    while source.get('status')=='PASS_FINAL_K32_NAVHARD_IDENTITY_REUSE':source=read(source['source']['path'])
    assert ref(source['group_result']['path'])==source['group_result']
    values=np.load(source['group_result']['path']);selected,base=values['selected'],values['Base']
    assert selected.shape==base.shape==(5,225)
    assert abs(selected.mean()-nav['ePDMS'])<1e-9
    assert abs(base.mean()-nav[family+'_Base_ePDMS'])<1e-9
    delta=(selected-base).mean(0);draws=np.random.default_rng(20261116).integers(0,225,(5000,225))
    ci=np.quantile(delta[draws].mean(1),[.025,.975]).tolist()
    records=[dict(label=label,family=family,evaluation='navhard',unit='ePDMS',
        selected=float(selected.mean()),Base=float(base.mean()),delta=float(delta.mean()),
        CI=ci,CI_unit='225 mapping groups',per_noise=selected.mean(1).tolist(),
        source=ref(npth),arrays=source['group_result'])]
    assert ref(hug['arrays']['path'])==hug['arrays'];arrays=np.load(hug['arrays']['path'])
    for row in hug['summary']:
        mode=row['controller'];v=arrays[mode+'__REPAIR'];b=arrays[mode+'__BASE']
        assert v.shape==b.shape==(436,5,7)
        assert abs(v[:,:,6].mean()*100-row['HDscore_times100'])<1e-9
        assert abs(b[:,:,6].mean()*100-row['Base_HDscore_times100'])<1e-9
        records.append(dict(label=label,family=family,evaluation='HUGSIM '+mode,unit='HDscore x100',
            selected=row['HDscore_times100'],Base=row['Base_HDscore_times100'],delta=row['delta'],
            CI=row['paired_reconstruction_95pct'],CI_unit=str(row['reconstruction_groups'])+' reconstruction groups',
            per_noise=row['per_noise_HDscore_times100'],source=ref(hpth),arrays=hug['arrays']))
    return records

def compute(data):
    binding_path=X/'resources/FINAL_TRANSFER_BINDING_V3.json';binding=read(binding_path)
    records=one(binding['root'],'IL 主方法seed20261027','IL')
    for entry in data['transfers']:
        if not entry['acceptance']:continue
        family=entry['acceptance']['family']
        label=('RL K32最高PDMS附加迁移' if family=='RL' else 'IL '+Path(entry['root']).name)
        records+=one(entry['root'],label,family)
    return dict(status='COMPLETE_READONLY_BOUND_FROZEN_TRANSFER_SUMMARY',records=records,
        main_binding=ref(binding_path),
        all_means_checked_against_accepted_raw_arrays=True,
        no_new_rollouts_or_training_or_selection=True,
        intervals_are_not_training_seed_confidence_intervals=True)
