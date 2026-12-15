"""Independent actual16, four-process-per-device latent GT acceptance."""
from b19_common import *
from b19_pair_accept_v1 import check_case
from collections import Counter
import argparse


def main(a):
    import numpy as np
    assert read(ROOT/'acceptance/GT_CONCURRENCY_DSW_V1.json')['status']=='PASS_DSW1_2_4_INDEPENDENT_LATENT_GT_EXACT'
    root=branch_root(a.branch)
    scope='real16_pack4_v1'
    rows=[];devices=[]
    for rank in range(64):
        path=root/f'pairs/workers/{a.phase}/{scope}/rank{rank:03d}/COMPLETE.json'
        d=read(path)
        assert d['engineering_only'] and d['steps']==4 and d['scenes']==1
        assert d['world']==64 and d['rank']==rank and d['workers_per_GPU']==4
        assert d['frozen_parameters_verified'] and d['device_name']=='PPU-ZW810E'
        assert read(d['model']['path'])==read(root/'base/COMPLETE.json')
        devices.append(d['physical_device'])
        rows.append(check_case(Path(d['rows'][0]['result']['path']).parent,a.branch,4))
    assert len(Counter(devices))==16 and set(Counter(devices).values())=={4}
    dsw_scope='DSW_PACK4_v1' if a.phase=='initial' else 'DSW_v2'
    dsw=root/f'pairs/workers/{a.phase}/{dsw_scope}/rank000/COMPLETE.json'
    d=read(dsw);assert d['scenes']==1 and d['steps']==4
    first=read(root/f'pairs/workers/{a.phase}/{scope}/rank000/COMPLETE.json')
    left=Path(d['rows'][0]['result']['path']).parent;right=Path(first['rows'][0]['result']['path']).parent
    assert d['rows'][0]['token']==first['rows'][0]['token']
    compared=[]
    for cap in (.005,.02,.1):
        x=read(left/f'cap{cap:g}/COMPLETE.json');y=read(right/f'cap{cap:g}/COMPLETE.json')
        assert x['selected_index']==y['selected_index']
        assert abs(x['selected']['selection_objective']-y['selected']['selection_objective'])<1e-9
        for key in ('artifact','selected_artifact'):
            with np.load(x[key]['path']) as u,np.load(y[key]['path']) as v:
                assert set(u.files)==set(v.files)
                for name in u.files:
                    assert np.array_equal(u[name],v[name]),(cap,key,name,float(np.max(abs(u[name]-v[name]))))
        compared.append(cap)
    save(root/f'acceptance/REAL16_{a.phase}_PACK4_V1.json',dict(status='PASS_B19_GT_REAL16_UPDATED_BASE_PACK4',
        branch=a.branch,phase=a.phase,workers=64,actual_GPUs=16,workers_per_GPU=4,steps_per_cap=4,
        source_DSW=ref(dsw),DSW_exact_caps=compared,device_counts=dict(Counter(devices)),rows=rows,
        no_Base_parameter_updates=True,formal24_or40_step_case_acceptance_still_required=True,time=stamp()))
    print('B19_S2_PACKED_GT_ACTUAL16_PASS',a.branch,a.phase,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES)
    p.add_argument('--phase',required=True,choices=['initial','A64']);main(p.parse_args())
