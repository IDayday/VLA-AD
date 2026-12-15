"""All populations with this Base's scores, neighbor links and immutable static caches."""
from b19_common import *
import argparse

def prepare(branch):
    setup('feedback_manifest/'+branch,'v2')
    import pandas as pd,numpy as np
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    root=branch_root(branch);data=read(NV/'resources/DATA.json');baseline=read(root/'base/BASELINE.json')
    save(root/'behavior_teacher/COMPLETE.json',read(root/'base/COMPLETE.json'))
    physical=read(B16/'resources/PHYSICAL_INPUTS.json');old=read(physical['cases']['path'])
    assert len(data['rows'])==len(old['cases'])==115434
    cases=[None]*115434
    for pop in ['TRAIN','TUNE','TEST']:
        frames=[pd.read_csv(v['path'],float_precision='round_trip').set_index('index') for v in baseline['populations'][pop]['CSVs']]
        mapping=infer_start_adjacent_mapping(frames[0].reset_index());following={v:k for k,v in mapping.items()}
        for i in data['indices'][pop]:
            c=dict(old['cases'][i]);assert c['token']==data['rows'][i]['token'] and c['population']==pop
            assert c['previous']==mapping.get(c['token']) and c['following']==following.get(c['token'])
            c.update(base_own=[float(f.loc[i,'score']*100) for f in frames],
                baseline_root=str(root/'baseline_context/scores'),baseline_ePDMS_S0=float(frames[0].loc[i,'score']*100),
                is_S0_failure=bool(frames[0].loc[i,'score']<.7))
            # Old components are labels of a different Base: discard, never reuse.
            c.pop('base_components',None);cases[i]=c
    assert all(c is not None for c in cases)
    ids=old['teacher32'];assert len(ids)==32768 and set(ids)<=set(data['indices']['TRAIN'])
    save(root/'resources/FEEDBACK_CASES.json',dict(status='READY_B19_OWN_FULL_FEEDBACK_CASES',cases=cases,
         teacher32=ids,indices=data['indices'],source_base=ref(root/'base/COMPLETE.json'),
         static_caches_reused=True,all_dynamic_labels_are_own_Base=True))
    save(root/'resources/PHYSICAL_INPUTS.json',dict(status='FROZEN_B19_OWN_UPDATED_BASE_PHYSICAL_INPUTS',
         cases=ref(root/'resources/FEEDBACK_CASES.json'),driver_conditions=dict(path=str(root/'input_cache_post/v1/COMPLETE.json')),
         native_head_source=ref(root/'base/COMPLETE.json')))
    print('B19_FULL_FEEDBACK_MANIFEST_READY',branch,len(cases),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);prepare(p.parse_args().branch)
