"""Own native feedback, exact memoization and actual16 independent acceptance."""
from b19_common import *
import argparse

def setup_private(branch):
    os.environ['B19_BRANCH']=branch;sys.path.insert(0,str(ROOT/'frozen/workflow_v1'))
    import b13_common as ctx
    assert ctx.RUN==branch_root(branch) and ctx.IL==branch_root(branch)/'baseline_context'
    ctx.environment('feedback_accept/'+branch,'v2')

def main(a):
    setup_private(a.branch)
    import numpy as np
    root=branch_root(a.branch);manifest=read(root/'resources/FEEDBACK_CASES.json');unit=np.load(read(root/'library/COMPLETE.json')['artifact']['path'])['delta']
    ids=manifest['teacher32'][:1 if a.action=='DSW' else 128];examples=[]
    for i in ids:
        c=manifest['cases'][i];d=read(root/f'feedback/K32/{a.action}/cases'/c['token']/'COMPLETE.json')
        z=np.load(d['arrays']['path'])
        assert d['library']==ref(root/'library/COMPLETE.json') and d['doses']==[1.] and d['K']==32
        assert z['states'].dtype==np.float64 and z['trajectories'].shape==(1,33,5,8,3)
        assert np.array_equal(z['delta'][0],unit) and z['teacher_final'].shape==(1,33,8,3)
        assert all(np.isfinite(z[k]).all() for k in z.files)
        assert np.max(abs(z['conditional_own'][0,0]-c['base_own']))<1e-8
        examples.append(dict(index=i,source=ref(root/f'feedback/K32/{a.action}/cases'/c['token']/'COMPLETE.json')))
    if a.action=='DSW':
        from b13_v2_metric import initialize,score_bundle
        c=manifest['cases'][ids[0]]
        with np.load(read(root/'feedback/K32/DSW/cases'/c['token']/'COMPLETE.json')['arrays']['path']) as z:
            plans=z['trajectories'];terms=z['terms'].copy();states=z['states'].copy()
        job=dict(case=c,records=[dict(arm=f'0:{k}',noise=n,trajectory=plans[0,k,n]) for k in [1,32] for n in range(5)])
        initialize();plain=score_bundle(job)
        from b13_v2_fast_score import initialize as fast_initialize,score_bundle as fast_score
        fast_initialize();fast=fast_score(job);errors=[]
        for old,new in zip(plain['records'],fast['records']):
            _,k=map(int,old['arm'].split(':'));n=old['noise']
            for name in ['states','terms','components','weighted_metrics','weighted_weights']:
                error=float(np.max(abs(old['policy'][name]-new['policy'][name])));assert error<1e-10;errors.append(error)
            assert float(np.max(abs(old['policy']['terms']-terms[0,k,n])))<1e-10
            assert float(np.max(abs(old['policy']['states']-states[0,k,n])))<1e-10
        save(root/'acceptance/FEEDBACK_DSW_V1.json',dict(status='PASS_B19_OWN_FULL_FEEDBACK_DSW',scenes=1,
             own_Base_neighbors=True,memoization_max_error=max(errors),comparison_records=len(plain['records']),
             all_33_candidates_and5noises_saved=True,examples=examples))
    else:
        workers=[read(root/f'feedback/K32/real16/workers/all/rank{rank:03d}/COMPLETE.json') for rank in range(64)]
        assert all(d['scenes']==2 for d in workers) and len({d['physical_device'] for d in workers})==16
        save(root/'acceptance/FEEDBACK_REAL16_V1.json',dict(status='PASS_B19_OWN_FULL_FEEDBACK_REAL16',
             scenes=128,workers=64,actual_devices=16,processes_per_GPU=4,examples=examples))
    print('B19_FEEDBACK_ACCEPTED',a.branch,a.action,len(ids),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['DSW','real16']);p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args())
