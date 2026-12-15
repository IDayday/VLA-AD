"""Scientific gates, separate from process success, exact declared course and exposure."""
from b19_common import *
import argparse

def main(a):
    cfg=read(ROOT/f'configs/{a.branch}_K32_L1_S20261027.json');root=branch_root(a.branch)
    run=root/'workflow/runs'/cfg['name']/a.scope
    summary=read(run/'COMPLETE.json');assert summary['status']=='COMPLETE_B13_CORE_COURSE' and summary['course']=='DIRECT3'
    rows=[]
    for epoch in range(1,5):
        d=read(run/f'epoch{epoch}/COMPLETE.json');assert d['calls']==3 and d['engineering_only']==(a.scope!='formal')
        assert d['exposed']==(64 if a.scope=='real16' else 32768)
        ranks=[read(run/f'epoch{epoch}/rank{rank:02d}_FINAL.json') for rank in range(16)]
        assert len({r['weights_sha256'] for r in ranks})==1
        exposure=[read(run/f'epoch{epoch}/rank{rank:02d}_EXPOSURE.json') for rank in range(16)]
        assert len({i for row in exposure for i in row['indices']})==32
        assert all(__import__('math').isfinite(x['gradient']) for x in d['trace'])
        rows.append(ref(run/f'epoch{epoch}/COMPLETE.json'))
    save(root/f'acceptance/A3_{a.scope.upper()}_V1.json',dict(status='PASS_B19_OWN_A3_'+a.scope.upper(),
         branch=a.branch,seed=20261027,course='DIRECT3',epochs=4,global_batch=32,all_16_rank_weights_equal=True,
         native_initialization=ref(root/'acceptance/A3_FACTORY_DSW_V1.json'),epochs_accepted=rows,engineering_only=a.scope!='formal'))
    print('B19_A3_COURSE_ACCEPTED',a.branch,a.scope,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);p.add_argument('--scope',default='formal');main(p.parse_args())
