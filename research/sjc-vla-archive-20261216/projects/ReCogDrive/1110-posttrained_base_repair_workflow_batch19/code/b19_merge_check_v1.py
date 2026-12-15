"""Independent actual partial-array check during a long CPU policy merge."""
from b19_common import *
import argparse

def main(a):
    print('B19_MERGE_CONTENT_CHECK_ARMED',a.branch,flush=True)
    for _ in range(a.delay_checks):time.sleep(30)
    import numpy as np
    root=branch_root(a.branch);folder=root/'feedback/K32/merged/v1'
    d=read(folder/'LIVE.json');assert d['done']>=4 and d['total']==115434
    meta=read(root/'resources/FEEDBACK_CASES.json');terms=np.load(folder/'L0/terms.npy',mmap_mode='r')
    edge=np.load(folder/'L0/edge.npy',mmap_mode='r');delta=np.load(folder/'L0/delta.npy',mmap_mode='r');rows=[]
    for i in range(4):
        t=terms[i,0];v=t[:,2] if not meta['cases'][i]['previous'] else t[:,0]+edge[i,:,0,0]*(t[:,1]-t[:,0])
        error=float(abs(v-np.array(meta['cases'][i]['base_own'])).max());assert error<1e-8
        assert np.isfinite(terms[i]).all() and np.isfinite(delta[i]).all()
        rows.append(dict(index=i,Base_score_max_error=error))
    save(root/'acceptance/EARLY_MERGE_V1.json',dict(status='PASS_B19_EARLY_FULL_MERGE_CONTENT',time=stamp(),
         progress=d,first_written_scenes=rows,scope='independent partial output check, not full acceptance'))
    print('B19_EARLY_MERGE_CONTENT_PASS',a.branch,d['done'],max(r['Base_score_max_error'] for r in rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES)
    p.add_argument('--delay-checks',type=int,default=0);main(p.parse_args())
