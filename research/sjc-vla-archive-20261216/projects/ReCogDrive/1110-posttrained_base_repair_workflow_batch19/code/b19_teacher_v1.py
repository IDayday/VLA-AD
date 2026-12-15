"""Early exact G5 endpoints on the original 32768 TRAIN cases; retained inputs."""
from b19_common import *
import argparse,concurrent.futures

def main(branch):
    import numpy as np
    root=branch_root(branch);manifest=read(root/'resources/FEEDBACK_CASES.json')
    ids=np.array(manifest['teacher32']);assert len(ids)==32768
    library=read(root/'library/COMPLETE.json');unit=np.load(library['artifact']['path'])['delta']
    out=root/'feedback/teacher';out.mkdir(parents=True,exist_ok=False)
    delta=np.lib.format.open_memmap(out/'delta.npy',mode='w+',dtype=np.float32,shape=(115434,33,384))
    for j in range(0,115434,512):delta[j:j+512]=unit[None]
    delta.flush();target=np.empty((len(ids),33,8,3),np.float32)
    def one(i):
        case=manifest['cases'][int(i)];d=read(root/'feedback/K32/formal/cases'/case['token']/'COMPLETE.json')
        assert d['teacher32'] and d['doses']==[1.] and d['library']==ref(root/'library/COMPLETE.json')
        with np.load(d['arrays']['path']) as z:
            assert np.array_equal(z['delta'][0],unit)
            return z['teacher_final'][0].copy()
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        for j,value in enumerate(pool.map(one,ids)):
            target[j]=value
            if (j+1)%200==0:progress(j+1,len(ids),'b19_exact_G5_teacher_'+branch)
    assert np.isfinite(target).all()
    art=npz(out/'TEACHER32.npz',indices=ids,final_states=target)
    save(out/'COMPLETE.json',dict(status='READY_B19_EXACT_OWN_G_TEACHER32',scenes=len(ids),candidates=33,
        teacher_final=art,delta_path=str(out/'delta.npy'),library=ref(root/'library/COMPLETE.json'),
        original_TRAIN_indices_unchanged=True,own_updated_frozen_G=True,teacher_is_true_G5_endpoint=True))
    print('B19_EXACT_OWN_G_TEACHER_READY',branch,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
