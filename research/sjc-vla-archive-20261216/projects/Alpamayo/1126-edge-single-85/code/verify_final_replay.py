"""Check the named fallback and the active recommendation on a fresh output directory."""
import os
import subprocess
import sys
import numpy as np
from checkpoint import TASK,checked,read,save,digest
def main():
    current=read(TASK/'ACTIVE.json');name=current['id'];assert name=='v010-original-visual'
    receipt=TASK/'records/final-rollback-replay.json'
    if receipt.exists():assert read(receipt)['active_hash']==current['sha256'];return
    result={}
    for requested,expected in [('v008-original-residual','v008-original-residual'),('active',name)]:
        folder=checked(expected);m=folder/'manifests/smoke.json'
        target=TASK/'work/final-rollback-check'/requested
        subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','run',requested,m,target],
                       check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
        deltas=[]
        for c in read(m):
            t=c['token'];a=read(target/(t+'.json'));ref=read(TASK/'work/smoke'/expected/(t+'.json'))
            assert a['archive']==digest(folder/'CHECKPOINT.json') and a['candidate_count']==1 and a['seeds']==ref['seeds']==[20261121]
            deltas.append(float(np.abs(np.asarray(a['plans'])-np.asarray(ref['plans'])).max()))
        assert len(deltas)==4 and max(deltas)<.0002
        result[requested]=dict(version=expected,archive=digest(folder/'CHECKPOINT.json'),cases=4,max_abs=max(deltas))
    assert read(TASK/'ACTIVE.json')==current
    save(receipt,dict(status='accepted',active_hash=current['sha256'],method='Explicit named-version restoration plus active-pointer readback on four real scenes each.',runs=result))
if __name__=='__main__':main()
