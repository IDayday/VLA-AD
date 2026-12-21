"""Post-selection, privileged diagnostics on validation only. No model or hyperparameter search."""
import os,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,os.environ['J'])
from metrics26 import summary
def combine(p):
    nc,dac,ep,ttc,c,_=p.transpose(2,0,1)
    return nc*dac*(5*ep+5*ttc+2*c)/12
def run():
    root=Path(os.environ['OUT'])/'dense'
    ref=json.loads((root/'inner-19.json').read_bytes())
    assert ref['seeds']==[19]
    results={}
    for name in ['parent','state','vlm','current','history','visual','sides']:
        with np.load(root/'private-readouts'/(name+'.npz'),allow_pickle=False) as f:
            q,p,y,logs=(f[k] for k in ['q','p','y','logs'])
        if name=='parent': truth,log0=y,logs
        np.testing.assert_array_equal(y,truth)
        np.testing.assert_array_equal(logs,log0)
        np.testing.assert_allclose(combine(p),q,atol=2e-6,rtol=0)
        assert q.shape==(3*len(logs),16) and len(logs)==1646
        s=y[...,0].astype(float)
        i=np.arange(len(s))
        order=np.argsort(-q,axis=1,kind='stable')
        w,r=order[:,0],order[:,1]
        assert np.array_equal(w,q.argmax(1))
        best=s[i,w]
        err=q-s
        raw={'selected':best,'bias_winner':err[i,w],'bias_all':err.mean(1),
             'bias_excess':err[i,w]-err.mean(1),'top2_oracle':np.maximum(best,s[i,r]),
             'top4_oracle':np.take_along_axis(s,order[:,:4],axis=1).max(1),
             'gap_lt5':q[i,w]-q[i,r]<.05,
             'runner_gain30':s[i,r]-best>=.30,
             'top2_repair':(best<.6)&(s[i,r]>=.9)}
        # Counterfactual swaps are upper-level evidence about errors, never inputs or fitted weights.
        for label,ids in [('NC',[0]),('DAC',[1]),('EP',[2]),('TTC',[3]),('comfort',[4]),('DAC_TTC',[1,3])]:
            alt=p.copy()
            for j in ids:alt[...,j]=y[...,1+j]
            raw['swap_'+label]=s[i,combine(alt).argmax(1)]-best
        agg=summary({k:v.reshape(3,-1).mean(0,dtype=float) for k,v in raw.items()},logs)
        assert abs(agg['selected'][0]-ref['levels'][name]['S'][0])<1e-4
        results[name]=agg
    (root/'decision.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
