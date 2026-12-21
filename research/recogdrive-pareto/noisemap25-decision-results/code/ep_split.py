"""Diagnostic only. Partition the exact EP substitution by both winners' replay results."""
import os,sys,hashlib,json
from pathlib import Path
import numpy as np
import torch
p=Path(os.environ['P'])
for d in ['noisemap23-scorer','noisemap24-intent-scorer','noisemap25-decision-audit']:
    sys.path.insert(0,str(p/d))
import components as comp
from eval23 import cache,base
out=Path(os.environ['OUT'])
ref=json.loads((out/'components.json').read_bytes())
old=Path(os.environ['OLD'])
with np.load(old/'recovery/rebuilt/labels.npz',allow_pickle=False) as f:
    rows,y=f['row'],f['y']
parts=[]
for r in range(16):
    with np.load(old/'recovery/rebuilt'/f'part-{r}.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['row'],rows[r::16])
        parts.append(f['p'])
plans=np.stack(parts,axis=1).reshape(256,2,16,8,3)
q,v,pred,weights=comp.infer(old,rows,plans,8,torch.device('cuda'))
assert weights==ref['weights']
for k,a in [('pool',plans),('Q',q),('factors',pred)]:
    assert comp.sha(a.tobytes())==ref['locked_sha256'][k]
assert comp.sha(y.tobytes())==ref['labels_sha256']
y=y.reshape(-1,16,9)
new=pred.copy()
new[...,2]=y[...,3]
i=np.arange(len(y))
j,k=q.argmax(1),comp.formula(new).argmax(1)
a,b=y[i,j],y[i,k]
safe=lambda z:(z[:,[1,2,4]]>=.999999).all(1)
sa,sb=safe(a),safe(b)
groups={'both_pass':sa&sb,'old_only':sa&~sb,'new_only':~sa&sb,'neither':~sa&~sb}
g,_=base.design(Path(os.environ['P1']))
ci=cache.ci_fn(g[rows])
def summary(vals):
    return ci({k:x.reshape(256,2).astype(float) for k,x in vals.items()})
delta=b[:,0].astype(float)-a[:,0]
rows_out={}
for name,mask in groups.items():
    rows_out[name]=summary(dict(share=mask,switched=mask&(j!=k),delta=delta*mask,
        gain=np.maximum(delta,0)*mask,harm=np.maximum(-delta,0)*mask,
        EP_change=(b[:,3].astype(float)-a[:,3])*mask))
mask=sa&sb
np.testing.assert_allclose(delta[mask],(5*(b[mask,3]-a[mask,3])+2*(b[mask,5]-a[mask,5]))/12,rtol=0,atol=1e-6)
overall=summary({'delta':delta,'S':b[:,0]})
for n,key in [('S','S'),('delta','delta_S')]:
    np.testing.assert_allclose(overall[n],ref['subsets']['EP'][key],atol=1e-5,rtol=0)
assert abs(sum(m['delta'][0] for m in rows_out.values())-overall['delta'][0])<1e-6
result=dict(baseline='Dense4096',compared='EP',threshold=.999999,keys=[91,137],
            unconditional_log_weighted_points=rows_out,overall=overall)
(out/'ep-split.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
print({n:d['delta'] for n,d in rows_out.items()})
