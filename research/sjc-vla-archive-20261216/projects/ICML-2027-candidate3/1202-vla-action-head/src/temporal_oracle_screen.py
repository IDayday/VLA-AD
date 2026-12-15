"""Estimate adjacent-pair headroom under actual native EC and equal-information unary surrogates."""
import numpy as np
from pathlib import Path
from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def rep(values,sessions):
    _,i=np.unique(sessions,return_inverse=True);n=i.max()+1;r=np.random.default_rng(120207)
    pick=r.integers(n,size=(4000,n));s=np.bincount(i,weights=values,minlength=n);c=np.bincount(i,minlength=n)
    return {'mean':float(values.mean()),'ci95':np.quantile(s[pick].sum(1)/c[pick].sum(1),[.025,.975]).tolist()}


def main():
    with np.load(ROOT/'cache/recourse_native/train-1024/pairs.npz') as z:
        ss=z['session'];role=z['partition'];m=z['metrics_next'];p=z['metrics_prev'][:,:,-1]
        gates=m[:,:,[0,1,4,6]].prod(-1);cur=m[:,:,-1]
        ec=z['ec'].astype(float)
        values=.5*(p[:,:,None]+cur[:,None,:])+(.5/8)*gates[:,None,:]*(ec-cur[:,None,:]/np.maximum(gates[:,None,:],1e-8))
        prev_arr=z['token_prev'];next_arr=z['token_next'];left_ids=z['ids_prev'];right_ids=z['ids_next']
    with np.load(ROOT/'cache/recourse-frame-predictions/predictions.npz') as z:
        lk={t:i for i,t in enumerate(z['token'])}
        a=[lk[t] for t in prev_arr];b=[lk[t] for t in next_arr]
        if not (np.array_equal(z['ids'][a],left_ids) and np.array_equal(z['ids'][b],right_ids)):raise ValueError('Action labels do not match')
        pred=z['pred'];base=pred[:,:,9]+.025*pred[:,:,10];pa,pb=base[a],base[b]
    out={}
    for size in (4,8,16,64):
        aa=pa.argsort(-1)[:,-size:][:,::-1];bb=pb.argsort(-1)[:,-size:][:,::-1]
        rows=np.arange(len(aa))[:,None,None]
        y=values[rows,aa[:,:,None],bb[:,None,:]]
        pri_a=np.take_along_axis(pa,aa,axis=1);pri_b=np.take_along_axis(pb,bb,axis=1)
        def soft(v):
            h=np.exp((v-v.max(1,keepdims=True))/.04);return h/h.sum(1,keepdims=True)
        wa,wb=soft(pri_a),soft(pri_b)
        row=(y*wb[:,None,:]).sum(-1);col=(y*wa[:,:,None]).sum(1)
        e=1e-9*(pri_a[:,:,None]+pri_b[:,None,:])
        a0=(row+1e-9*pri_a).argmax(1);b0=(col+1e-9*pri_b).argmax(1)
        v=y.reshape(len(y),-1).max(1);unary=y[np.arange(len(y)),a0,b0]
        at=y[:,0,:].max(1);orig=y[:,0,0]
        residual=y-row[:,:,None]-col[:,None,:]+(row*wa).sum(1)[:,None,None]
        dic={}
        for part in np.unique(role):
            use=role==part
            dic[str(part)]={k:rep(item[use],ss[use]) for k,item in [('joint_oracle',v),('optimized_unary_surrogates',unary),
              ('unary_oracle_regret',v-unary),('baseline_pair',orig),('joint_minus_fixed_previous',v-at),
              ('behavior_weighted_interaction_rms',np.sqrt((residual**2*wa[:,:,None]*wb[:,None,:]).sum((1,2))))]}
        out[str(size)]=dic
    path=ROOT/'evidence/temporal-credit-screen-v1.json'
    atomic_json(path,{'status':'PASS','scope':'exploratory reuse of original 1024 TRAIN pairs; the pair optimum sees both outcomes',
               'observation_streams':len(values),'source':'recourse_native/train-1024','temperature':.04,'support':out})
    for k,r in out.items():
        print(k,{m:(round(100*v['mean'],3),[round(100*j,3) for j in v['ci95']]) for m,v in r['holdout'].items() if m in ('joint_oracle','unary_oracle_regret','joint_minus_fixed_previous')})
if __name__=='__main__':main()
