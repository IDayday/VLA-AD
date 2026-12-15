"""Isolate the cost of unknown prior action while granting every diagnostic the same true current unary outcomes."""
import numpy as np
from pack_labels import atomic_json
from policy_credit_panel import BASE
from residual_panel import ROOT,read,sha
from history_sync_screen import summarize

def main():
    p=BASE/'learning/feedback.npz'
    with np.load(p) as z:
        edges=z['edges'];bits=z['bits'];unary=z['unary'];g=z['gate'];role=z['role'];session=z['session'];v1=unary[:,:,0];u=unary[:,:,1]
    with np.load(BASE/'TRAIN/menu.npz') as z:q=z['base'].astype(np.float64)
    source=q.argmax(1);old,cur=edges.T;idx=np.arange(len(edges))
    results={}
    for beta in (.005,.01,.04):
        cost=abs(np.log(.01))*beta;prior=source.copy()
        for first in range(0,len(edges),192):
            sub=slice(first,first+192);ec=np.unpackbits(bits[sub],axis=1).reshape(-1,64,64)
            trans=(q[cur[sub],None,:]-cost*(1-ec)).argmax(2)
            for (i,j),r in zip(edges[sub],trans,strict=True):prior[j]=r[prior[i]]
        outputs={}
        for first in range(0,len(edges),192):
            sub=slice(first,first+192);e=np.unpackbits(bits[sub],axis=1).reshape(-1,64,64)
            a=old[sub];b=cur[sub];ix=np.arange(len(a));true=e[ix,prior[a]];base=e[ix,source[a]]
            probs=q[a]/.025;probs=np.exp(probs-probs.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
            expected=np.einsum('bi,bij->bj',probs,e);flat=e.mean(1)
            refs={'true':true,'unpenalized_previous_oracle':base,'soft_previous_oracle':expected,'uniform_previous':flat,'omit':np.zeros_like(true)}
            for k,comp in refs.items():
                oracle=(.875*u[b]+.125*g[b]*comp).argmax(1)
                action=(q[b]+cost*comp).argmax(1)
                # Evaluate everyone's realized current action under the same actual previous choice.
                native=lambda j:.875*u[b,j]+.125*g[b,j]*true[ix,j]
                native_opt=(.875*u[b]+.125*g[b]*true).max(1)
                gathered={'oracle_native':native(oracle),'native_oracle_regret':native_opt-native(oracle),'vla_native':native(action),
                           'vla_v1':v1[b,action],'vla_action_matches_online':action==prior[b],
                           'bit_match_fraction':((comp>=.5)==true).mean(1)}
                for field,row in gathered.items():outputs.setdefault(k+'/'+field,[]).append(row)
        result={}
        for name,pieces in outputs.items():
            v=np.concatenate(pieces);result[name]={}
            for label in ('fit','val','hold'):
                use=role[cur]==label;result[name][label]=summarize(v[use],session[cur][use])
        results[str(beta)]=result
        print(beta,{k:round(100*result[k+'/native_oracle_regret']['hold']['mean'],4) for k in ('unpenalized_previous_oracle','soft_previous_oracle','uniform_previous','omit')},flush=True)
    atomic_json(ROOT/'evidence/hidden-plan-opportunity-v1.json',{'status':'PASS','source':sha(p),'edges':len(edges),'held_edges':int((role[cur]=='hold').sum()),
        'measure':'Mean lost official conditional current reward with current true unary/gates and the specified incoming-plan approximation. Teacher history is privileged.',
        'results':results})


if __name__=='__main__':main()
