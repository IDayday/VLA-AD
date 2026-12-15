"""Bound the hidden-history regret induced by arbitrary ties of each privileged-unary proxy."""
import numpy as np
from pack_labels import atomic_json
from policy_credit_panel import BASE
from residual_panel import ROOT,sha
from history_sync_screen import summarize


def main():
    f=BASE/'learning/feedback.npz'
    with np.load(f) as z:e=z['edges'];bits=z['bits'];u=z['unary'][:,:,1].astype(float);g=z['gate'].astype(float);role=z['role'];sessions=z['session']
    with np.load(BASE/'TRAIN/menu.npz') as z:q=z['base'].astype(float)
    left,right=e.T;res={}
    for beta in (.005,.01,.04):
        c=abs(np.log(.01))*beta;teacher=q.argmax(1);plain=teacher.copy();parts={}
        for k in range(0,len(e),256):
            edge=e[k:k+256];ec=np.unpackbits(bits[k:k+256],axis=1).reshape(-1,64,64).astype(float)
            t=(q[edge[:,1],None,:]+c*ec).argmax(2)
            for (i,j),rr in zip(edge,t,strict=True):teacher[j]=rr[teacher[i]]
            ix=np.arange(len(edge));l,r=edge.T;truth=ec[ix,teacher[l]];actual=.875*u[r]+.125*g[r]*truth
            b=q[l]/.025;b=np.exp(b-b.max(1,keepdims=True));b/=b.sum(1,keepdims=True)
            for name,mask in [('omit',np.zeros_like(truth)),('uniform',ec.mean(1)),('soft',np.einsum('bi,bij->bj',b,ec)),('unpenalized',ec[ix,plain[l]])]:
                predicted=.875*u[r]+.125*g[r]*mask;valid=predicted>=predicted.max(1,keepdims=True)-1e-7
                highest=actual.max(1);q_tie=np.where(valid,q[r],-np.inf).argmax(1)
                values={'best_tie_loss':highest-np.where(valid,actual,-np.inf).max(1),
                        'worst_tie_loss':highest-np.where(valid,actual,np.inf).min(1),'base_tie_loss':highest-actual[ix,q_tie],
                        'ties':valid.sum(1),'tie_rate':valid.sum(1)>1}
                for metric,v in values.items():parts.setdefault(name+'/'+metric,[]).append(v)
        keep=role[right]=='hold';res[str(beta)]={k:summarize(np.concatenate(p)[keep],sessions[right][keep]) for k,p in parts.items()}
        print(beta,[(k,round(100*res[str(beta)][k+'/best_tie_loss']['mean'],3),round(100*res[str(beta)][k+'/base_tie_loss']['mean'],3)) for k in ('omit','uniform','soft','unpenalized')],flush=True)
    atomic_json(ROOT/'evidence/hidden-plan-tie-sensitivity-v1.json',{'status':'PASS','tolerance':1e-7,'native':sha(f),
          'measure':'Within the proxy-optimal tie set: lowest/highest true loss and tie broken by original visual score. Only the visual tie rule is implementable conditional on the supplied proxy and oracle unary.',
          'results':res})


if __name__=='__main__':main()
