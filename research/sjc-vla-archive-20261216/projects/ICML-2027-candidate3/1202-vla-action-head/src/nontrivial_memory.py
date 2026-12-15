"""Separate longer-history synchronization that actually changes a driving command from trivial agreement."""
from collections import Counter
from pathlib import Path
import numpy as np
from history_sync_screen import summarize
from pack_labels import atomic_json
from policy_credit_panel import BASE
from residual_panel import ROOT,read,sha

def main():
    f=BASE/'learning/feedback.npz'
    with np.load(f) as z:
        e=z['edges'];u=z['unary'];g=z['gate'];bits=z['bits'];role=z['role'];sessions=z['session'];fac=z['fields'];keys=z['fields_order'].tolist()
    with np.load(BASE/'TRAIN/menu.npz') as z:q=z['base'].astype(float)
    pred=q.argmax(1);n=len(q);old=e[:,0];now=e[:,1];prev=np.full(n,-1,int);prev[now]=old
    eid=np.full(n,-1,int);eid[now]=np.arange(len(e));depth=np.zeros(n,int)
    for i,j in e:depth[j]=depth[i]+1
    eligible=(depth>=3)&(role=='hold');results={}
    for beta in (.005,.01,.04):
        penalty=abs(np.log(.01))*beta;trans=np.empty((len(e),64),np.uint8);competitive=np.empty(len(e),int)
        for k in range(0,len(e),256):
            sl=slice(k,k+256);ec=np.unpackbits(bits[sl],axis=1).reshape(-1,64,64)
            trans[sl]=(q[now[sl],None,:]+penalty*ec).argmax(2)
            competitive[sl]=(q[now[sl]]>=q[now[sl]].max(1,keepdims=True)-penalty-1e-12).sum(1)
        online=pred.copy();one=pred.copy();card1=np.ones(n,int);card3=np.ones(n,int);three=pred.copy()
        for k,(i,j) in enumerate(e):online[j]=trans[k,online[i]];one[j]=trans[k,pred[i]];card1[j]=len(np.unique(trans[k]))
        for j in now:
            head=j;edges=[]
            for _ in range(3):
                if prev[head]<0:break
                edges.append(eid[head]);head=prev[head]
            mapping=np.arange(64)
            for r in reversed(edges):mapping=trans[r,mapping]
            card3[j]=len(np.unique(mapping));three[j]=mapping[pred[head]]
            if card3[j]==1 and three[j]!=online[j]:raise ValueError('Universal merge differs from streaming output')
        sets={'one_transition_suffices':card1==1,
              'three_resolve_and_change_action':(card1>1)&(card3==1)&(three!=pred),
              'three_resolve_and_keep_action':(card1>1)&(card3==1)&(three==pred),
              'unresolved_after_three':card3>1}
        if np.any(np.sum(np.stack(list(sets.values())),axis=0)[eligible]!=1):raise ValueError('Overlapping or missing driving strata')
        def native(act):
            r=u[np.arange(n),act,1].copy();b=act[old].astype(int)*64+act[now].astype(int)
            ec=(bits[np.arange(len(e)),b//8]>>(7-b%8))&1
            r[now]=.875*r[now]+.125*g[now,act[now]]*ec
            return r
        v3=native(three);vbase=native(pred);von=native(online);vone=native(one);out={}
        for name,match in sets.items():
            use=eligible&match
            if not use.any():out[name]={'n':0};continue
            j=np.flatnonzero(use)
            values={'point_equals_online':(three[j]==online[j]),'selected_changes':(three[j]!=pred[j]),'three_differs_from_one_point':(three[j]!=one[j]),'three_minus_one_v2':v3[j]-vone[j],
                 'replay_minus_base_v2':v3[j]-vbase[j],'online_minus_base_v2':von[j]-vbase[j],
                 'replay_minus_base_v1':u[j,three[j],0]-u[j,pred[j],0],'replay_minus_base_noec':u[j,three[j],1]-u[j,pred[j],1]}
            for k in ('ego_progress','no_at_fault_collisions','time_to_collision_within_bound'):
                z=keys.index(k);values['replay_minus_base_'+k]=fac[j,three[j],z]-fac[j,pred[j],z]
            out[name]={'n':len(j),'frequency':summarize(match[eligible],sessions[eligible]),
                       'recordings':len(set(sessions[j])),'metrics':{k:summarize(val,sessions[j]) for k,val in values.items()}}
        results[str(beta)]=out
        x=out['three_resolve_and_change_action'];print(beta,x.get('n'),x.get('frequency',{}).get('mean'),x.get('metrics',{}).get('replay_minus_base_v2',{}).get('mean'),flush=True)
    atomic_json(ROOT/'evidence/nontrivial-memory-v1.json',{'status':'PASS','eligible':int(eligible.sum()),'units':len(set(sessions[eligible])),
        'source':sha(f),'scope':'Old full-history emissions supplied exactly, not a standard one-request deployment.',
        'strata_defined_from_choices_without_native_returns':True,'results':results})


if __name__=='__main__':main()
