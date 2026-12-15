"""Bound the effect of temporal coupling after fixing the marginal action law at each logged observation."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from controller_results import bootstrap
from demo_alignment import geometry
from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]
SUPPORT={'top4':(0,1,2,3),'top8':tuple(range(8)),'concentrated8':(0,0,0,0,1,2,3,4)}
SIMPLE=('shared_rank','length','lateral','angle','geometric_cell')


def assignments(matrix):
    return np.stack([linear_sum_assignment(m,maximize=True)[1] for m in matrix])


def build(d,f,lookup,table,slots):
    n=len(d['token_prev'])
    row=np.arange(n)[:,None]
    frame_keys=('prev','next')
    out={}
    for k in frame_keys:
        ix=np.array([lookup[t] for t in d['token_'+k]])
        ids=d['ids_'+k]
        if not np.array_equal(f['ids'][ix],ids):raise ValueError('Wrong candidate roster')
        pred=f['pred'][ix]
        ordered=np.argsort(-(pred[:,:,9]+.025*pred[:,:,10]),axis=1,kind='stable')
        idx=ordered[:,slots]
        options=ids[row,idx]
        state=f['aux'][ix]
        xy=geometry(table,state[:,16],state[:,18],options)
        start=np.zeros_like(xy[:,:,:1])
        arc=np.linalg.norm(np.diff(np.concatenate((start,xy),axis=2),axis=2),axis=-1).sum(-1)
        y=xy[:,:,-1,1]
        angle=np.arctan2(y,xy[:,:,-1,0])
        order={'shared_rank':np.broadcast_to(np.arange(idx.shape[1]),idx.shape)}
        for key,val in [('length',arc),('lateral',y),('angle',angle)]:
            order[key]=np.argsort(val,axis=1,kind='stable')
        order['geometric_cell']=np.lexsort((arc,np.rint(y/.75)),axis=1)
        m=d['metrics_'+k][row,idx]
        out[k]={'ids':idx,'priority':ordered,'sort':order,'value':m[:,:,-1],
                'gate':m[:,:,[0,1,4,6]].prod(-1),'est_gate':pred[row,idx][:,:,[0,1,4,6]].prod(-1)}
    left,right=out['prev'],out['next']
    ec=d['ec'][row[:,:,None],left['ids'][:,:,None],right['ids'][:,None,:]]
    intrinsic=right['value'].mean(1)
    baseline=.875*intrinsic
    bonus=.125*ec*right['gate'][:,None,:]
    policies={'independent':baseline+bonus.mean(axis=(1,2)),
              'greedy':.875*right['value'][:,0]+bonus[:,0,0]}
    for name in SIMPLE:
        p=left['sort'][name];q=right['sort'][name]
        policies[name]=baseline+bonus[row,p,q].mean(1)
        if not np.array_equal(np.sort(p,axis=1),np.sort(q,axis=1)) or not np.allclose(right['value'][row,q].mean(1),intrinsic):
            raise ValueError('The proposed intervention changed single-frame actions')
    for name,obj in [('oracle_matching',bonus),('causal_matching',ec*right['est_gate'][:,None,:])]:
        q=assignments(obj)
        p=left['sort']['shared_rank']
        policies[name]=baseline+bonus[row,p,q].mean(1)
        if not np.array_equal(np.sort(q,axis=1),p):raise ValueError('Pair assignment changed the action weights')
    base_total=.5*left['value'].mean(1)
    policies_total={k:base_total+.5*v for k,v in policies.items()}
    policies_total['greedy']=.5*(left['value'][:,0]+policies['greedy'])
    return policies,policies_total,{'nonEC_next':intrinsic,'nonEC_prev':left['value'].mean(1),
             'greedy_nonEC_next':right['value'][:,0],'greedy_nonEC_prev':left['value'][:,0]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    with np.load(ROOT/'cache/recourse_native/train-1024/pairs.npz') as z:
        ix=np.arange(len(z['session']))
        if a.smoke:ix=np.r_[ix[z['partition']=='train'][:8],ix[z['partition']=='holdout'][:8]]
        data={k:z[k][ix] for k in ('token_prev','token_next','ids_prev','ids_next','metrics_prev','metrics_next','session','partition','ec')}
    with np.load(ROOT/'cache/recourse-frame-predictions/predictions.npz') as z:
        frame={k:z[k] for k in ('token','ids','aux','pred')}
    with np.load(ROOT/'cache/clean-execution/geometry.npz') as z:
        table={k:z[k] for k in z.files}
    index={t:i for i,t in enumerate(frame['token'])}
    fit=data['partition']=='train'
    held=~fit
    sets={k:build(data,frame,index,table,v) for k,v in SUPPORT.items()}
    chosen=[]
    for name,(policies,_,_) in sets.items():
        bench=max(SIMPLE,key=lambda k:policies[k][fit].mean())
        a0=policies['oracle_matching']
        criterion=min((a0[fit]-policies[k][fit]).mean() for k in (bench,'greedy'))
        chosen.append((criterion,name,bench))
    _,name,bench=max(chosen)
    policies,total,info=sets[name]
    stats={}
    for k,v in policies.items():
        def effect(ctrl):
            summary=bootstrap(data['session'][held],(v-policies[ctrl])[held])
            return {'points':100*summary['mean'],'ci95_points':(100*np.array(summary['ci95'])).tolist()}
        stats[k]={'next_native_points':100*float(v[held].mean()),'two_frame_mean_points':100*float(total[k][held].mean()),
                  'vs_greedy':effect('greedy'),'vs_simple':effect(bench),'vs_independent':effect('independent')}
    oracle=stats['oracle_matching']
    passed=all(oracle[k]['points']>=.40 and oracle[k]['ci95_points'][0]>0 for k in ('vs_greedy','vs_simple'))
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/'choices-comparison.npz',session=data['session'],part=data['partition'],**policies,**info)
    atomic_json(a.out/'summary.json',{'status':'SMOKE' if a.smoke else 'PASS','fits':int(fit.sum()),'holdout':int(held.sum()),
                 'holdout_recordings':len(set(data['session'][held])),'chosen_support':name,'best_fixed_simple':bench,
                 'support_selection_fit':[[float(s),n,b] for s,n,b in chosen],'holdout_policy_results':stats,
                 'rule_met':bool(passed),'fixed_marginal_nonEC_next_points':100*float(info['nonEC_next'][held].mean()),
                 'deterministic_nonEC_next_points':100*float(info['greedy_nonEC_next'][held].mean()),
                 'scope':'prior TRAIN feasibility pairs, empirical Hungarian upper bound, no new test or closed-loop score'})
    print(name,bench,passed)


if __name__=='__main__':main()
