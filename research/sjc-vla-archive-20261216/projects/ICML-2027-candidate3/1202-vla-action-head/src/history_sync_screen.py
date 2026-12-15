"""Measure exact finite-horizon dependence on the initial command of a fixed deterministic planner."""
from pathlib import Path
import numpy as np
from pack_labels import atomic_json
from policy_credit_panel import BASE
from residual_panel import ROOT,read,sha

BETAS=(0.,.001,.0025,.005,.01,.02,.04,.08,.15,1.)


def summarize(x,sessions):
    y=np.asarray(x,dtype=float);unit,ix=np.unique(sessions,return_inverse=True);count=np.bincount(ix)
    mass=np.bincount(ix,weights=y)
    g=np.random.default_rng(20261202).integers(len(unit),size=(2000,len(unit)))
    return {'mean':float(y.mean()),'recording_ci95':np.quantile(mass[g].sum(1)/count[g].sum(1),[.025,.975]).tolist()}


def run():
    src=BASE/'learning/feedback.npz';p=BASE/'TRAIN/menu.npz'
    with np.load(src) as z:
        edge=z['edges'];n=len(z['token']);roles=z['role'];session=z['session'];ids=z['ids'];unary=z['unary'];field=z['fields'];fieldnames=z['fields_order'].tolist()
        packed=z['bits'];gates=z['gate'];tok=z['token']
    with np.load(p) as z:np.testing.assert_array_equal(z['ids'],ids);q=z['base'].astype(np.float64)
    if not np.array_equal(np.unique(edge[:,1]).shape,[len(edge)]):raise ValueError('Ambiguous previous state')
    pr=np.full(n,-1,dtype=np.int32);pr[edge[:,1]]=edge[:,0]
    eidx=np.full(n,-1,dtype=np.int32);eidx[edge[:,1]]=np.arange(len(edge))
    if np.any(edge[:,0]>=edge[:,1]):raise ValueError('Roster is not in segment time order')
    current=q.argmax(1);ordered=np.sort(q,axis=1);gap=ordered[:,-1]-ordered[:,-2]
    windows=np.flatnonzero((pr>=0)&(pr[np.maximum(pr,0)]>=0)&(pr[np.maximum(pr[np.maximum(pr,0)],0)]>=0))
    record={}
    for beta in BETAS:
        fee=beta*abs(np.log(.01))
        transition=np.empty((len(edge),64),dtype=np.uint8)
        for off in range(0,len(edge),256):
            take=slice(off,off+256);ec=np.unpackbits(packed[take],axis=1).reshape(-1,64,64).astype(bool)
            transition[take]=(q[edge[take,1],None,:]-fee*(~ec)).argmax(2)
        online=current.copy()
        for k,(i,j) in enumerate(edge):online[j]=transition[k,online[i]]
        result={}
        for h in (1,2,3):
            end=windows;start=end
            steps=[]
            for _ in range(h):steps.append(eidx[start]);start=pr[start]
            pos=np.arange(len(end));mapped=np.broadcast_to(np.arange(64,dtype=np.uint8),(len(end),64)).copy()
            for entries in reversed(steps):mapped=transition[entries[:,None],mapped]
            sorted_m=np.sort(mapped,axis=1);card=1+(sorted_m[:,1:]!=sorted_m[:,:-1]).sum(1)
            plain=mapped[pos,current[start]];actual=online[end]
            if not np.all(mapped[pos,online[start]]==actual) or not np.all(plain[card==1]==actual[card==1]):raise ValueError('Propagation does not reproduce known online actions')
            # Any reachable command at the earliest scored tick must lie within the bounded-penalty band of its best command.
            active=q[start]>=q[start].max(1,keepdims=True)-fee-1e-12
            lo=np.where(active,mapped,255).min(1);hi=np.where(active,mapped,0).max(1)
            stable=card==1;matching=plain==actual
            values={'exact_all_starts':stable,'exact_after_earliest_score_band':lo==hi,'mean_endpoint_count':card,
                    'single_seed_equals_online':matching,'current_only_equals_online':current[end]==actual,
                    'current_margin_alone':gap[end]>fee,'additional_beyond_current_margin':stable&(gap[end]<=fee),
                    'changed_with_unknown_start':~matching,'mean_earliest_band_size':active.sum(1),
                    ' online_v1':unary[end,actual,0],'point_v1':unary[end,plain,0],
                    'online_noec':unary[end,actual,1],'point_noec':unary[end,plain,1]}
            for k in ('no_at_fault_collisions','ego_progress','time_to_collision_within_bound','drivable_area_compliance'):
                m=fieldnames.index(k);values['point_minus_online_'+k]=field[end,plain,m]-field[end,actual,m]
            whole={}
            for role in ('fit','val','hold'):
                keep=roles[end]==role
                whole[role]={'endpoints':int(keep.sum()),'recordings':len(set(session[end][keep])),
                             'metrics':{k.strip():summarize(v[keep],session[end][keep]) for k,v in values.items()},
                             'endpoint_histogram':{str(x):int((card[keep]==x).sum()) for x in np.unique(card[keep])}}
            result[str(h)]=whole
        record[str(beta)]=result
        print(beta,[(h,round(result[str(h)]['hold']['metrics']['exact_all_starts']['mean'],4),
                        round(result[str(h)]['hold']['metrics']['single_seed_equals_online']['mean'],4)) for h in (1,2,3)],flush=True)
    atomic_json(ROOT/'evidence/history-sync-screen-v1.json',{'status':'PASS','source':sha(src),'menu':sha(p),'eligible_three_edge_windows':len(windows),
              'implementation':sha(Path(__file__)),'scope':'Exact historic q supplied for four-observation planner. Diagnostic only.', 'results':record})


if __name__=='__main__':run()
