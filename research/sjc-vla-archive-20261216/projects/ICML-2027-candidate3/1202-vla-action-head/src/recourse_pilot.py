"""Falsify anticipatory VLA scoring using complete, paired counterfactual response tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pack_labels import atomic_json
from controller_results import bootstrap

ROOT = Path(__file__).resolve().parents[1]


def choose_response(pred, ec, rule):
    # All quantities available to the next policy at its own replanning time.
    val = pred[:, :, 9]
    gate = pred[:, :, [0,1,4,6]].prod(axis=2)
    prior = .025 * pred[:, :, 10]
    independent = (val + prior).argmax(axis=1)
    b, k, _ = ec.shape
    if rule == 'independent':
        return np.broadcast_to(independent[:,None], (b,k)).copy()
    if rule == 'hard_inertia':
        return (val[:,None,:]+prior[:,None,:]+np.log(.01+.99*ec)).argmax(axis=2)
    myopic = (14/16*val[:,None,:]+prior[:,None,:]+2/16*gate[:,None,:]*ec).argmax(axis=2)
    if rule == 'native_greedy':
        return myopic
    if rule != 'release_if_risky':raise ValueError(rule)
    r = np.arange(b)[:,None]
    free = independent[:,None]
    release = (val[r,free] - val[r,myopic] > .03) | (gate[r,free] - gate[r,myopic] > .02)
    return np.where(release, free, myopic)


def make_tables(data, pred_now, pred_next, rule):
    ec = data['ec']; r = np.arange(len(ec))[:,None]; a = np.arange(ec.shape[1])[None,:]
    y0 = data['metrics_prev'][:,:,-1]; yn = data['metrics_next'][:,:,-1]
    gate = data['metrics_next'][:,:,[0,1,4,6]].prod(axis=2)
    now_priority = pred_now[:,:,9] + .025 * pred_now[:,:,10]
    a0 = now_priority.argmax(axis=1)
    following = choose_response(pred_next,ec,rule)
    intrinsic = yn[r,following]
    continuity = gate[r,following] * ec[r,a,following]
    next_full = 14/16*intrinsic + 2/16*continuity
    total = .5*(y0 + next_full)
    # Reference action for the oracle is a truly greedy immediate action, with visible policy tie-break.
    best_now = np.where(y0>=y0.max(axis=1,keepdims=True)-1e-12,now_priority,-np.inf).argmax(axis=1)
    noec_total = .5*(y0+intrinsic)
    oracle_gain = noec_total.max(axis=1)-noec_total[np.arange(len(ec)),best_now]
    reference_next = following[np.arange(len(ec)),a0]
    b0 = reference_next[:,None]
    at_ref_b = (14/16*yn[r,b0] + 2/16*gate[r,b0]*ec[r,a,b0])
    ref_at_ba = (14/16*intrinsic + 2/16*gate[r,following]*ec[r,a0[:,None],following])
    ref_b0 = next_full[np.arange(len(ec)),a0][:,None]
    reference_full = total[np.arange(len(ec)),a0]
    return dict(y0=y0, intrinsic=intrinsic, continuity=continuity, next_full=next_full,
                total=total, priority=now_priority, a0=a0, b=following, r_a_ba=next_full,
                r_a_b0=at_ref_b, r_a0_ba=ref_at_ba, r_a0_b0=np.broadcast_to(ref_b0,next_full.shape),
                oracle_gain=oracle_gain, realized_greedy=reference_full)


def features(pred, aux, scene, ids, command):
    geom = command[ids]; times=np.arange(1,9,dtype=np.float32)*.5
    x,y,h=np.moveaxis(geom,-1,0)
    motion=np.stack([x/(10*times),y/(1+times),np.sin(h),np.cos(h)],axis=-1).reshape(*ids.shape,-1)
    pri=pred[:,:,9]+.025*pred[:,:,10];a0=pri.argmax(axis=1);rows=np.arange(len(ids))
    relative=motion-motion[rows,a0][:,None]
    aux=aux/np.array([12,3,.3]*4+[1]*4+[10,3,3,3]+[1]*4,np.float32)
    kinematic = np.concatenate([motion,relative,np.broadcast_to(aux[:,None,:],(*ids.shape,24))],axis=2)
    visual = np.concatenate([kinematic,pred,np.broadcast_to(scene[:,None,:],(*ids.shape,scene.shape[1]))],axis=2)
    return kinematic.astype(np.float32),visual.astype(np.float32)


def fit_predict(x, targets, fit, dev, seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    mu=x[fit].mean(axis=(0,1));sd=np.maximum(x[fit].std(axis=(0,1)),.05)
    features=torch.from_numpy(np.clip((x-mu)/sd,-10.,10.).astype(np.float32))
    target=targets-targets.mean(axis=1,keepdims=True)
    scale=np.maximum(target[fit].std(axis=(0,1)),.03).astype(np.float32)
    y=torch.from_numpy((target/scale).astype(np.float32))
    model=nn.Sequential(nn.Linear(x.shape[-1],96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,64),nn.GELU(),nn.Linear(64,2))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
    best_loss=float('inf');best=None
    for epoch in range(32):
        model.train();order=rng.permutation(np.flatnonzero(fit))
        for ids in np.array_split(order,max(1,len(order)//32)):
            out=model(features[ids]);out=out-out.mean(1,keepdim=True)
            loss=(out-y[ids]).square().mean();opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            out=model(features[dev]);error=((out-out.mean(1,keepdim=True)-y[dev])**2).mean().item()
        if error<best_loss:
            best_loss=error;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best);model.eval()
    with torch.no_grad():out=model(features).numpy()*scale
    return out-out.mean(1,keepdims=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--matrix',type=Path,required=True);p.add_argument('--pred',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    z=np.load(a.matrix);data={k:z[k] for k in z.files};z.close()
    frame=np.load(a.pred);index={t:i for i,t in enumerate(frame['token'])};pi=np.array([index[t] for t in data['token_prev']]);ni=np.array([index[t] for t in data['token_next']]);
    if not (np.array_equal(frame['ids'][pi],data['ids_prev']) and np.array_equal(frame['ids'][ni],data['ids_next'])):raise ValueError('Counterfactual menu alignment failed')
    now=frame['pred'][pi];nxt=frame['pred'][ni];session=data['session'];train=data['partition']=='train';hold=~train
    distinct=sorted(set(session[train]));internal=set(distinct[::5]);dev=train&np.isin(session,list(internal));fit=train&~dev
    if len(distinct)<10 or set(session[train])&set(session[hold]):raise ValueError('Insufficient independent recordings')
    tables={name:make_tables(data,now,nxt,name) for name in ['independent','hard_inertia','native_greedy','release_if_risky']}
    # Select the strongest causal downstream response in the fitting partition, before the holdout readout.
    downstream=max(tables,key=lambda name:tables[name]['realized_greedy'][fit].mean());t=tables[downstream]
    r=np.arange(len(train));reference=t['a0']
    report={'selected_downstream':downstream,'development_sessions':len(internal),'train_sessions':len(set(session[fit])),
            'holdout_sessions':len(set(session[hold])),'holdout_pairs':int(hold.sum()),'arms':{}}
    for name,tab in tables.items():
        report['arms'][name]={'greedy_pair_score_fit':float(tab['realized_greedy'][fit].mean()),
                             'greedy_pair_score_holdout':float(tab['realized_greedy'][hold].mean()),
                             'oracle_nonEC_headroom_fit':float(tab['oracle_gain'][fit].mean()),
                             'oracle_nonEC_headroom_holdout':bootstrap(session[hold],tab['oracle_gain'][hold]),
                             'response_changed_fraction_fit':float((tab['b']!=tab['b'][r,tab['a0']][:,None])[fit].mean())}
    np.savez_compressed(a.out/'four-corners.npz',token_prev=data['token_prev'],token_next=data['token_next'],session=session,
                        partition=data['partition'],a0=reference,response=t['b'],r_a_ba=t['r_a_ba'],r_a_b0=t['r_a_b0'],
                        r_a0_ba=t['r_a0_ba'],r_a0_b0=t['r_a0_b0'],next_intrinsic=t['intrinsic'],current_intrinsic=t['y0'])
    eligible=float(t['oracle_gain'][fit].mean())>=.003
    report['eligible_for_predictability_test']=eligible
    if not eligible:
        report['result']='STOP: the oracle did not meet the 0.30-point noEC opportunity screen on fitting recordings'
        atomic_json(a.out/'summary.json',report);print(report['result']);return
    geom=np.load(ROOT/'cache/clean_bank/BANK.npz')['poses'];kin,vis=features(now,frame['aux'][pi],frame['scene'][pi],data['ids_prev'],geom)
    target=np.stack([t['intrinsic'],t['continuity']],axis=-1)
    estimates={}
    estimates['kinematic']=fit_predict(kin,target,fit,dev,20261202)
    estimates['visual']=fit_predict(vis,target,fit,dev,20261202)
    perm=np.random.default_rng(134).permutation(target.shape[1]);estimates['permuted_actions']=fit_predict(vis,target[:,perm],fit,dev,20261202)
    policies={'myopic':reference};selected_alpha={}
    for method,estimate in estimates.items():
        for channel,adj in [('full',(14*estimate[:,:,0]+2*estimate[:,:,1])/16),('noEC',estimate[:,:,0]),('EC',estimate[:,:,1]/8)]:
            name=method+'-'+channel
            choices={alpha:(t['priority']+alpha*adj).argmax(1) for alpha in [0.,.25,.5,1.]}
            alpha=max(choices,key=lambda alpha:t['total'][r,choices[alpha]][dev].mean());selected_alpha[name]=alpha;policies[name]=choices[alpha]
    # A learner needs to beat both simple priors with exactly the same future response model.
    baselines=['myopic','kinematic-full','kinematic-noEC','kinematic-EC']
    comparator=max(baselines,key=lambda name:t['total'][r,policies[name]][dev].mean());base=policies[comparator]
    report['best_comparator']=comparator;report['operating_scales']=selected_alpha;report['policies']={}
    primary='visual-full'
    for name,chosen in policies.items():
        diff=t['total'][r,chosen]-t['total'][r,base]
        future=t['intrinsic'][r,chosen]-t['intrinsic'][r,base]
        report['policies'][name]={'actual_mean':float(t['total'][r,chosen][hold].mean()),'changed_now':float((chosen[hold]!=base[hold]).mean()),
            'paired_total':bootstrap(session[hold],diff[hold]),'paired_next_nonEC':bootstrap(session[hold],future[hold]),
            'paired_current_nonEC':bootstrap(session[hold],(t['y0'][r,chosen]-t['y0'][r,base])[hold])}
    m=report['policies'][primary];passed=m['paired_total']['mean']>=.003 and m['paired_total']['ci95'][0]>0 and m['paired_next_nonEC']['mean']>=.001
    report['result']='PASS_TO_LARGER_NATURAL_TEST' if passed else 'STOP: held-out prediction did not satisfy the preregistered advantage'
    atomic_json(a.out/'summary.json',report);print(json.dumps({'result':report['result'],'comparator':comparator,'primary':m},indent=2))

if __name__=='__main__':main()
