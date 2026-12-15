"""Match two small risk models on the command, changing only the native label position."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from post_interpolation_enriched import Actor, M, TASK, array, atomic_file, bind, good_alternative, mapper, ordinary, read, unchanged
from post_interpolation_enriched_eval import K, ROOT as STUDY, read_scores


ROOT=STUDY/'matched-labels'
PILOT=STUDY/'A'
PLAN=TASK/'research/edge-post-interpolation-labels-control.md'
WIDTH=192+24+32+2
ROLES=('original-slot-labels','actual-command-labels')
SEED=271633
BATCH=32
STEPS=192


class SafetyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,64),nn.GELU(),nn.Linear(64,3))

    def forward(self,x):
        return self.predict(x)


def study_lock():
    gate=PILOT/'enriched-accepted.json'
    if read(gate)['gate']!='CONTINUE_MATCHED_LABEL_TRAINING':
        raise ValueError('Source opportunity failed the predeclared full-A gate')
    geometry=PILOT/'geometry.json'
    receipt={'plan':bind(PLAN),'implementation':bind(Path(__file__)),'execution':bind(geometry),
             'opportunity':bind(gate),'frozen_B':bind(ordinary.BASE),'seed':SEED,'steps':STEPS,'scene_batch':BATCH,
             'B_default':True,'relative_progress':.95,'max_predicted_single_risk_loss':.025,'min_joint_risk_reduction':.08,
             'continue_min_held_recoveries_net':2,'continue_min_held_net_advantage_over_same_capacity_original':2,
             'continue_min_held_design_weighted_progress_delta':-.005}
    unchanged(ROOT/'frozen.json',receipt)
    return bind(ROOT/'frozen.json')


def capture(model,obs):
    states=[]
    def remember(module,args):
        states.append(args[0][...,:model.core.WIDTH])
    connection=model.model.proposals.value.register_forward_pre_hook(remember)
    try:
        path,logits=model.model.proposals(*obs)
    finally:
        connection.remove()
    if len(states)!=1:
        raise ValueError('Expected a single frozen G2 candidate embedding tensor for this observation batch')
    return path,logits.sigmoid(),states[0]


def features(model,obs,anchor,idx,poses,scores):
    state=obs[-1]/obs[-1].new_tensor(model.core.STATE_SCALE)
    idx_t=torch.from_numpy(idx)
    selected=anchor[torch.arange(len(idx))[:,None],idx_t]
    safety=scores[torch.arange(len(idx))[:,None],idx_t]
    past=state[:,None,:].expand(-1,K,-1)
    position=model.core.encode(torch.from_numpy(np.ascontiguousarray(poses))).flatten(-2)
    value=torch.cat((selected,past,position,safety),dim=-1)
    if value.shape!=(len(idx),K,WIDTH) or not torch.isfinite(value).all():
        raise ValueError('Each actual command must have its exact matching causal observation and slot embedding')
    return value


@torch.inference_mode()
def export(smoke):
    frozen=study_lock()
    torch.set_num_threads(4)
    home=ROOT/('smoke' if smoke else 'source')
    with np.load(PILOT/'commands.npz',allow_pickle=False) as raw:
        data={k:raw[k] for k in raw.files}
    scoring={protocol:read_scores(PILOT,protocol,data,False)[:2] for protocol in ('v1','v2')}
    subset=(np.r_[np.flatnonzero(data['role']==0)[:8],np.flatnonzero(data['role']==1)[:8]] if smoke
            else np.arange(len(data['tokens'])))
    if len(subset)!=(16 if smoke else 1753):
        raise ValueError('Incorrect complete source labels coverage')
    model=Actor(ordinary.BASE)
    store=mapper('TRAIN')
    aux=array('TRAIN','aux')
    state=np.empty((len(subset),K,WIDTH),np.float32)
    max_error=0.
    for start in range(0,len(subset),BATCH):
        rows=subset[start:start+BATCH]
        idx=data['source_positions'][rows]
        cache=store.gather(idx)
        obs=model.model.observations(cache['z'],cache['query'],torch.from_numpy(aux[idx]))
        proposals,score,latent=capture(model,obs)
        slots=data['slots'][rows]
        true_pose=proposals.numpy()[np.arange(len(rows))[:,None],slots]
        delta=float(np.abs(true_pose-data['poses'][rows,:K]).max())
        max_error=max(max_error,delta)
        state[start:start+len(rows)]=features(model,obs,latent,slots,data['poses'][rows,K:][:,::-1],score).numpy()
    if max_error>.003:
        raise ValueError(f'Frozen learned score features refer to different physical proposal slots: {max_error}')
    out=home/'supervision.npz'
    labels={k:data[k][subset] for k in ('tokens','recordings','counts','role','natural','stratified','weight','stratum')}
    labels.update(features=state,**{f'{protocol}_{kind}':value[subset] for protocol,pair in scoring.items()
                                   for kind,value in zip(('original','actual'),pair,strict=True)})
    home.mkdir(exist_ok=True,parents=True)
    if not out.exists():
        atomic_file(out,lambda f:np.savez_compressed(f,**labels))
    else:
        with np.load(out,allow_pickle=False) as old:
            if set(old.files)!=set(labels) or any(not np.array_equal(labels[k],old[k]) for k in labels):
                raise ValueError('The matched feature and label payload changed')
    proof={'frozen':frozen,'supervision':bind(out),'rows':len(state),'features_per_slot':WIDTH,
           'loaded_original_proposal_max_error_m_or_rad':max_error,'capture_batch_size':BATCH,
           'causal_observations':store.plan_sha,'training_role_sizes':np.bincount(labels['role']).tolist()}
    unchanged(home/'complete.json',proof)
    print(proof,flush=True)


def loss(raw,target,valid):
    safety=F.binary_cross_entropy_with_logits(raw[...,:2],1-target[...,:2],reduction='none',pos_weight=raw.new_full((2,),4)).mean(-1)
    progress=F.smooth_l1_loss(raw[...,2].sigmoid(),target[...,2],beta=.10,reduction='none')
    return (((safety+progress)*valid).sum(-1)/valid.sum(-1)).mean()


def choose(raw,valid):
    predicted=raw.sigmoid().detach().cpu().numpy()
    improvement=predicted[:,:1,:2]-predicted[...,:2]
    above=(predicted[...,2]>=.95*predicted[:,:1,2])
    risk=improvement.sum(-1)
    alternative=valid&above&(improvement>=-.025).all(-1)&(risk>.08)
    same_B=np.zeros(alternative.shape,dtype=bool)
    same_B[:,0]=True
    score=np.where(alternative|same_B,risk,-np.inf)
    return score.argmax(1)


def weighted_ci(values,weights,recordings,seed=SEED):
    use=weights>0
    _,group=np.unique(recordings[use],return_inverse=True)
    total=np.bincount(group,weights=values[use]*weights[use])
    sizes=np.bincount(group,weights=weights[use])
    count=len(total)
    point=float(total.sum()/sizes.sum())
    draws=np.random.default_rng(seed).multinomial(count,np.ones(count)/count,size=5000)
    return {'difference':point,'recording_bootstrap_95':np.quantile((draws@total)/(draws@sizes),[.025,.975]).tolist(),
            'observed_recordings':count,'observed_scenes':int(use.sum())}


def evaluate(scores,picked,mask,source):
    n=len(picked)
    base=scores[:,0]
    want=scores[np.arange(n),picked]
    improves=good_alternative(want[:,None],base[:,None],np.ones((n,1),bool))[:,0]
    harms=(want[:,:2]<base[:,:2]-1e-7).any(1)
    data={'selected':picked!=0,'safety_gain':improves,'safety_loss':harms,'net':improves.astype(int)-harms,
          'joint_safety_score_delta':(want[:,:2]-base[:,:2]).sum(-1),'progress_delta':want[:,2]-base[:,2]}
    if not mask[np.arange(n),picked].all():
        raise ValueError('Deployed readout picked an unavailable slot')
    summaries={}
    for name,weights in (('observed_panel',np.ones(n)),('independent_natural',source['natural'].astype(float)),
                         ('original_population_design_weighted',source['weight'])):
        if not np.any(weights):
            continue
        use=weights>0
        summaries[name]={'values':{k:weighted_ci(v,weights,source['recordings']) for k,v in data.items()},
                         'changed':int(data['selected'][use].sum()),'improved':int(improves[use].sum()),
                         'harmed':int(harms[use].sum()),'net':int(data['net'][use].sum()),
                         'recordings_with_improvement':len(set(source['recordings'][use&improves]))}
    return summaries,data


def train(smoke):
    frozen=study_lock()
    torch.set_num_threads(4)
    directory=ROOT/('smoke' if smoke else 'source')
    dataset=directory/'supervision.npz'
    old=read(directory/'complete.json')
    if old['frozen']!=frozen or old['supervision']!=bind(dataset):
        raise ValueError('Matched-label training requires frozen exact same physical commands and causal observations')
    with np.load(dataset,allow_pickle=False) as raw:
        data={k:raw[k] for k in raw.files}
    fit,held=np.flatnonzero(data['role']==0),np.flatnonzero(data['role']==1)
    if set(data['recordings'][fit])&set(data['recordings'][held]) or (not smoke and (len(fit),len(held))!=(1203,550)):
        raise ValueError('The fit and held recording split changed')
    x=torch.from_numpy(data['features'])
    valid=np.arange(K)[None]<data['counts'][:,None]
    bits=torch.from_numpy(valid)
    torch.manual_seed(SEED)
    base=SafetyHead()
    initial=directory/'initial.pt'
    if not initial.exists():
        atomic_file(initial,lambda f:torch.save(base.state_dict(),f))
    else:
        check=torch.load(initial,map_location='cpu',weights_only=True)
        if any(not torch.equal(check[k],p) for k,p in base.state_dict().items()):
            raise ValueError('The two arms must start from the same frozen initialization')
    order=np.random.default_rng(SEED).choice(fit,size=(1 if smoke else STEPS,BATCH),replace=True)
    held_rows={k:data[k][held] for k in ('tokens','recordings','natural','weight','role')}
    results={}
    predictions={}
    for name,label in zip(ROLES,('v2_original','v2_actual'),strict=True):
        model=SafetyHead()
        model.load_state_dict(base.state_dict(),strict=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=.03)
        target=torch.tensor(data[label],dtype=torch.float32)
        for rows in order:
            optimizer.zero_grad(set_to_none=True)
            cost=loss(model(x[rows]),target[rows],bits[rows])
            if not torch.isfinite(cost):
                raise ValueError('Non-finite native metric fit')
            cost.backward()
            optimizer.step()
        checkpoint=directory/(name+'.pt')
        if not checkpoint.exists():
            atomic_file(checkpoint,lambda f:torch.save(model.state_dict(),f))
        else:
            check=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if any(not torch.equal(check[k],p) for k,p in model.state_dict().items()):
                raise ValueError('Existing matched-label checkpoint differs from deterministic isolated calibration')
        with torch.inference_mode():
            raw=model.eval()(x[held])
            chose=choose(raw,valid[held])
            probabilities=raw.sigmoid().numpy()
        predictions[name]=chose
        out={'last_train_loss':float(cost.detach()),'checkpoint':bind(checkpoint),'score_label_source':label,
             'computational_parameters':sum(w.numel() for w in model.parameters()),'rounds':len(order), 'actual':{}}
        for protocol in ('v1','v2'):
            metrics=data[protocol+'_actual'][held]
            out['actual'][protocol],_=evaluate(metrics,chose,valid[held],held_rows)
        actual=data['v2_actual'][held].copy()
        actual[...,:2]=1-actual[...,:2]
        out['held_actual_per_slot_mean_abs_error']={k:float(v) for k,v in zip(
            M,np.abs(probabilities-actual)[valid[held]].mean(0),strict=True)}
        results[name]=out
    orig=results[ROLES[0]]['actual']['v2']
    fresh=results[ROLES[1]]['actual']['v2']
    original_net=orig['observed_panel']['net']
    now=fresh['observed_panel']['net']
    designated=fresh['original_population_design_weighted']['values']
    passed=(now>=2 and now-original_net>=2 and designated['joint_safety_score_delta']['difference']>=0
            and designated['progress_delta']['difference']>=-.005)
    ids=held_rows['tokens']
    unchanged(directory/'held-picks.json',{'tokens':ids.tolist(),'slot_rank':{k:v.tolist() for k,v in predictions.items()}})
    result={'frozen':frozen,'receipt':bind(directory/'complete.json'),'same_initial':bind(initial),'identical_batch_seed':SEED,
            'fit_recordings':len(set(data['recordings'][fit])),'held_recordings':len(set(data['recordings'][held])),
            'picks':bind(directory/'held-picks.json'),'matched_arms':results,
            'gate':('SMOKE_ONLY' if smoke else 'CONTINUE_FORMAL_TARGETS' if passed else 'STOP_AT_SOURCE_HELD_GATE')}
    unchanged(directory/'matched-labels-accepted.json',result)
    print(result['gate'],{k:{p:v['actual'][p]['observed_panel'] for p in ('v1','v2')} for k,v in results.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','export','fit'))
    cli.add_argument('--smoke',action='store_true')
    opt=cli.parse_args()
    if opt.phase=='prepare':
        study_lock()
    else:
        {'export':export,'fit':train}[opt.phase](opt.smoke)
