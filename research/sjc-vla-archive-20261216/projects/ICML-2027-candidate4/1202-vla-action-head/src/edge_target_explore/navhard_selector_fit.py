"""Test equal-capacity causal action selectors on held source recordings."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from anchor_explore import TASK, read, unchanged
from bc_expand import array,atomic_file,bind,mapper
from navhard_selector_actor import BANK, EXTRA, GEOMETRY, Head, choose, extras
from navhard_selector_source import LOCK, ROLE, ROOT, prepare


MODES={'geometry-regression':('geometry','continuous'),'vision-regression':('vision','continuous'),'vision-hard':('vision','hard')}
SEEDS=(271831,271832,271833)
BASE=2
BUDGET=.15


def contract():
    prepare()
    value={'selector_architecture':bind(Path(__file__).with_name('navhard_selector_actor.py')),'training':bind(Path(__file__)),
           'frozen_source_and_roles':bind(LOCK),'models':MODES,'same_seeds':SEEDS,'steps':160,'batch':32,
           'same_width':64,'source_log_guard':BUDGET,'baseline':BASE,
           'continuous_floors':(-2.,-1.,-.5,0.),'continuous_margins':(0.,.2,.5,1.),
           'classifier_floors':(.45,.55,.65,.75),'classifier_margins':(0.,.05,.10,.20)}
    unchanged(ROOT/'fit-contract.json',value)
    return read(ROOT/'fit-contract.json')


def features():
    contract()
    torch.set_num_threads(1)
    m=mapper('TRAIN')
    aux=array('TRAIN','aux')
    lookup={str(k):i for i,k in enumerate(m.tokens)}
    saved={}
    for role in ROLE:
        folder=ROOT/'source'/role
        actual=read(folder/'accepted.json')
        label=TASK/actual['packed']['path']
        if bind(label)!=actual['packed']:
            raise ValueError('The actual executed source label file changed')
        with np.load(label,allow_pickle=False) as store:
            ids=np.asarray([lookup[t] for t in store['tokens'].tolist()]); modes=store['commands']; data=store['sessions']
        pooled={k:[] for k in ('geometry','geometry-proxy','visual')}
        for offset in range(0,len(ids),32):
            take=ids[offset:offset+32]
            x=m.gather(take)
            received=extras(x['z'],modes[offset:offset+len(take)],torch.from_numpy(aux[take]))
            for n,feature in zip(pooled,received,strict=True):pooled[n].append(feature.numpy())
        features={k:np.concatenate(parts) for k,parts in pooled.items()}
        if any(not np.isfinite(x).all() for x in features.values()):raise ValueError('Incomplete causal source observations')
        output=folder/'causal-inputs.npz'
        atomic_file(output,lambda f:np.savez(f,**features,sessions=data,tokens=m.tokens[ids]))
        saved[role]=bind(output)
    unchanged(ROOT/'features.json',{'physical_source':bind(LOCK),'fit':bind(ROOT/'fit-contract.json'),
                                    'same_backbone':m.plan_sha,'each':saved})


def stage_data(role, mode):
    folder=ROOT/'source'/role
    manifest=read(ROOT/'features.json')['each'][role]
    features=TASK/manifest['path']
    if bind(features)!=manifest:
        raise ValueError('Changed real source model input')
    with np.load(features,allow_pickle=False) as observed, np.load(folder/'labels.npz',allow_pickle=False) as t:
        if not np.array_equal(observed['tokens'],t['tokens']) or not np.array_equal(observed['sessions'],t['sessions']):
            raise ValueError('Causal context and response labels refer to different source scenes')
        columns=('geometry','geometry-proxy' if mode=='geometry' else 'visual')
        x=np.concatenate([observed[n] for n in columns],axis=-1)
        return torch.from_numpy(x), {k:t[k] for k in ('v1','idm','mix_v1','mix_idm','sessions')}


def physical(data):
    first=np.asarray(data['v1'],np.float32)
    second=np.asarray(data['idm'],np.float32)
    return np.stack((first-first[:,[BASE]],second-second[:,[BASE]]),axis=1)


def normalize(mode, table):
    original=table['A'][0]
    average=original.mean(0)
    scale=original.std(0,unbiased=False).clamp(min=1e-4)
    input={role:((x-average)/scale).split((GEOMETRY,EXTRA),dim=1) for role,(x,_) in table.items()}
    return input,{'mode':mode,'mean':average.tolist(),'std':scale.tolist()}


def fitted(label,table,features):
    raw=physical(table['A'][1])
    target=torch.from_numpy(raw)
    near=torch.ones_like(target)
    near[:,1]+=(torch.abs(target[:,1])>=2).float()*3
    if label=='hard':
        label_values=torch.stack((target[:,0]>=-1.,target[:,1]>.5),dim=1).float()
        loss=nn.BCEWithLogitsLoss(reduction='none')
    else:
        label_values=target
        loss=nn.SmoothL1Loss(reduction='none',beta=.65)
    result=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        actor=Head()
        optimizer=torch.optim.AdamW(actor.parameters(),lr=.0015,weight_decay=.01)
        rng=np.random.default_rng(seed)
        source=features['A']
        for order in range(160):
            z=torch.from_numpy(rng.choice(len(raw),size=32,replace=False))
            estimate=actor(*(q[z] for q in source))
            objective=(loss(estimate,label_values[z])*near[z]).mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        result.append(actor.eval().requires_grad_(False))
    return result


def intervals(delta,sessions):
    groups,group,size=np.unique(sessions,return_inverse=True,return_counts=True)
    rng=np.random.default_rng(271834)
    boot=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    draws=(boot@np.bincount(group,weights=delta))/(boot@size)
    return {'value':float(delta.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist()}


def constant(values,k):
    if k=='fixed-hard-mean-half':return values['mix_v1'],values['mix_idm']
    return values['v1'][:,k],values['idm'][:,k]


def static(table):
    B=table['B'][1]
    source_floor=B['v1'][:,BASE].mean()-BUDGET
    members=(0,1,2,'fixed-hard-mean-half')
    keep=[k for k in members if constant(B,k)[0].mean()>=source_floor]
    best=max(keep,key=lambda k:constant(B,k)[1].mean())
    return best


@torch.inference_mode()
def clipped(mode,network,input,table,static_choice):
    frozen=read(ROOT/'fit-contract.json')
    label=MODES[mode][1]
    family='classifier' if label=='hard' else 'continuous'
    selected={role:torch.stack([m(*input[role]) for m in network]).mean(0) for role in ROLE}
    values=table['B'][1]
    v1_floor=values['v1'][:,BASE].mean()-BUDGET
    def evaluate(before,rule):
        use=choose(selected[before],rule)
        score=table[before][1]
        rows=np.arange(len(use))
        v1,idm=score['v1'][rows,use],score['idm'][rows,use]
        return use,v1,idm
    best=None
    registry=[]
    for floor in frozen[family+'_floors']:
        for margin in frozen[family+'_margins']:
            rule={'labels':label,'baseline':BASE,'expected_v1_floor':floor,'estimated_idm_margin':margin}
            choice,lv,iv=evaluate('B',rule)
            row={'rule':rule,'B_logged':float(lv.mean()),'B_idm':float(iv.mean()),'candidate_counts':np.bincount(choice,minlength=3).tolist()}
            registry.append(row)
            if row['B_logged']>=v1_floor and (best is None or row['B_idm']>best['B_idm']+1e-9):best=row
    if best is None:return {'B_candidates':registry,'chosen':None,'positive_C':False}
    rule=best['rule']
    summary={}
    for role in ROLE:
        select,lv,iv=evaluate(role,rule)
        source=table[role][1]
        static_lv,static_iv=constant(source,static_choice)
        v1_delta=intervals(lv-source['v1'][:,BASE],source['sessions'])
        summary[role]={'chosen':np.bincount(select,minlength=3).tolist(),'v1':float(lv.mean()),'IDM':float(iv.mean()),
                       'log_vs_v1_champion':v1_delta,'IDM_vs_best_B_static':intervals(iv-static_iv,source['sessions']),
                       'log_vs_best_B_static':intervals(lv-static_lv,source['sessions'])}
    held=summary['C']
    supported=(held['log_vs_v1_champion']['value']>=-BUDGET and held['IDM_vs_best_B_static']['value']>=.1
               and held['IDM_vs_best_B_static']['ci95'][0]>=0.)
    return {'B_candidates':registry,'chosen':rule,'roles':summary,'positive_C':bool(supported)}


def fit():
    torch.set_num_threads(1)
    registered=contract()
    out=ROOT/'models'
    out.mkdir(exist_ok=True)
    table={role:stage_data(role,'visual') for role in ROLE}
    winner=static(table)
    source_summary={role:{name:{'v1':float(constant(t[1],k)[0].mean()),'IDM':float(constant(t[1],k)[1].mean())}
                              for name,k in zip((*BANK,'fixed-hard-mean-half'),(0,1,2,'fixed-hard-mean-half'),strict=True)}
                    for role,t in table.items()}
    prospects={}
    for display,(context,label) in MODES.items():
        table={role:stage_data(role,context) for role in ROLE}
        observed,contracted=normalize(context,table)
        network=fitted(label,table,observed)
        comparison=clipped(display,network,observed,table,winner)
        here=out/display
        here.mkdir(exist_ok=True)
        bundle=[]
        for seed,m in zip(SEEDS,network,strict=True):
            target=here/f'{seed}.pt'
            atomic_file(target,lambda f:torch.save(m.state_dict(),f))
            bundle.append(bind(target))
        if comparison['chosen'] is not None:
            configuration=here/'policy.json'
            committee=read(LOCK)['frozen_committee']
            unchanged(configuration,{'features':contracted,'committee':committee,
                 'committee_program':bind(Path(__file__).with_name('navhard_six_drivor_actor.py')),
                 'heads':bundle,'rule':comparison['chosen'],'registry':bind(ROOT/'fit-contract.json')})
            comparison['deployable']=bind(configuration)
        prospects[display]=comparison
    benefit={}
    for role in ROLE:
        labels=table[role][1]
        dif=labels['idm']-labels['idm'][:,[BASE]]
        valid=labels['v1']>=labels['v1'][:,[BASE]]-2
        upper=np.maximum(0,np.where(valid,dif,-np.inf).max(axis=1))
        strong=(upper>=2)
        benefit[role]={'logged_safe_oracle_IDM_headroom':intervals(upper,labels['sessions']),'gain_ge_two':int(strong.sum()),
                       'recordings_gain_ge_two':len(set(labels['sessions'][strong])),'observations':len(upper)}
    candidate=[k for k,i in prospects.items() if i['positive_C']]
    effect=benefit['C']['logged_safe_oracle_IDM_headroom']
    sparse=benefit['C']['gain_ge_two']<20
    need_expansion=not candidate and sparse and effect['value']>.20 and effect['ci95'][0]>0
    unchanged(ROOT/'pilot-accepted.json',{'stage':'256 per source role','method':bind(ROOT/'fit-contract.json'),
              'static_source_B_selection':winner,'static_baselines':source_summary,'trained_readouts':prospects,
              'source_upper_diagnostic':benefit,'candidates_passed_independent_C':candidate,
              'expanded_source_replay_warranted':bool(need_expansion),
              'objective':'Saved fixed targets; no test data can affect this preliminary source evidence'})
    print(benefit,{n:{k:d.get(k) for k in ('roles','positive_C')} for n,d in prospects.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','features','fit'))
    {'prepare':contract,'features':features,'fit':fit}[p.parse_args().phase]()
