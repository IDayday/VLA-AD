"""Fit all expanded source v1 rows and mask only unavailable IDM supervision cells."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from anchor_explore import read,unchanged
from bc_expand import atomic_file,bind
import navhard_selector_fit as fit
from navhard_selector_actor import BANK,Head,choose
from navhard_selector_expand import LOCK,ROOT,prepare
from navhard_selector_source import ROLE



def networks(label,table,features):
    raw=fit.physical(table['A'][1])
    target=torch.from_numpy(raw)
    valid=torch.isfinite(target)
    known=torch.nan_to_num(target)
    weight=torch.ones_like(target)
    weight[:,1]+=3*(known[:,1].abs()>=2).float()
    if label=='hard':
        y=torch.stack((known[:,0]>=-1.,known[:,1]>.5),dim=1).float()
        loss=nn.BCEWithLogitsLoss(reduction='none')
    else:
        y=known
        loss=nn.SmoothL1Loss(reduction='none',beta=.65)
    result=[]
    for seed in fit.SEEDS:
        torch.manual_seed(seed)
        h=Head()
        optimizer=torch.optim.AdamW(h.parameters(),lr=.0015,weight_decay=.01)
        rng=np.random.default_rng(seed)
        source=features['A']
        for _ in range(160):
            ids=torch.from_numpy(rng.choice(len(known),size=32,replace=False))
            estimate=h(*(q[ids] for q in source))
            active=valid[ids]
            objective=(loss(estimate,y[ids])*weight[ids]*active).sum()/active.sum()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        result.append(h.eval().requires_grad_(False))
    return result


def known_recorded(table):
    """Keep the full raw tables for training; record paired known rows for secondary reporting."""
    valid={}
    for k,(x,y) in table.items():
        all_idm=np.column_stack((y['idm'],y['mix_idm']))
        wanted=np.isfinite(all_idm).all(1)
        valid[k]=(x[wanted],{name:array[wanted] for name,array in y.items()})
    return valid


def coverage(table):
    outputs={}
    for role,(_,labels) in table.items():
        known=np.isfinite(np.column_stack((labels['idm'],labels['mix_idm'])))
        outputs[role]={'logged_rows':len(known),'IDM_available_each':known.sum(0).tolist(),
                       'IDM_available_all_four':int(known.all(1).sum()),
                       'unavailable_any':int((~known.all(1)).sum())}
    return outputs


@torch.inference_mode()
def conservative(test,net,features,raw,known,static):
    result=test.get('chosen')
    if result is None:
        return {}
    stats={}
    for role in ('B','C'):
        y=raw[role][1]
        out=torch.stack([p(*features[role]) for p in net]).mean(0)
        picks=choose(out,result)
        indices=np.arange(len(picks))
        s=y['idm'][indices,picks]
        _,ref=fit.constant(y,static)
        known_pair=np.isfinite(s)&np.isfinite(ref)
        gain=s-ref
        worst=np.where(known_pair,gain,np.where(np.isfinite(s),s-100.,np.where(np.isfinite(ref),-ref,-100.)))
        loss=y['v1'][indices,picks]-y['v1'][:,fit.BASE]
        stats[role]={'actual_known_pairs':int(known_pair.sum()),'source_frames':len(picks),
                     'all_v1_change':fit.intervals(loss,y['sessions']),
                     'conservative_IDM_delta_lower_bound_using_range_only':fit.intervals(worst,y['sessions']),
                     'known_only_IDM_delta':fit.intervals(gain[known_pair],y['sessions'][known_pair])}
    return stats


def run():
    if not prepare():return
    torch.set_num_threads(1)
    with patch.multiple(fit,ROOT=ROOT,LOCK=LOCK):
        table={r:fit.stage_data(r,'visual') for r in ROLE}
        cover=coverage(table)
        known=known_recorded(table)
        fixed=fit.static(known)
        out=ROOT/'models';out.mkdir(exist_ok=True)
        study={}
        for title,(features_mode,labels_mode) in fit.MODES.items():
            actual={r:fit.stage_data(r,features_mode) for r in ROLE}
            merged,normal=fit.normalize(features_mode,actual)
            n=networks(labels_mode,actual,merged)
            compatible=known_recorded(actual)
            paired={r:tuple(x[np.isfinite(np.column_stack((actual[r][1]['idm'],actual[r][1]['mix_idm']))).all(1)]
                            for x in merged[r]) for r in ROLE}
            result=fit.clipped(title,n,paired,compatible,fixed)
            value=conservative(result,n,merged,actual,compatible,fixed)
            if value:
                lower=value['C']['conservative_IDM_delta_lower_bound_using_range_only']
                outcome=bool(value['C']['all_v1_change']['value']>=-fit.BUDGET and lower['value']>=.1 and lower['ci95'][0]>=0.)
            else:outcome=False
            result['positive_C']=bool(result['positive_C'] and outcome)
            result['missing_IDM_bounds']=value
            home=out/title;home.mkdir(exist_ok=True)
            weights=[]
            for seed,model in zip(fit.SEEDS,n,strict=True):
                checkpoint=home/f'{seed}.pt'
                atomic_file(checkpoint,lambda out:torch.save(model.state_dict(),out))
                weights.append(bind(checkpoint))
            if result['chosen'] is not None:
                conf=home/'policy.json'
                unchanged(conf,{'features':normal,'committee':read(LOCK)['frozen_committee'],
                                'committee_program':bind(Path(__file__).with_name('navhard_six_drivor_actor.py')),
                                'heads':weights,'rule':result['chosen'],'registry':bind(ROOT/'fit-contract.json')})
                result['deployable']=bind(conf)
            study[title]=result
        candidates=[n for n,d in study.items() if d['positive_C']]
        unchanged(ROOT/'pilot-accepted.json',{'stage':'A 2048 plus independent B/C 512 each','source':bind(LOCK),
              'same_budget':160,'static_source_B_selection':fixed,'trained_readouts':study,
              'candidates_passed_independent_C':candidates,'objective':'All logged-v1 rows retained. Missing IDM label cells have zero loss weight. If held labels are missing, credit uses worst-case bound only for the decision.',
              'native_coverage':cover,'enabled_target_trials':len(candidates)})
        print('coverage',cover,'candidate decisions',{k:(v['chosen'],v.get('missing_IDM_bounds')) for k,v in study.items()},flush=True)


if __name__=='__main__':run()
