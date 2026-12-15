"""Use the native NAVSIM evaluator only for the frozen source-passed scalar actor."""

import argparse
import numpy as np
import torch

from causal_interpolation_actor import BC, Components, ORIGINAL_ALPHA, TASK
from causal_interpolation_audit import OUT, PLAN, digest, read, verify, write
from causal_interpolation_deploy import Actor
from bc_expand import mapper
from anchor_explore import ROOT as ORIGINAL

ARM='bc-causal-teacher-alpha'
BASE='initial-three-bc'
EVAL=OUT/'official/TEST'
POLICY=OUT/'policy.json'
FREEZE=OUT/'frozen-policy.json'
PROGRAM=TASK/'src/edge_external/causal_interpolation_deploy.py'


def bind(path):
    return {'path':str(path.relative_to(TASK)),'sha256':digest(path)}


def freeze():
    fit=OUT/'bounded-fit-held-result.json'
    evidence=read(fit)
    if not evidence['gate']['pass']:
        raise ValueError('The same three source-learned scalar heads did not pass held recordings')
    checkpoint=OUT/'learned/complete.json'
    data=read(checkpoint)
    verify(checkpoint,evidence['fit_receipt'])
    seeds=data['policy_checkpoints']['teacher']
    for item in seeds.values():
        verify(TASK/item['path'],item['sha256'])
    empty={'source_plan':bind(PLAN),'source_paired_qualification':bind(fit),'base':bind(BC),
           'name':ARM,'three_source_heads':[{'path':p['path'],'sha256':p['sha256']} for p in seeds.values()],
           'deployed_actor':bind(PROGRAM),'alpha_min':0.,'alpha_max':2/3}
    if POLICY.is_file() and read(POLICY)!=empty:
        raise ValueError('Existing frozen only source-qualified candidate changed')
    if not POLICY.is_file():
        write(POLICY,empty)
        write(OUT/'hug-entry.json',{'kind':'custom','plugin':str(PROGRAM),'weights':str(POLICY),
             'plugin_sha256':digest(PROGRAM),'weights_sha256':digest(POLICY),'method':ARM})
        write(FREEZE,{'policy':bind(POLICY),'source':bind(fit),'actor':bind(PROGRAM)})


@torch.inference_mode()
def export():
    from bc_g2_teacher_source import raw

    freeze()
    torch.set_num_threads(8)
    EVAL.mkdir(parents=True,exist_ok=True)
    observe=mapper('TEST')
    aux=raw('TEST','aux')
    tokens=raw('TEST','token').astype(str)
    if set(tokens)!=set(observe.tokens.astype(str)) or len(tokens)!=12146:
        raise ValueError('Wrong official NAVTEST actual camera population')
    refs=ORIGINAL/'NAVTEST/bc-mean-joint-a33.json'
    verify(refs,read(refs.with_name('exports.json'))['outputs']['bc-mean-joint-a33'])
    orig=read(refs)
    candidate=Actor(POLICY)
    control=Components(BC)
    orders=np.asarray([0,161,1913,4921,10063,12145])
    feature=observe.gather(orders)
    validation=[]
    for j,k in enumerate(orders):
        frame=(feature['z'][j:j+1],feature['query'][j:j+1],torch.from_numpy(np.array(aux[k:k+1])))
        observed=control(*frame)[0].numpy()
        expected=np.asarray(orig[tokens[k]])
        validation.append(float(np.max(abs(observed-expected))))
    if max(validation)>.0001:
        raise ValueError('The fixed baseline hard slot or original blend failed actual input parity')
    forecast=np.empty((len(tokens),8,3),np.float32)
    visited=np.full(len(tokens),False)
    for block in np.unique(observe.coordinates[:,0]):
        rows=np.flatnonzero(observe.coordinates[:,0]==block)
        for offset in range(0,len(rows),32):
            ids=rows[offset:offset+32]
            image=observe.gather(ids)
            forecast[ids]=candidate(image['z'],image['query'],torch.from_numpy(aux[ids])).numpy()
            visited[ids]=True
    if not visited.all() or not np.isfinite(forecast).all():
        raise ValueError('Incomplete real deployed readout forecast')
    replay=candidate(feature['z'],feature['query'],torch.from_numpy(aux[orders])).numpy()
    online_max=np.max(np.abs(replay-forecast[orders]))
    if online_max>.0001:
        raise ValueError(f'Exported policy vs actual replay differs by {online_max}')
    current=EVAL/f'{ARM}.json'
    static=EVAL/f'{BASE}.json'
    write(current,dict(zip(tokens.tolist(),forecast.tolist(),strict=True)))
    write(static,orig)
    bound={ARM:digest(current),BASE:digest(static)}
    write(EVAL/'exports.json',{'rows':len(tokens),'files':bound,'aliases':{k:k for k in bound},'bound':digest(FREEZE),
          'real_observations':observe.plan_sha,'original_exact_actor_max_abs_m_or_rad':max(validation),
          'online_exact_actor_max_abs_m_or_rad':float(online_max)})
    print(bound,flush=True)


def native(protocol):
    import official
    official.ROOT=OUT
    official.score('TEST',protocol)


def accepted():
    receipts={x:read(EVAL/f'{x}-verified.json') for x in ('v1','v2')}
    scores={x:r['scores'] for x,r in receipts.items()}
    write(EVAL/'complete.json',{'rows':12146,'official':scores,'same_predictions':bind(EVAL/'exports.json'),
          'frozen_policy':bind(POLICY),'HUG_entry':bind(OUT/'hug-entry.json'),
          'is_B_eligible':scores['v2'][ARM]>=92.})
    print(scores,scores['v2'][ARM]>=92.,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('export','v1','v2','accepted'))
    k=p.parse_args().action
    if k in ('v1','v2'):
        native(k)
    else:
        {'export':export,'accepted':accepted}[k]()
