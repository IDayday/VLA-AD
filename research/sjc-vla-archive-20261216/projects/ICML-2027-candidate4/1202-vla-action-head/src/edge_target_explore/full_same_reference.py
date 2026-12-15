"""Use the exact trained reference alone as a fairness check after full HUG qualification."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import anchor_actor
import anchor_hug
from anchor_explore import PACKAGE, TASK, digest, read, unchanged
from bc_expand import bind
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_search import RUNTIME, episode


ROOT = TASK/'runtime/edge-target-explore/same-reference-after-hug'
ACTOR = TASK/'src/edge_target_explore/same_reference_actor.py'
OLD_PURE = 'anchor-bc-mean-pure-control'


def native_model(name, *, reached=False):
    folder=RUNTIME/name/'full'
    accepted=folder/'complete.json'
    protocol=folder/'protocol.json'
    proof, setting=read(accepted),read(protocol)
    if ((proof['scenes'],proof['reconstructions'],proof['controller'])!=(436,81,CONTROLLER)
            or proof['protocol_sha256']!=digest(protocol) or set(setting['models'])!={name}):
        raise ValueError('The same-release full native policy and initial states are required')
    if reached and proof['scores']['hdscore']<.45:
        raise ValueError('The already frozen action head has not hit the native full goal')
    config=setting['models'][name]
    file=Path(config['weights'])
    if digest(file)!=config['weights_sha256']:
        raise ValueError('Changed native policy identity')
    return file,proof,bind(accepted)


def refs(config):
    if 'reference_weights' in config:
        items=config['reference_weights']
    else:
        items=[{'path':config['weight'],'sha256':config['weight_sha256']}]
    if len(items) not in (1,3) or any(bind(TASK/p['path'])!=p for p in items):
        raise ValueError('Need the identical one or three signed trained student weights')
    return items


def prepare(name):
    candidate,_,actual=native_model(name,reached=True)
    cfg=read(candidate)
    reference=refs(cfg)
    result=ROOT/name
    old,_,native=native_model(OLD_PURE)
    if refs(read(old))==reference:
        unchanged(result/'baseline.json',{'arm':OLD_PURE,'reused':True,'reference_weights':reference,
                  'pure_native':native,'mixed_native':actual,'mixed_policy':bind(candidate)})
        return OLD_PURE,old
    key='direct-reference-of-'+name
    programs={k:bind(PACKAGE/f) for k,f in (('base-predict','predict.py'),('base-policy','policy.json'),('core','edge_g2_core.py'))}
    programs['readout']=bind(Path(anchor_actor.__file__).with_name('readout.py'))
    new=HOME/key/'policy.json'
    unchanged(new,{'mode':'same-reference-direct','reference_weights':reference,'mixed_policy':bind(candidate),'programs':programs,
                   'rule':{'column':'joint','epsilon':.008,'alpha':1.}})
    unchanged(new.with_name('hug-entry.json'),{'kind':'custom','method':key,'weights':str(new),'weights_sha256':digest(new),
              'plugin':str(ACTOR),'plugin_sha256':digest(ACTOR)})
    unchanged(result/'baseline.json',{'arm':key,'reused':False,'reference_weights':reference,
              'mixed_native':actual,'mixed_policy':bind(candidate),'pure_policy':bind(new)})
    from same_reference_actor import load_policy
    torch.set_num_threads(1)
    with np.load(PACKAGE/'example-features.npz',allow_pickle=False) as data:
        result_of_actor=load_policy(new)(*(torch.from_numpy(data[k]) for k in ('z','query','aux')))
    if result_of_actor.shape!=(8,8,3) or not torch.isfinite(result_of_actor).all():
        raise ValueError('Faulty genuine same-reference-only action on frozen real features')
    unchanged(result/'hug-proofs'/(key+'.json'),{'checkpoint':digest(new),'actor':digest(ACTOR),'samples':8,
              'fixed_original_weights':reference,'release_comparison_only':True})
    unchanged(result/'authority.json',{'full_nomination':key,'threshold_met_by':actual})
    return key,new


def launch(name,stage):
    arm,config=prepare(name)
    if arm==OLD_PURE:
        return
    root=ROOT/name
    with (patch.object(anchor_hug,'ROOT',root),patch.object(anchor_hug,'model',lambda _: (arm,config)),
          patch.object(anchor_hug,'ACTOR',ACTOR),patch.object(anchor_hug,'SELECTION',root/'authority.json')):
        anchor_hug.launch(arm,stage)


def compare(name):
    arm,_=prepare(name)
    roster=read(Path(anchor_hug.hug.simulator_run.POPULATION))
    tokens=[x['scenario_id'] for x in roster]
    controls=(name,arm,'expert')
    docs={k:bind(RUNTIME/k/'full/complete.json') for k in controls}
    records={k:dict(episode(RUNTIME/k/'full'/'episodes'/k/t/'accepted.json') for t in tokens) for k in controls}
    fair=paired(records,name,arm,tokens)
    expert=paired(records,name,'expert',tokens)
    if (fair['scenes'],fair['reconstructions'])!=(436,81):
        raise ValueError('Same-reference fairness result must span the full official population')
    report={'model': name,'control':arm,'native':docs,'mixed_minus_same_reference_direct':fair,
            'mixed_minus_native_expert':expert,'actual_gain_at_least_002':fair['difference']>=.02,
            'HD':{k:float(np.mean([a[t]['metrics']['hdscore'] for t in tokens])) for k,a in records.items()},
            'authority':bind(ROOT/name/'baseline.json')}
    unchanged(ROOT/name/'full-paired.json',report)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('phase',choices=('prepare','smoke','full','pair'))
    a=p.parse_args()
    if a.phase=='prepare':
        prepare(a.name)
    elif a.phase=='pair':
        compare(a.name)
    else:
        launch(a.name,a.phase)
