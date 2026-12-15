"""Transfer the exact already scored clean/offset students to a paired HUGSIM experiment."""

import argparse
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import PACKAGE, TASK, digest, read, unchanged
from bc_expand import bind
from ensemble_hug_exploratory_full import existing_qualified_results
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import NODE, RUNTIME, episode


SOURCE=TASK/'runtime/edge-target-explore/bc-paired-offset'
NAV=SOURCE/'NAVTEST'
ROOT=SOURCE/'transfer'
ONLINE_NAV=ROOT/'online-NAVTEST'
PREPARED=ROOT/'physical-pair-registration.json'
PLAN=TASK/'research/edge-bc-offset-transfer.md'
NAME={'bc-paired-clean-a33':'clean','bc-paired-offset-a33':'offset'}
ACTOR=Path(__file__).with_name('anchor_actor.py')
BASE='anchor-bc-mean-joint-a33'
EXPERT='expert'
ENSEMBLE='c4-e4-ensemble-hug-exploratory-full'
GROUP='c4-e4-bc-offset-transfer'
SELECT=ROOT/'qualification.json'
DECLARATION=ROOT/'frozen.json'
FULLS=ROOT/'full-decision.json'
RULE={'column':'joint','epsilon':.008,'alpha':1/3}


def model(arm):
    base=SOURCE/'policies'/arm
    actor=read(base/'hug-entry.json')
    configuration=base/'policy.json'
    policy=read(configuration)
    if (actor['method']!=arm or actor['weights_sha256']!=digest(configuration) or actor['weights']!=str(configuration)
            or actor['plugin_sha256']!=digest(ACTOR) or actor['plugin']!=str(ACTOR)
            or policy['rule']!=RULE or len(policy['reference_weights'])!=3):
        raise ValueError('Invalid original source continuation actor or rule')
    unchanged(HOME/arm/'hug-entry.json',actor)
    return arm,configuration


def observe_fixture():
    torch.set_num_threads(1)
    fixture=PACKAGE/'example-features.npz'
    with np.load(fixture,allow_pickle=False) as data:
        tokens=data['tokens'].tolist()
        obs=tuple(torch.from_numpy(data[k]) for k in ('z','query','aux'))
    return fixture,tokens,obs


def prepare():
    if PREPARED.exists():
        registration=read(PREPARED)
        if registration['code']!=bind(Path(__file__)) or registration['plan']!=bind(PLAN):
            raise ValueError('Frozen physical experiment or authority changed')
        return registration
    fixed=anchor_hug.roster()
    full=Path(anchor_hug.hug.simulator_run.POPULATION)
    fixture,tokens,obs=observe_fixture()
    raw=read(NAV/'forecasts.json')
    locked={}
    for arm in NAME:
        if (RUNTIME/arm/'gate/complete.json').exists() or (RUNTIME/arm/'full/complete.json').exists():
            raise ValueError('Register both treatments before new physical panel outcomes')
        _,p=model(arm)
        forecast=NAV/(arm+'.json')
        row=raw['strategies'][arm]
        if (row['prediction'],row['policy'],row['actor'],raw['rows'])!=(bind(forecast),bind(p),bind(ACTOR),12146):
            raise ValueError('The prior separately evaluated source-NAV identity changed')
        proof={}
        for version in ('v1','v2'):
            report=NAV/f'{version}-accepted.json'
            info=read(report)
            score=info['values'][arm]
            if (score['forecast_sha256']!=digest(forecast) or info['native']['sha256']!=score['native_receipt_sha256']
                    or bind(TASK/info['native']['path'])!=info['native'] or info['recordings']!=44
                    or (version=='v2' and (score['valid_EC']!=10040 or not info['eligibility'][arm]))):
                raise ValueError('The original NAV record differs from the known benchmark protocol')
            proof[version]=bind(report)
        actual=module('offset_real_causal_actor',ACTOR).load_policy(p)(*obs).numpy()
        if actual.shape!=(8,8,3) or not np.isfinite(actual).all():
            raise ValueError('No physical prediction on the eight real engineering frames')
        old=read(forecast)
        diff=actual-np.array([old[t] for t in tokens],np.float32)
        lock=ROOT/'engineering-hug-proofs'/(arm+'.json')
        unchanged(lock,{'checkpoint':digest(p),'actor':digest(ACTOR),'policy':bind(p),'prior_forecast':bind(forecast),
                  'old_native_protocols':proof,'max_position_difference_m':float(np.linalg.norm(diff[...,:2],axis=-1).max()),
                  'max_heading_difference_rad':float(np.abs(diff[...,2]).max()),'fixture':bind(fixture),
                  'formal_authority':'CPU deployment predictions must receive new native scoring before any aggregate HUG or Waymo results'})
        locked[arm]=bind(lock)
    unchanged(PREPARED,{'registered_early_utc':datetime.now(timezone.utc).isoformat(),'plan':bind(PLAN),'code':bind(Path(__file__)),
              'teacher_source':bind(SOURCE/'source-accepted.json'),'actors':locked,'panel':bind(anchor_hug.ROSTER),
              'full':{'path':str(full),'sha256':digest(full)},'gate_scenarios':[r['scenario_id'] for r in fixed],
              'single_execution_per_arm':True,'pair_progress_depends_on_32_outcome':False})
    return read(PREPARED)


def verify():
    registration=prepare()
    if DECLARATION.is_file():
        if read(DECLARATION)['registration']!=bind(PREPARED):
            raise ValueError('The original physical experiment registration changed')
        return
    raw=read(ONLINE_NAV/'forecasts.json')
    fixture,tokens,obs=observe_fixture()
    actors={}
    for arm in NAME:
        _,p=model(arm)
        orig=ROOT/'engineering-hug-proofs'/(arm+'.json')
        if registration['actors'][arm]!=bind(orig):
            raise ValueError('Original actor preregistration changed')
        forecast=ONLINE_NAV/(arm+'.json')
        row=raw['strategies'][arm]
        if (row['prediction'],row['policy'],row['actor'],raw['rows'])!=(bind(forecast),bind(p),bind(ACTOR),12146):
            raise ValueError('The CPU rollout native model or predictions differ from their registration')
        proof={}
        for version in ('v1','v2'):
            report=ONLINE_NAV/f'{version}-accepted.json'
            info=read(report)
            score=info['values'][arm]
            if (score['forecast_sha256']!=digest(forecast) or info['native']['sha256']!=score['native_receipt_sha256']
                    or bind(TASK/info['native']['path'])!=info['native'] or info['recordings']!=44):
                raise ValueError('Both physical benchmark protocols require the exact CPU commands')
            if version=='v2' and (score['valid_EC']!=10040 or not info['eligibility'][arm]):
                raise ValueError('The exact rollout identity did not pass formal B on NAVTEST. Inspection required.')
            proof[version]={'accepted':bind(report),'score':score}
        submitted=read(forecast)
        actual=module('native_source_from_offset',ACTOR).load_policy(p)(*obs).numpy()
        delta=float(np.abs(actual-np.array([submitted[t] for t in tokens],np.float32)).max())
        if delta>1e-5 or actual.shape!=(8,8,3):
            raise ValueError(f'Exact rollout actor failed fresh independent real prediction parity: {delta}')
        witness=ROOT/'hug-proofs'/(arm+'.json')
        unchanged(witness,{'checkpoint':digest(p),'actor':digest(ACTOR),'policy':bind(p),'forecast':bind(forecast),
                  'official':proof,'max_m_or_rad':delta,'fixture':bind(fixture),'previous_actor_proof':bind(orig)})
        actors[arm]=bind(witness)
    unchanged(DECLARATION,{**registration,'registration':bind(PREPARED),'actors':actors})
    print('held causal parity and exact formal NAV eligibility',actors,flush=True)

def completion_hit():
    found={k:v for k,v in existing_qualified_results().items() if v['score']>=v['threshold']}
    extras=('proposal-ensemble-se2-mean','bc-g2-teacher-adapted-a33','bc-recorded-adapted-a33',
            'anchor-bc-mean-joint-a50','anchor-bc-mean-joint-a67','anchor-live-expert-recovery-mean-a33')
    support=(
      TASK/'runtime/edge-external/proposal-ensemble/policies/proposal-ensemble-se2-mean/same-actor-proof.json',
      SOURCE.parent/'bc-continuation-hug/hug-proofs/bc-g2-teacher-adapted-a33.json',
      SOURCE.parent/'bc-continuation-hug/hug-proofs/bc-recorded-adapted-a33.json',
      SOURCE.parent/'bc-more-pull/hug-proofs/bc-mean-joint-a50.json',
      SOURCE.parent/'bc-more-pull/hug-proofs/bc-mean-joint-a67.json',
      SOURCE.parent/'live-recovery-reference-hug/hug-proofs/live-expert-recovery-mean-a33.json',
    )
    for name,qualified in zip(extras,support,strict=True):
        path=RUNTIME/name/'full/complete.json'
        if qualified.is_file() and path.is_file():
            actual=read(path)
            if ((actual['controller'],actual['scenes'],actual['reconstructions'])==(CONTROLLER,436,81)
                    and actual['scores']['hdscore']>=.45):
                found['HUGSIM/'+name]={'value':actual['scores']['hdscore'],'native':bind(path),'qualifier':bind(qualified)}
    return found


def launch(arm,stage):
    if stage=='smoke':
        prepare()
        prior=ROOT/'engineering-hug-proofs'/(arm+'.json')
        unchanged(ROOT/'engineering'/'hug-proofs'/(arm+'.json'),read(prior))
        with (patch.object(anchor_hug,'ROOT',ROOT/'engineering'),patch.object(anchor_hug,'model',model),
              patch.object(anchor_hug,'ACTOR',ACTOR)):
            anchor_hug.launch(arm,stage)
        return
    verify()
    signed=read(DECLARATION)
    if signed['actors'][arm]!=bind(ROOT/'hug-proofs'/(arm+'.json')):
        raise ValueError('Registered actor proof changed')
    if stage=='full':
        if not FULLS.exists():
            hits=completion_hit()
            unchanged(FULLS,{'study':bind(DECLARATION),'decision':'deferred' if hits else 'paired_once',
                    'prior_real_targets':hits,'one_decision_shared_by_both_arms':True})
        decision=read(FULLS)
        if decision['study']!=bind(DECLARATION):
            raise ValueError('Encountered a different full true-policy protocol')
        if decision['decision']=='deferred':
            print(decision,flush=True)
            return
    accepted=RUNTIME/arm/stage/'complete.json'
    if accepted.exists():
        d=read(accepted)
        local=accepted.with_name('protocol.json')
        _,path=model(arm)
        if d['protocol_sha256']!=digest(local) or read(local)['models'][arm]['weights_sha256']!=digest(path):
            raise ValueError('An existing exact physical run differs from this one-run registration')
        return
    release=ROOT/(arm+'-full-authority.json')
    if stage=='full':
        unchanged(release,{'full_nomination':arm,'pair_decision':bind(FULLS),'independent_of_32_result':True})
    with (patch.object(anchor_hug,'ROOT',ROOT),patch.object(anchor_hug,'model',model),
          patch.object(anchor_hug,'ACTOR',ACTOR),patch.object(anchor_hug,'SELECTION',release)):
        anchor_hug.launch(arm,stage)


def task_id(arm,stage):
    return f'{GROUP}-{stage}-{NAME[arm]}'


def submit(name,stage,depends):
    gpu=name is not None
    tid=task_id(name,stage) if gpu else GROUP+'-'+stage
    if (TASK/'records/edge-cluster/tasks'/(tid+'.json')).exists():
        return tid
    cmd=[sys.executable,'-Bu','src/edge_cluster/submit.py',tid,'--group',GROUP,'--gpus','16' if gpu else '0',
         '--cpus','80' if gpu else '8','--mem-gb','345' if gpu else '22','--priority','-10' if gpu else '-31']
    if gpu:cmd+=['--job',NODE]
    for f in (Path(__file__),ACTOR,PLAN,Path(anchor_hug.__file__)):
        cmd+=['--code',str(f.relative_to(TASK))]
    for d in depends:cmd+=['--after',d]
    prereq=[DECLARATION]
    if gpu: prereq.append(RUNTIME/name/'smoke/complete.json')
    for f in prereq:cmd+=['--require-input',str(f.relative_to(TASK))]
    action=[stage,*(['--name',name] if gpu else [])]
    subprocess.run([*cmd,'--','{python}','-Bu',str(Path(__file__).relative_to(TASK)),*action],
                   cwd=TASK,check=True,stdout=subprocess.DEVNULL)
    print(tid,flush=True)
    return tid


def schedule():
    prepare()
    gates=[submit(arm,'gate',[ENSEMBLE,GROUP+'-verify']) for arm in NAME]
    submit(None,'pair-gate',gates)
    full=[submit(arm,'full',gates) for arm in NAME]
    submit(None,'pair-full',full)


def compare(stage):
    if stage=='full' and read(FULLS)['decision']=='deferred':
        unchanged(ROOT/'deferred.json',read(FULLS))
        print(read(FULLS),flush=True)
        return
    small=stage=='gate'
    fixed=anchor_hug.roster()
    full=Path(read(DECLARATION)['full']['path'])
    if digest(full)!=read(DECLARATION)['full']['sha256']:
        raise ValueError('Full reference source roster changed')
    pop=fixed if small else read(full)
    keys=[a['scenario_id'] for a in pop]
    scope=defaultdict(list)
    for row in pop:scope[row['dataset']].append(row['scenario_id'])
    if not small:
        early={r['scenario_id'] for r in fixed}
        scope['previous_32_replayed']=[k for k in keys if k in early]
        scope['remaining_404']=[k for k in keys if k not in early]
    values={}
    authority={}
    for arm,phase in {**{m:stage for m in NAME},BASE:stage,EXPERT:'full'}.items():
        d=RUNTIME/arm/phase
        document=d/'complete.json'
        proof=read(document)
        if ((proof['scenes'],proof['reconstructions'],proof['controller'])!=(32 if phase=='gate' else 436,
                 32 if phase=='gate' else 81,CONTROLLER) or proof['protocol_sha256']!=digest(d/'protocol.json')):
            raise ValueError('Mismatched native real rerun coverage or controller settings')
        values[arm]=dict(episode(d/'episodes'/arm/k/'accepted.json') for k in keys)
        authority[arm]=bind(document)
    clean,offset=NAME
    pairs=[(offset,clean),*((n,q) for n in NAME for q in (BASE,EXPERT))]
    def report(rows):
        return {'HD':{k:float(np.mean([x[t]['metrics']['hdscore'] for t in rows])) for k,x in values.items()},
                'paired':{f'{left} minus {right}':paired(values,left,right,rows) for left,right in pairs}}
    all_rows=report(keys)
    result={'stage':stage,'roster':len(keys),'native_sources':authority,'whole':all_rows,'subsets':{k:report(v) for k,v in scope.items()},
            'actual_full_at_least_045':[k for k in NAME if not small and all_rows['HD'][k]>=.45],
            'frozen':bind(DECLARATION)}
    unchanged(ROOT/(stage+'-accepted.json'),result)
    print(all_rows,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','verify','schedule','smoke','gate','full','pair-gate','pair-full'))
    cli.add_argument('--name',choices=NAME)
    a=cli.parse_args()
    if a.phase in ('prepare','verify','schedule'):
        {'prepare':prepare,'verify':verify,'schedule':schedule}[a.phase]()
    elif a.phase.startswith('pair-'):
        compare(a.phase[5:])
    else:
        launch(a.name,a.phase)
