"""Take the exact NAVSIM-qualified recovery student mixture to a real matched HUGSIM panel."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import PACKAGE, TASK, digest, read, unchanged
from bc_expand import bind
from bc_more_pull import existing_full_goal
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import NODE, RUNTIME, episode
from recovery_anchor import ROOT as PROBE, RULES
from recovery_anchor_hug import artifact


NAME='live-expert-recovery-mean-a33'
ARM='anchor-'+NAME
DIRECT='recovery-own-expert'
BC='anchor-bc-mean-joint-a33'
EXPERT='expert'
ACTOR=Path(__file__).with_name('recovery_anchor_actor.py')
ROOT=TASK/'runtime/edge-target-explore/live-recovery-reference-hug'
PLAN=TASK/'research/edge-live-recovery-reference-hug.md'
GROUP='c4-e4-live-recovery-reference-hug'
SELECT=ROOT/'panel.json'
HIGH_ALPHA=('c4-e4-bc-more-pull-gate-bc-mean-joint-a50','c4-e4-bc-more-pull-gate-bc-mean-joint-a67')


def pure_method():
    direct=RUNTIME/DIRECT/'full'
    spec=direct/'protocol.json'
    receipt=direct/'complete.json'
    score=read(receipt)
    if ((score['controller'],score['scenes'],score['reconstructions'])!=(CONTROLLER,436,81)
            or score['protocol_sha256']!=digest(spec)):
        raise ValueError('Use the actual full same-source-weight pure control')
    ref=read(spec)['models'][DIRECT]
    if ref['method']!='live-expert-recovery-mean':
        raise ValueError('The recorded-source recovery policy is a distinct reference')
    return {'program':artifact(Path(ref['plugin']),ref['plugin_sha256']),
            'weights':artifact(Path(ref['weights']),ref['weights_sha256'])},bind(receipt)


def model(name):
    assert name==NAME
    ref,_=pure_method()
    config={'rule':RULES[NAME],'generator':artifact(PACKAGE/'predict.py'),
            'readout':artifact(Path(__file__).with_name('readout.py')),'reference':ref}
    policy=HOME/ARM/'policy.json'
    unchanged(policy,config)
    unchanged(policy.parent/'hug-entry.json',{'kind':'custom','method':ARM,'weights':str(policy),'weights_sha256':digest(policy),
                                              'plugin':str(ACTOR),'plugin_sha256':digest(ACTOR)})
    return ARM,policy


def verify():
    torch.set_num_threads(1)
    _,policy=model(NAME)
    ref,alone=pure_method()
    data=PROBE/'NAVTEST'
    forecast=data/(NAME+'.json')
    summary={}
    for version in ('v1','v2'):
        row=read(data/f'{version}-ledger.json')['strategies'][NAME]
        native=TASK/row['native_receipt']
        if (row['forecast_sha256']!=digest(forecast) or row['native_receipt_sha256']!=digest(native)
                or row['rule']!=RULES[NAME] or read(native)['scenes']!=12146):
            raise ValueError('This exact recovery actor requires the two signed official protocols')
        summary[version]=row
    if not summary['v2']['eligible'] or summary['v2']['valid_EC']!=10040:
        raise ValueError('Insufficient native complete NAVSIM B qualification')
    fixture=PACKAGE/'example-features.npz'
    with np.load(fixture,allow_pickle=False) as data:
        inputs=[torch.from_numpy(data[k]) for k in ('z','query','aux')]
        actual=module('frozen_live_recovery_hug',ACTOR).load_policy(policy)(*inputs).numpy()
        case_order=data['tokens'].tolist()
    expected=read(forecast)
    error=float(np.max(np.abs(actual-np.asarray([expected[k] for k in case_order],np.float32))))
    if actual.shape!=(8,8,3) or error>1e-4:
        raise ValueError('A distinct actual recovery command does not reproduce the exact NAV full prediction')
    native={'checkpoint':digest(policy),'actor':digest(ACTOR),'policy':bind(policy),'v2_authority':summary['v2'],
            'forecast':bind(forecast),'fixture':bind(fixture),'maximum_abs_error':error,'pure_ref':ref,'full_pure_native':alone}
    unchanged(ROOT/'hug-proofs'/(NAME+'.json'),native)
    unchanged(ROOT/'frozen.json',{'plan':bind(PLAN),'implementation':bind(Path(__file__)),'live':bind(ROOT/'hug-proofs'/(NAME+'.json')),
              'direct':alone,'earlier_narrative_roster':bind(anchor_hug.ROSTER),'NAVTEST':summary,
              'earlier_recorded_recovery_is_separate':True})
    print(NAME,error,summary['v1']['value'],summary['v2']['value'],flush=True)


def launch(stage):
    with (patch.object(anchor_hug,'ROOT',ROOT),patch.object(anchor_hug,'model',model),
          patch.object(anchor_hug,'ACTOR',ACTOR),patch.object(anchor_hug,'SELECTION',SELECT)):
        anchor_hug.launch(NAME,stage)


def enqueue(stage):
    task=GROUP+'-'+stage
    stamp=TASK/'records/edge-cluster/tasks'/(task+'.json')
    if stamp.exists():
        return task
    gpu=not stage.startswith('pair-')
    cmd=[sys.executable,'-Bu','src/edge_cluster/submit.py',task,'--group',GROUP,
         '--gpus','16' if gpu else '0','--cpus','80' if gpu else '8','--mem-gb','345' if gpu else '24',
         '--priority','-13' if gpu else '-31']
    if gpu:
        cmd+=['--job',NODE]
    for f in (Path(__file__),ACTOR,PLAN,Path(anchor_hug.__file__),TASK/'src/edge_recovery/source_program.py'):
        cmd+=['--code',str(f.relative_to(TASK))]
    for after in (HIGH_ALPHA if stage=='gate' else (GROUP+'-'+{'full':'pair-gate','pair-gate':'gate','pair-full':'full'}[stage],)):
        cmd+=['--after',after]
    need=[ROOT/'frozen.json',RUNTIME/DIRECT/'full/complete.json']
    if gpu:
        need.append(RUNTIME/ARM/'smoke/complete.json')
        if stage=='full':
            need.append(SELECT)
    for f in need:
        cmd+=['--require-input',str(f.relative_to(TASK))]
    subprocess.run([*cmd,'--','{python}','-Bu',str(Path(__file__).relative_to(TASK)),stage],cwd=TASK,check=True,stdout=subprocess.DEVNULL)
    print(task,flush=True)
    return task


def compare(stage):
    want_full=stage=='full'
    cases=read(Path(anchor_hug.hug.simulator_run.POPULATION)) if want_full else anchor_hug.roster()
    fixed={r['scenario_id'] for r in anchor_hug.roster()}
    keys=[r['scenario_id'] for r in cases]
    by_source=defaultdict(list)
    for q in cases:
        by_source[q['dataset']].append(q['scenario_id'])
    if want_full:
        by_source['original_32_replayed']=[t for t in keys if t in fixed]
        by_source['other_404']=[t for t in keys if t not in fixed]
    datasets={ARM:stage,BC:stage,DIRECT:'full',EXPERT:'full'}
    values,receipts={},{}
    for arm,run in datasets.items():
        d=RUNTIME/arm/run
        p=d/'complete.json'
        result=read(p)
        if ((result['controller'],result['scenes'],result['reconstructions'])!=(CONTROLLER,32 if run=='gate' else 436,32 if run=='gate' else 81)
                or result['protocol_sha256']!=digest(d/'protocol.json')):
            raise ValueError('Closed loop score coverage does not match original corrected-heading panel')
        values[arm]=dict(episode(d/'episodes'/arm/t/'accepted.json') for t in keys)
        receipts[arm]=bind(p)
    def summary(ids):
        return {'hd':{k:float(np.mean([v[t]['metrics']['hdscore'] for t in ids])) for k,v in values.items()},
                'mixture_minus':{k:paired(values,ARM,k,ids) for k in values if k!=ARM}}
    main=summary(keys)
    result={'stage':stage,'native':receipts,'scope':len(keys),'whole':main,
            'source':{k:summary(v) for k,v in by_source.items()},'unchanged_three_student_weights':pure_method()[0],
            'predeclared':bind(ROOT/'frozen.json')}
    if want_full:
        result['actual_hug_goal_met']=main['hd'][ARM]>=.45
        result['same_reference_gain_at_least_002']=main['mixture_minus'][DIRECT]['difference']>=.02
        unchanged(ROOT/'full-paired.json',result)
    else:
        other=existing_full_goal()
        promote=main['hd'][ARM]>=.45 or (main['hd'][ARM]>=.44 and main['mixture_minus'][DIRECT]['difference']>=.01
                                       and main['mixture_minus'][BC]['difference']>=-.01)
        result.update(full_nomination=NAME if promote and other is None else None,existing_qualified_hit=other)
        unchanged(SELECT,result)
        if result['full_nomination']:
            enqueue('full')
            enqueue('pair-full')
    print(main,result.get('full_nomination'),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('verify','submit','smoke','gate','full','pair-gate','pair-full'))
    a=cli.parse_args()
    if a.phase=='verify':
        verify()
    elif a.phase=='submit':
        enqueue('gate')
        enqueue('pair-gate')
    elif a.phase.startswith('pair-'):
        compare(a.phase[5:])
    else:
        launch(a.phase)
