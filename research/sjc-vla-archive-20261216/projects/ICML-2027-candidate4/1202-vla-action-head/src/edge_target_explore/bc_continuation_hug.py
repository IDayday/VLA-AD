"""Admit and pair both frozen teacher-continuation actors in the actual 32-scene panel."""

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
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import NODE, RUNTIME, episode


SOURCE=TASK/'runtime/edge-external/bc-g2-teacher-continuation'
NAV=SOURCE/'official/TEST'
ROOT=TASK/'runtime/edge-target-explore/bc-continuation-hug'
PLAN=TASK/'research/edge-bc-teacher-continuation-hug.md'
ACTOR=Path(__file__).with_name('anchor_actor.py')
ARMS={'bc-g2-teacher-adapted-a33':'teacher','bc-recorded-adapted-a33':'recorded'}
BC='anchor-bc-mean-joint-a33'
GROUP='c4-e4-bc-continuation-hug'
SELECT=ROOT/'panel-accepted.json'
AFTER='c4-e4-source-teacher-hug-pair-gate'
RULE={'column':'joint','epsilon':.008,'alpha':1/3,'reference':'bc-mean'}


def model(name):
    d=SOURCE/'policies'/name
    model=d/'policy.json'
    identity=read(d/'hug-entry.json')
    lock=read(SOURCE/'frozen-policy.json')
    config=read(model)
    if (name not in ARMS or digest(model)!=identity['weights_sha256'] or digest(ACTOR)!=identity['plugin_sha256']
            or identity['weights']!=str(model) or identity['plugin']!=str(ACTOR) or identity['method']!=name
            or bind(model)!=lock['identities'][name] or bind(ACTOR)!=lock['actor'] or config['rule']!=RULE
            or len(config['reference_weights'])!=3 or any(bind(TASK/w['path'])!=w for w in config['reference_weights'])):
        raise ValueError('Online actor or the three fixed continuation checkpoints changed')
    unchanged(HOME/name/'hug-entry.json',identity)
    return name,model


def verify():
    torch.set_num_threads(1)
    exports=NAV/'exports.json'
    online=NAV/'online-bridge.json'
    full=read(exports)
    bridge=read(online)
    if (full['rows']!=12146 or full['bound']!=digest(SOURCE/'frozen-policy.json')
            or bridge['forecasts']!=bind(exports) or len(bridge['actual_targets'])!=6
            or full['executable_actor_device']!='CPU, exact deployed backend for HUGSIM and WOD'):
        raise ValueError('Need full actual deployment-backend NAVTEST data and exact bridge')
    native={}
    for protocol in ('v1','v2'):
        file=NAV/f'{protocol}-verified.json'
        result=read(file)
        if (result['native_sha256']!=digest(NAV/f'native-{protocol}/complete.json')
                or result['export_sha256']!=digest(exports) or result['rows']!=12146):
            raise ValueError('The native receipt is not for the actual same full forecast')
        native[protocol]=(bind(file),result['scores'])
    fixture=PACKAGE/'example-features.npz'
    with np.load(fixture,allow_pickle=False) as fp:
        keys=fp['tokens'].tolist()
        observation=[torch.from_numpy(fp[t]) for t in ('z','query','aux')]
    ranking={}
    for name in ARMS:
        if native['v2'][1][name]<92:
            continue
        _,cfg=model(name)
        prediction=NAV/(name+'.json')
        by_name=bridge['results'][name]
        if (full['files'][name]!=digest(prediction) or by_name['policy']!=bind(cfg)
                or max(by_name['max_errors_m_or_rad'])>.0001):
            raise ValueError('Each B proof must bind unaltered predictions and live actor')
        pred=read(prediction)
        expected=np.array([pred[t] for t in keys],np.float32)
        actual=module('edge_continuation_actual',ACTOR).load_policy(cfg)(*observation).numpy()
        deviation=float(np.abs(actual-expected).max())
        if deviation>1e-5 or actual.shape!=(8,8,3):
            raise ValueError('The replay fixture and native complete NAVTEST actor differ')
        evidence={'checkpoint':digest(cfg),'actor':digest(ACTOR),'valid_rows':len(pred),'independent_causal_fixture':bind(fixture),
                  'fixture_max_abs_error':deviation,'forecasts':bind(prediction),'source':bind(SOURCE/'frozen-policy.json'),
                  'official':{v:{'verified':item[0],'score':item[1][name]} for v,item in native.items()}}
        unchanged(ROOT/'hug-proofs'/(name+'.json'),evidence)
        ranking[name]=bind(ROOT/'hug-proofs'/(name+'.json'))
    frozen_roster=anchor_hug.roster()
    unchanged(ROOT/'admitted.json',{'eligible_exact_B':ranking,'plan':bind(PLAN),'controller':CONTROLLER,
              'panel_scenarios':[r['scenario_id'] for r in frozen_roster],
              'teacher_pair':bind(SOURCE/'trained/complete.json'),'online_bridge':bind(online)})
    print({name:{p:item[1][name] for p,item in native.items()} for name in ranking},flush=True)
    return list(ranking)


def launch(name,stage):
    if name not in read(ROOT/'admitted.json')['eligible_exact_B']:
        raise ValueError('Only an actually eligible exact B may run the native panel')
    with (patch.object(anchor_hug,'ROOT',ROOT),patch.object(anchor_hug,'model',model),
          patch.object(anchor_hug,'ACTOR',ACTOR),patch.object(anchor_hug,'SELECTION',SELECT)):
        anchor_hug.launch(name,stage)


def queue(name,phase,after):
    jid=GROUP+'-'+phase+'-'+(ARMS[name] if name else 'compare')
    if (TASK/'records/edge-cluster/tasks'/(jid+'.json')).exists():
        return jid
    pair=name is None
    cmd=[sys.executable,'-B','src/edge_cluster/submit.py',jid,'--group',GROUP,
         '--gpus','0' if pair else '16','--cpus','8' if pair else '80','--mem-gb','20' if pair else '345',
         '--priority','-31' if pair else '-15']
    if not pair:
        cmd+=['--job',NODE]
    for file in (Path(__file__),ACTOR,PLAN,Path(anchor_hug.__file__),TASK/'src/edge_hugsim/actor.py'):
        cmd+=['--code',str(file.relative_to(TASK))]
    for dependency in after:
        cmd+=['--after',dependency]
    prerequisites=[ROOT/'admitted.json']
    if not pair:
        prerequisites.extend([ROOT/'hug-proofs'/(name+'.json'),RUNTIME/name/'smoke/complete.json'])
        if phase=='full':
            prerequisites.append(SELECT)
    for file in prerequisites:
        cmd+=['--require-input',str(file.relative_to(TASK))]
    tail=[phase] if pair else [phase,'--name',name]
    subprocess.run([*cmd,'--','{python}','-Bu',str(Path(__file__).relative_to(TASK)),*tail],cwd=TASK,check=True,stdout=subprocess.DEVNULL)
    print(jid,flush=True)
    return jid


def submit():
    eligible=read(ROOT/'admitted.json')['eligible_exact_B']
    tasks=[queue(name,'gate',[AFTER]) for name in eligible]
    queue(None,'pair-gate',tasks)


def compare(phase):
    eligible=list(read(ROOT/'admitted.json')['eligible_exact_B'])
    small=phase=='gate'
    fixed=anchor_hug.roster()
    roster=fixed if small else read(Path(anchor_hug.hug.simulator_run.POPULATION))
    profile={name:phase for name in (eligible if small else [read(SELECT)['full_nomination']])}
    profile.update({BC:phase,'expert':'full'})
    values,receipts={},{}
    keys=[row['scenario_id'] for row in roster]
    for name,stage in profile.items():
        d=RUNTIME/name/stage
        proof=d/'complete.json'
        result=read(proof)
        if (result['controller'],result['scenes'])!=(CONTROLLER,32 if stage=='gate' else 436):
            raise ValueError('The fixed actual native HUG identity or complete coverage changed')
        values[name]=dict(episode(d/'episodes'/name/t/'accepted.json') for t in keys)
        receipts[name]=bind(proof)
    candidate_names=[n for n in profile if n in ARMS]
    comparisons=[(n,other) for n in candidate_names for other in (BC,'expert')]
    if len(candidate_names)==2:
        comparisons.append(tuple(candidate_names))
    def score(ids):
        return {'HD':{n:float(np.mean([by_id[t]['metrics']['hdscore'] for t in ids])) for n,by_id in values.items()},
                'paired':{f'{n} minus {other}':paired(values,n,other,ids) for n,other in comparisons}}
    sources=defaultdict(list)
    for row in roster:
        sources[row['dataset']].append(row['scenario_id'])
    if not small:
        enrolled={r['scenario_id'] for r in fixed}
        sources['earlier_32_replayed']=[t for t in keys if t in enrolled]
        sources['other_404']=[t for t in keys if t not in enrolled]
    result={'stage':phase,'scenes':len(keys),'controller':CONTROLLER,'native':receipts,'whole':score(keys),
            'subsets':{n:score(ids) for n,ids in sources.items()},'nominations':bind(ROOT/'admitted.json')}
    if small:
        whole=result['whole']
        passed=[n for n in candidate_names if whole['HD'][n]>=.45 or whole['paired'][n+' minus '+BC]['difference']>=.01]
        best=max(passed,key=lambda n:whole['HD'][n]) if passed else None
        result['full_nomination']=best
        unchanged(SELECT,result)
        if best:
            full=queue(best,'full',[GROUP+'-pair-gate-compare'])
            queue(None,'pair-full',[full])
    else:
        unchanged(ROOT/'full-accepted.json',result)
    print(result['whole'],result.get('full_nomination'),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('verify','submit','smoke','gate','full','pair-gate','pair-full'))
    cli.add_argument('--name',choices=ARMS)
    args=cli.parse_args()
    if args.action in ('verify','submit'):
        {'verify':verify,'submit':submit}[args.action]()
    elif args.action.startswith('pair-'):
        compare(args.action.removeprefix('pair-'))
    else:
        launch(args.name,args.action)
