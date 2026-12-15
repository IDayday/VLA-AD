"""Freeze higher blends of the exact existing BC-nearest candidate and behavior anchor."""

import argparse
from collections import defaultdict
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import PACKAGE, ROOT as ANCHOR, TASK, digest, read, unchanged, validated_score
from bc_expand import bind
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import RUNTIME, NODE, episode
from readout import apply


ROOT=TASK/'runtime/edge-target-explore/bc-more-pull'
NAV=ROOT/'NAVTEST'
PLAN=TASK/'research/edge-bc-more-pull.md'
ACTOR=Path(__file__).with_name('anchor_actor.py')
BASE='anchor-bc-mean-joint-a33'
BASE_NAME=BASE.removeprefix('anchor-')
PURE='anchor-bc-mean-pure-control'
ARMS={'bc-mean-joint-a50':.5,'bc-mean-joint-a67':2/3}
A50,A67=ARMS
GROUP='c4-e4-bc-more-pull'
SELECT=ROOT/'panel-accepted.json'
AUDIT=TASK/'runtime/edge-target-explore/hug32-selection-error/accepted.json'
PRIOR_TEACHERS='c4-e4-bc-continuation-hug-pair-gate-compare'


def freeze():
    prior=ANCHOR/'NAVTEST/exports.json'
    ref=HOME/BASE/'policy.json'
    rules={name:{**read(ref)['rule'],'alpha':a} for name,a in ARMS.items()}
    identity={'plan':bind(PLAN),'code':bind(Path(__file__)),'actor':bind(ACTOR),'B':bind(ref),'old_nav':bind(prior),
              'historical_selection_error':bind(AUDIT),'lower_panel':bind(ROOT.parent/'bc-less-pull/panel.json'),
              'roster':bind(anchor_hug.ROSTER),'rules':rules,'change_only':'final_interpolation_alpha'}
    f=ROOT/'frozen.json'
    if not f.exists():
        unchanged(f,{**identity,'before_new_scores_utc':datetime.now(timezone.utc).isoformat()})
    if {k:v for k,v in read(f).items() if k!='before_new_scores_utc'}!=identity:
        raise ValueError('The same candidates, BC weights, frozen policy and original panel must not change')
    return identity


def model(name):
    contract=freeze()
    arm='anchor-'+name
    old=read(HOME/BASE/'policy.json')
    path=HOME/arm/'policy.json'
    unchanged(path,{**old,'rule':contract['rules'][name]})
    unchanged(path.with_name('hug-entry.json'),{'kind':'custom','method':arm,'weights':str(path),'weights_sha256':digest(path),
                                              'plugin':str(ACTOR),'plugin_sha256':digest(ACTOR)})
    return arm,path


def export():
    from physical_eval import assets

    lock=freeze()
    tokens,poses,_,q,_=assets('TEST')
    source=ANCHOR/'NAVTEST'
    admitted=read(source/'exports.json')
    exported={n:source/(n+'.json') for n in (BASE_NAME,'bc-mean-pure',A50)}
    if (len(tokens)!=12146 or len(set(tokens))!=len(tokens) or any(digest(p)!=admitted['outputs'][n] for n,p in exported.items())):
        raise ValueError('Require exact paired NAVTEST physical forecast identities')
    orders=tuple(tokens)
    raw=read(exported['bc-mean-pure'])
    anchor=np.array([raw[t] for t in orders],np.float32)
    menu=np.concatenate((poses[:,:64],anchor[:,None]),1)
    for name,stream in ((BASE_NAME,read(HOME/BASE/'policy.json')['rule']),(A50,lock['rules'][A50])):
        reference=read(exported[name])
        if not np.array_equal(apply(menu,q,stream),np.array([reference[t] for t in orders],np.float32)):
            raise ValueError(f'Previously fielded fixed NAV forecasts differ from the current rule: {name}')
    result=apply(menu,q,lock['rules'][A67])
    p=NAV/(A67+'.json')
    unchanged(p,dict(zip(tokens.tolist(),result.tolist(),strict=True)))
    unchanged(NAV/'exports.json',{'frozen':bind(ROOT/'frozen.json'),'count':len(tokens),'forecasts':{**{n:bind(exported[n]) for n in (A50,BASE_NAME)},A67:bind(p)},
              'bitwise_exact_existing_test_forecasts_for_B_and_a50':True})


def verify_protocol(protocol):
    freeze()
    contracts=read(NAV/'exports.json')
    out={}
    f50=TASK/contracts['forecasts'][A50]['path']
    prior_book=ANCHOR/'NAVTEST'/f'{protocol}-ledger.json'
    previous=read(prior_book)['strategies'][A50]
    receipt=TASK/previous['native_receipt']
    if (digest(f50)!=previous['forecast_sha256'] or digest(receipt)!=previous['native_receipt_sha256']
            or contracts['forecasts'][A50]!=bind(f50)):
        raise ValueError('Do not rescore or modify the accepted half-pull formal artifact')
    out[A50]={**validated_score(receipt,A50,digest(f50),protocol),'reused_exact':True}
    f67=NAV/(A67+'.json')
    if contracts['forecasts'][A67]!=bind(f67) or contracts['frozen']!=bind(ROOT/'frozen.json'):
        raise ValueError('The exact two-thirds future trajectory is absent')
    scored=NAV/protocol
    if not scored.exists():
        with TemporaryDirectory(dir=NAV) as d:
            p=Path(d)/'native'
            subprocess.run([sys.executable,'-Bu','src/score_policies.py','--protocol',protocol,'--split','TEST',
                            '--workers','12','--verify-scenes','16','--output',str(p),'--predictions',A67+'='+str(f67)],
                            cwd=TASK,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},check=True)
            p.rename(scored)
    out[A67]={**validated_score(scored/'complete.json',A67,digest(f67),protocol),'reused_exact':False}
    for item in out.values():
        item['eligible']=item['value']>=(94 if protocol=='v1' else 92)
    unchanged(NAV/f'{protocol}-ledger.json',{'strategies':out,'forecasts':bind(NAV/'exports.json'),'cases':12146})
    print(protocol,out,flush=True)


def verify(name,partial=False):
    torch.set_num_threads(1)
    arm,path=model(name)
    fixture=PACKAGE/'example-features.npz'
    a=read(NAV/'exports.json')
    forecast=TASK/a['forecasts'][name]['path']
    if a['forecasts'][name]!=bind(forecast):
        raise ValueError('Changed causal NAV trajectory')
    metrics={}
    for version in ('v1','v2'):
        if partial and name==A50:
            source=ANCHOR/'NAVTEST'/f'{version}-ledger.json'
        else:
            source=NAV/f'{version}-ledger.json'
        record=read(source)['strategies'][name]
        if record['forecast_sha256']!=digest(forecast) or record['native_receipt_sha256']!=digest(TASK/record['native_receipt']):
            raise ValueError('Missing signed native forecast')
        metrics[version]={k:record[k] for k in ('eligible','value','forecast_sha256','native_receipt_sha256')}
    if not any(info['eligible'] for info in metrics.values()):
        print(name,'No complete NAVSIM qualification',flush=True)
        return False
    by_token=read(forecast)
    with np.load(fixture,allow_pickle=False) as m:
        result=module('bc_more_pull_online',ACTOR).load_policy(path)(*(torch.from_numpy(m[k]) for k in ('z','query','aux'))).numpy()
        expected=np.asarray([by_token[t] for t in m['tokens']],np.float32)
    error=float(np.max(np.abs(result-expected)))
    if error>1e-5 or result.shape!=(8,8,3):
        raise ValueError('Online and native full deployment readouts disagree')
    unchanged(ROOT/'hug-proofs'/(name+'.json'),{'checkpoint':digest(path),'actor':digest(ACTOR),
             'qualified':metrics,'NAVTEST_forecast':bind(forecast),'causal_fixture':bind(fixture),'max_abs_error':error})
    print(arm,metrics,error,flush=True)
    return True


def launch(name,stage):
    with (patch.object(anchor_hug,'ROOT',ROOT),patch.object(anchor_hug,'model',model),
          patch.object(anchor_hug,'ACTOR',ACTOR),patch.object(anchor_hug,'SELECTION',SELECT)):
        anchor_hug.launch(name,stage)


def submit(task,action,after,prereq,gpu=False,priority=-25,name=None):
    p=TASK/'records/edge-cluster/tasks'/(task+'.json')
    if p.is_file():
        return task
    count={'export':6,'v1':12,'v2':12,'pair-gate':6,'pair-full':8}.get(action,80 if gpu else 8)
    cmd=[sys.executable,'-Bu','src/edge_cluster/submit.py',task,'--group',GROUP,
         '--gpus','16' if gpu else '0','--cpus',str(count),'--mem-gb','345' if gpu else '30','--priority',str(priority)]
    if gpu:
        cmd+=['--job',NODE]
    for path in (Path(__file__),ACTOR,PLAN,Path(anchor_hug.__file__),TASK/'src/score_policies.py'):
        cmd+=['--code',str(path.relative_to(TASK))]
    for d in after:
        cmd+=['--after',d]
    for file in prereq:
        cmd+=['--require-input',str(file.relative_to(TASK))]
    tail=[action,*(['--name',name] if name else [])]
    subprocess.run([*cmd,'--','{python}','-Bu',str(Path(__file__).relative_to(TASK)),*tail],cwd=TASK,check=True,stdout=subprocess.DEVNULL)
    print(task,flush=True)
    return task


def queue_nav():
    freeze()
    export_id=submit(GROUP+'-export','export',[],[ROOT/'frozen.json'])
    for version in ('v1','v2'):
        submit(GROUP+'-'+version,version,[export_id],[NAV/'exports.json'])


def gate_task(name):
    assert (RUNTIME/('anchor-'+name)/'smoke/complete.json').is_file()
    prereq=[ROOT/'hug-proofs'/(name+'.json'),RUNTIME/('anchor-'+name)/'smoke/complete.json']
    return submit(GROUP+'-gate-'+name,'gate',[PRIOR_TEACHERS],prereq,True,-13,name)


def queue_hug():
    admitted=[name for name in ARMS if verify(name)]
    prereq=ROOT/'enrolled.json'
    unchanged(prereq,{'names':admitted,'authority':bind(ROOT/'frozen.json')})
    if admitted:
        ids=[gate_task(name) for name in admitted]
        submit(GROUP+'-pair-gate','pair-gate',ids,[prereq])


def existing_full_goal():
    # Only complete exact policies already qualified for a NAV A/B role are eligible here.
    known={
        'anchor-bc-mean-joint-a33':ANCHOR/'NAVTEST/v2-ledger.json',
        'bc-g2-teacher-adapted-a33':TASK/'runtime/edge-target-explore/bc-continuation-hug/hug-proofs/bc-g2-teacher-adapted-a33.json',
        'bc-recorded-adapted-a33':TASK/'runtime/edge-target-explore/bc-continuation-hug/hug-proofs/bc-recorded-adapted-a33.json',
        'source-reference-g2-ungated':TASK/'runtime/edge-target-explore/source-teacher-hug/hug-proofs/source-reference-g2-ungated.json',
        'proposal-ensemble-se2-mean':TASK/'runtime/edge-external/proposal-ensemble/policies/proposal-ensemble-se2-mean/same-actor-proof.json',
    }
    for arm,certificate in known.items():
        path=RUNTIME/arm/'full/complete.json'
        if path.is_file() and certificate.is_file():
            score=read(path)
            if ((score['scenes'],score['reconstructions'],score['controller'])==(436,81,CONTROLLER)
                    and score['scores']['hdscore']>=.45):
                return {'strategy':arm,'native':bind(path),'NAV_certificate':bind(certificate)}
    return None


def compare(stage):
    small=stage=='gate'
    enrollment=read(ROOT/'enrolled.json')
    arms=enrollment['names'] if small else [read(SELECT)['full_nomination']]
    population=anchor_hug.roster() if small else read(Path(anchor_hug.hug.simulator_run.POPULATION))
    keys=[x['scenario_id'] for x in population]
    source=defaultdict(list)
    for q in population:
        source[q['dataset']].append(q['scenario_id'])
    models={'anchor-'+n:stage for n in arms}
    models.update({BASE:stage,PURE:stage,'expert':'full'})
    values,origins={},{}
    for arm,phase in models.items():
        p=RUNTIME/arm/phase
        native=p/'complete.json'
        proof=read(native)
        if ((proof['controller'],proof['scenes'],proof['reconstructions'])!=(CONTROLLER,32 if phase=='gate' else 436,32 if phase=='gate' else 81)
                or proof['protocol_sha256']!=digest(p/'protocol.json')):
            raise ValueError('Incomplete same observed native HUGSIM population')
        origins[arm]=bind(native)
        values[arm]=dict(episode(p/'episodes'/arm/t/'accepted.json') for t in keys)
    def summary(rows):
        return {'means':{arm:float(np.mean([run[t]['metrics']['hdscore'] for t in rows])) for arm,run in values.items()},
                'candidate_minus':{n:{a:paired(values,'anchor-'+n,a,rows) for a in (BASE,PURE,'expert')} for n in arms}}
    main=summary(keys)
    strata={k:summary(v) for k,v in source.items()}
    result={'protocol':CONTROLLER,'scenes':len(keys),'all':main,'subsets':strata,'native':origins}
    if small:
        credible=[n for n in arms if main['means']['anchor-'+n]>=.44 and main['candidate_minus'][n][BASE]['difference']>=-.01
                  and sum(s['candidate_minus'][n][BASE]['difference']>=0 for s in strata.values())>=2]
        other=existing_full_goal()
        best=max(credible,key=lambda n:main['means']['anchor-'+n]) if credible and other is None else None
        result.update(full_nomination=best,already_fulfilled=other)
        unchanged(SELECT,result)
        if best:
            job=submit(GROUP+'-full-'+best,'full',[GROUP+'-pair-gate'],[SELECT,ROOT/'hug-proofs'/(best+'.json')],True,-12,best)
            submit(GROUP+'-pair-full','pair-full',[job],[SELECT])
    else:
        unchanged(ROOT/'full-accepted.json',result)
    print(main,result.get('full_nomination'),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('export','v1','v2','verify','smoke','gate','full','queue-nav','gate-task','queue-hug','pair-gate','pair-full'))
    cli.add_argument('--name',choices=ARMS)
    cli.add_argument('--reuse-prior-a50',action='store_true')
    args=cli.parse_args()
    action=args.action
    if action in ('smoke','gate','full'):
        launch(args.name,action)
    elif action in ('v1','v2'):
        verify_protocol(action)
    elif action.startswith('pair-'):
        compare(action[5:])
    elif action=='verify':
        verify(args.name,args.reuse_prior_a50)
    elif action=='gate-task':
        gate_task(args.name)
    else:
        {'export':export,'queue-nav':queue_nav,'queue-hug':queue_hug}[action]()
