"""Register and accept the fixed target-side HUG panel and at most two full nominees."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import numpy as np

from hug_panel import CONTROL, CONTROLLER, HOME, ROOT, TASK, bind, panel
from hug_pairs import episode
from hug_readout import load_policy
from transfer_new import digest, read, unchanged

RUNTIME=TASK/'runtime/edge-evening/hugsim'/CONTROLLER
STUDY=TASK/'research/edge-hug-target-panel.md'
OFF=ROOT/'NAVTEST'
PRIMARY='local-same-epsilon-ungated'
REFERENCE=(PRIMARY,'local-nominee','local-hard-behavior','compact-nominee')
ACTOR=TASK/'src/edge_target_explore/hug_panel.py'
GROUP='c4-vla1202-target-hug'
NODE='dlc1y655hnd6ohva'


def item(path):return str(path.relative_to(TASK))


def submit(name,cores,memory,gpu,priority,run,needs=(),receipts=()):
    command=[sys.executable,'-B',str(TASK/'src/edge_cluster/submit.py'),name,'--job',NODE,'--group',GROUP,
             '--gpus',str(gpu),'--cpus',str(cores),'--mem-gb',str(memory),'--priority',str(priority)]
    for p in (ACTOR,Path(__file__),TASK/'src/edge_target_explore/hug_readout.py',TASK/'src/edge_target_explore/readout.py',
              TASK/'src/edge_evening/hug.py',TASK/'src/edge_hugsim/run.py',TASK/'src/edge_hugsim/actor.py'):
        command+=['--code',item(p)]
    for need in needs:command+=['--after',need]
    for proof in receipts:command+=['--require-input',item(proof)]
    subprocess.run([*command,'--',*map(str,run)],cwd=TASK,check=True,stdout=subprocess.DEVNULL)


def check_fixtures(names):
    import torch

    fixture=TASK/'delivery/edge-g2-94-92/example-features.npz'; torch.set_num_threads(1)
    with np.load(fixture,allow_pickle=False) as x:
        tokens=x['tokens']; inputs=[torch.from_numpy(x[k]) for k in ('z','query','aux')]
    proof={}
    for name in names:
        policy=HOME/bind(name,'smoke')/'policy.json'; actor=load_policy(policy)
        path=(TASK/'runtime/edge-local-consensus/official/TEST/drivor-mean.json') if name==CONTROL else OFF/(name+'.json')
        official=read(path); expected=np.array([official[t] for t in tokens],dtype=np.float32)
        obs=actor(*inputs).numpy(); max_err=float(np.abs(expected-obs).max())
        if obs.shape!=(8,8,3) or max_err>1e-5:raise ValueError('Live actor violates its exact NAVTEST identity')
        proof[name]={'forecast':digest(path),'program':digest(policy),'observations':digest(fixture),'max_absolute_error':max_err}
    unchanged(ROOT/'hug-fixed-candidate-parity.json',proof)


def launch_stage(name,stage,priority):
    prereqs=[ROOT/'hug-panel.json',ROOT/'hug-fixed-candidate-parity.json',STUDY,
             RUNTIME/'target-joint-a50/smoke/complete.json',OFF/'v1-ledger.json',OFF/'v2-ledger.json']
    if stage=='full':prereqs.append(ROOT/'hug-panel-selection.json')
    task=f'c4-e4-hug-search-{stage}-{name}'
    submit(task,80,345,16,priority,['{python}','-Bu',item(ACTOR),'launch',CONTROLLER,'target-'+name,stage],receipts=prereqs)
    return task


def schedule():
    roster=panel()
    v1,v2=(read(OFF/(v+'-ledger.json')) for v in ('v1','v2'))
    names=tuple(dict.fromkeys(['joint-a50','joint-a67',*(max((k for k,r in d['target_search'].items() if k.startswith(v+'-') and r['eligible']),
             key=lambda k:d['target_search'][k]['value']) for v,d in (('v1',v1),('v2',v2)))]))
    names=[k for k in names if any(d['target_search'].get(k,{}).get('eligible') for d in (v1,v2))]
    check_fixtures([*names,CONTROL]); p=ROOT/'hug-panel-enrollment.json'
    unchanged(p,{'stage':'fixed physical 16-case target exploration','panel':digest(ROOT/'hug-panel.json'),'study':digest(STUDY),
                 'ledgers':{v:digest(OFF/(v+'-ledger.json')) for v in ('v1','v2')},'cases':len(roster),'candidates':names,'other_controls':list(REFERENCE)+[CONTROL]})
    jobs=[launch_stage(k,'gate',-16) for k in [*names,CONTROL]]
    submit('c4-e4-hug-search-panel-select',4,12,0,-26,['{python}','-Bu',item(Path(__file__)),'choose'],needs=jobs,receipts=[p])
    print(names,flush=True)


def choose():
    p=ROOT/'hug-panel-enrollment.json'; ledger=read(p); cases=panel()
    if ledger['panel']!=digest(ROOT/'hug-panel.json') or ledger['study']!=digest(STUDY):raise ValueError('Changed exploratory HUG panel')
    results={}; first={}
    for head in [*REFERENCE, *('target-'+k for k in [*ledger['candidates'],CONTROL])]:
        stage='full' if head in REFERENCE else 'gate'
        path=RUNTIME/head/stage; proof=path/'complete.json'; declared=read(proof)
        if (declared['controller'],declared['scenes'])!=(CONTROLLER,436 if stage=='full' else 16):
            raise ValueError('Different real controller or unexpected roster')
        where=path/'episodes'/head; actual=[]
        for case in cases:
            key,out=episode(where/case/'accepted.json')
            identity=(out['first'],out['scenario'],out['seed'],out['reconstruction'])
            if key!=case or identity!=first.setdefault(case,identity):
                raise ValueError('Different realized HUGSIM initial conditions before policy execution')
            actual.append(out['metrics']['hdscore'])
        results[head]={'score':float(np.mean(actual)), 'per_episode_hd':actual,'native_receipt':digest(proof)}
    selected=sorted(ledger['candidates'],key=lambda k:-results['target-'+k]['score'])[:2]
    output=ROOT/'hug-panel-selection.json'; unchanged(output,{'population':digest(p),'scope':'target panel exploratory selection',
                        'scenes':cases,'scores':results,'full_nominations':selected})
    for rank,name in enumerate(selected):launch_stage(name,'full',-16+rank)
    print(selected,{k:v['score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('action',choices=('schedule','choose'));arg=a.parse_args()
    {'schedule':schedule,'choose':choose}[arg.action]()
