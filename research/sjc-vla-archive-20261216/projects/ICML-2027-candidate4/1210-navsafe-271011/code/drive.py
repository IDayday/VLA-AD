"""Run and verify the fixed 280-scene PPU NavSafe campaign on the named node."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import numpy as np


HOME=Path(__file__).resolve().parents[1]
TASK=HOME.parent/'1202-vla-action-head'
EXTERNAL=TASK/'src/edge_external'
ROOT=HOME/'runtime/edge-external/navsafe'
REF=TASK/'runtime/edge-external/navsafe'
ARM='single-271011-b'
CONTROL='proposal-ensemble-se2-mean'
NODE='dlc1eyurd7t0qa1g-master-0'
SCENE=HOME/'code/navsafe_scene.sh'
SCORER=HOME.parent/'1207-shared-generator-scorers/code/scorer_actor.py'
PICKED=HOME.parent/'1207-shared-generator-scorers/results/complete.json'
sys.path.insert(0,str(EXTERNAL))
import navsafe_runner as native

read,sha,write=native.read,native.sha,native.write


def prepare():
    source=read(REF/'freeze.json')
    inherited=read(REF/'balanced-schedule.json')
    policy=read(HOME/'inputs/policy.json')
    previous=read(PICKED)['ablation']['p1-271011']['configuration']
    if policy!={'role':'B',**previous} or len(source['rows'])!=280:
        raise ValueError('Unexpected single head or historical NavSafe population')
    tokens={row['token'] for row in source['rows']}
    history=inherited['scene_history_length_frames']
    if set(history)!=tokens:
        raise ValueError('Historical durations do not cover the full test set')
    source['frozen_weights']={ARM:sha(HOME/'inputs/policy.json')}
    required=(Path(__file__), SCENE, HOME/'code/scene.py', HOME/'code/actor.py', SCORER, PICKED,
              HOME.parent/'1207-ranked-head-selection/code/selected_actor.py',
              TASK/'runtime/edge-target-explore/human-same-anchor-ab/numeric-assets.json',
              REF/'human-final-a/matched-with-b/paired-scenes.csv')
    source['sources_sha256'].update({str(p):sha(p) for p in required})
    source['order']=sorted(history,key=lambda token:(-history[token],token))
    source['smoke_tokens']=sorted(history,key=lambda token:(abs(history[token]-64),token))[:4]
    destination=ROOT/'freeze.json'
    if destination.is_file() and read(destination)!=source:
        raise ValueError('An existing campaign already has a different identity')
    if not destination.is_file():write(destination,source)


def invoke(command, **settings):
    if Path(command[0])!=EXTERNAL/'navsafe.sh' or settings.get('timeout')!=3600:
        raise ValueError('Unexpected original scene launcher configuration')
    settings['timeout']=14400
    return subprocess.run([str(SCENE),*command[1:]],**settings)


def reference_scenes():
    records={}
    for p in sorted((REF/'ensemble-final-b').glob(f'*/episodes/*/{CONTROL}/accepted.json')):
        token=p.parent.parent.name
        if token in records:
            raise ValueError('Historical B04 has duplicated accepted scenes')
        records[token]=p
    if len(records)!=280:
        raise ValueError(f'Found only {len(records)} original B04 native acceptances')
    return records


def verify_scene(result, historical, engineering=False):
    source=read(historical)
    if result['observed']['first']!=source['observed']['first']:
        raise ValueError(f"Changed initial camera or ego state for {result['token']}")
    if not engineering:
        folder=Path(result['run'])
        evidence='navsafe_metrics.json' if result['state']=='SCORED' else 'event_outcome.json'
        if sha(folder/evidence)!=result['metric_sha256']:
            raise ValueError(f'Changed raw NavSafe score at {folder}')
    return result


def aggregate(results, history, roster, root):
    compared=[]
    prior_list=[]
    with (REF/'human-final-a/matched-with-b/paired-scenes.csv').open() as handle:
        baseline={row['case']:row for row in csv.DictReader(handle)}
    if set(baseline)!=set(results) or set(history)!=set(results):
        raise ValueError('Missing or additional NavSafe scenes')
    for token,event in sorted(results.items()):
        original=read(history[token]); declared=float(baseline[token][CONTROL]); prior_list.append(declared)
        if original['state']!='SCORED' or abs(original['score']-declared)>1e-8:
            raise ValueError(f'The historical control score changed for {token}')
        if event['state']=='SCORED':
            compared.append((token,event['score']-declared))
    scores=[row['score'] for row in results.values() if row['state']=='SCORED']
    delta=np.array([value for _,value in compared]); bands=None
    if len(delta):
        recordings={case:row['source_recording'] for case,row in roster.items()}
        unique,index=np.unique([recordings[t] for t,_ in compared],return_inverse=True)
        draws=np.random.default_rng(270911).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10_000)
        bands=np.quantile((draws@np.bincount(index,weights=delta))/(draws@np.bincount(index)),[.025,.975]).tolist()
    path=root/'paired-scenes.csv'
    with path.open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['token','source_recording','single_271011_driving_score','B04','expert','winner','outcome'])
        writer.writerows([token,roster[token]['source_recording'],d['score'],baseline[token][CONTROL],baseline[token]['expert'],
                          baseline[token]['winner'],d['reason']] for token,d in sorted(results.items()))
    output={'status':'NAVSAFE_280_SINGLE_271011_B_COMPLETE','scenes':len(results),'scored':len(scores),
            'unscorable':len(results)-len(scores),'driving_score':float(np.mean(scores)) if scores else None,
            'control_b04_score':float(np.mean(prior_list)), 'paired_scenes':len(delta),
            'paired_delta':float(delta.mean()) if len(delta) else None,'recording_bootstrap_ci95':bands,
            'successes':sum(bool(row['success']) for row in results.values()),
            'termination':dict(Counter(row['reason'] for row in results.values())),
            'freeze_sha256':sha(ROOT/'freeze.json'),'csv_sha256':sha(path),'same_initial_observation':True,
            'compute':read(root/'compute.json')}
    write(root/'complete.json',output)
    print(output,flush=True)


def run(engineering, lanes):
    from collections import deque
    from threading import Lock
    import torch

    lock=read(ROOT/'freeze.json')
    if any(sha(source)!=digest for source,digest in lock['sources_sha256'].items()):
        raise ValueError('The frozen renderer or policy source changed')
    if not engineering and (socket.gethostname()!=NODE or os.environ.get('COMPUTE_POOL_NODE')!=NODE):
        raise ValueError('Run production through the public pool on the explicitly requested node')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    expected=1 if engineering else 16
    if len(set(devices))!=expected or len(devices)!=expected or torch.cuda.device_count()!=expected:
        raise ValueError(f'Expected {expected} physically assigned PPUs')
    if engineering:
        progress=lambda *_:None
    else:
        sys.path.insert(0,'/mnt/workspace/compute-pool')
        from poollib.monitor import progress
    history=reference_scenes()
    roster={row['token']:row for row in lock['rows']}
    tokens=lock['smoke_tokens'] if engineering else lock['order']
    root=ROOT/('engineering' if engineering else 'full')
    root.mkdir(exist_ok=True)
    native.ROOT=ROOT
    native.subprocess=SimpleNamespace(run=invoke,STDOUT=subprocess.STDOUT)
    write(root/'compute.json',{'hostname':socket.gethostname(),'devices':devices,'lanes_per_card':lanes,
                               'audit_workers':lanes if engineering else 32})
    waiting=deque(tokens)
    mutex=Lock()
    future_audits={}
    failed={}
    with ThreadPoolExecutor(max_workers=lanes if engineering else 32) as auditors:
        def lane(slot,device):
            while True:
                with mutex:
                    if not waiting:return
                    token=waiting.popleft()
                try:
                    row=native.settle(root,roster[token],ARM,device,slot,engineering)
                    with mutex:
                        future_audits[token]=auditors.submit(verify_scene,row,history[token],engineering)
                        progress(len(future_audits),len(tokens),'native-scenes')
                except (RuntimeError,subprocess.TimeoutExpired,OSError) as error:
                    with mutex:
                        failed[token]=str(error)
                        write(root/'failures.json',failed)
                        if len(failed)>=8 and not future_audits:
                            waiting.clear()
                    print(f'Unaccepted {token}: {error}',flush=True)

        with ThreadPoolExecutor(max_workers=expected*lanes) as workers:
            for item in as_completed([workers.submit(lane,i,card) for i,card in enumerate(devices*lanes)]):
                item.result()
        if failed and not engineering and len(failed)<16 and len(future_audits)+len(failed)==len(tokens):
            waiting.extend(failed)
            failed.clear()
            with ThreadPoolExecutor(max_workers=expected) as recovery:
                for item in as_completed([recovery.submit(lane,i,card) for i,card in enumerate(devices)]):
                    item.result()
        checked={key:future.result() for key,future in future_audits.items()}
    if set(checked)!=set(tokens):
        raise ValueError(f'Need {len(tokens)} validated scenes, found {len(checked)}')
    if engineering:
        write(root/'complete.json',{'status':'NAVSAFE_SINGLE_271011_ENGINEERING_PAIRED','checked':sorted(checked),
              'scenes':len(checked),'same_initial_observation':True,'lanes_per_card':lanes,'freeze_sha256':sha(ROOT/'freeze.json')})
    else:
        aggregate(checked,history,roster,root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','smoke','full'))
    parser.add_argument('--lanes',type=int,choices=(1,2,4),default=4)
    args=parser.parse_args()
    prepare() if args.action=='prepare' else run(args.action=='smoke',args.lanes)
