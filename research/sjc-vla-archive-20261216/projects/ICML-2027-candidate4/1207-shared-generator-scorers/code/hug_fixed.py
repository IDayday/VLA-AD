"""Run closed-loop HUGSIM with four independent processes per assigned PPU."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import numpy as np
import torch

from scorer_actor import HOME, ORIGINAL, PRIOR, read
sys.path.insert(0,str(ORIGINAL/'src/edge_evening'))
import hug

CONTROLLER='corrected_heading_v1'
BASE=ORIGINAL/'runtime/edge-evening/hugsim/corrected_heading_v1/proposal-ensemble-se2-mean/full/episodes/proposal-ensemble-se2-mean'


def register(name,scope):
    path=HOME/'inputs'/f'{name}.json'
    actor=HOME/'code/scorer_actor.py'
    source=hug.read(hug.REFERENCE/'protocol.json')
    payload={'kind':'custom','method':name,'weights':str(path),'weights_sha256':hug.sha(path),
             'plugin':str(actor),'plugin_sha256':hug.sha(actor)}
    root=HOME/'results/hugsim'/name/scope
    root.mkdir(exist_ok=True,parents=True)
    maps=root/'map-cache'; prior=ORIGINAL/'runtime/edge-hugsim/proposals-v1/map-cache'
    if prior.is_dir() and not maps.exists():
        try: maps.symlink_to(prior,target_is_directory=True)
        except FileExistsError: pass
    layout=HOME/'inputs/hug-layout.json'
    protocol=dict(source,controller=CONTROLLER,engineering=scope=='smoke',models={name:payload},
                  num_scenarios=4 if scope=='smoke' else 436,gate_cases=None,
                  sources=source['sources']+[hug.file_ref(p) for p in (path,actor,layout,Path(__file__),hug.CONTROLLER_SOURCES/'hg_controller_diagnosis.py')])
    hug.write_once(root/'protocol.json',protocol)
    return root,protocol


def roster(protocol):
    if protocol['engineering']:
        return hug.cases(dict(protocol,engineering=False,num_scenarios=436))[:4]
    rows={row['scenario_id']:row for row in hug.cases(protocol)}
    order=read(HOME/'inputs/hug-layout.json')['order']
    if set(order)!=set(rows) or len(order)!=len(rows):
        raise ValueError('The workload layout changed the full HUGSIM case set')
    return [rows[token] for token in order]


def make_layout():
    name='selection-'+read(PRIOR/'results/selected.json')['name']
    original=PRIOR/'results/hugsim'/name/'full'
    elapsed={}
    for row in hug.cases(read(original/'protocol.json')):
        token=row['scenario_id']
        elapsed[token]=float(read(original/'episodes'/name/token/'COMPLETE.json')['episode_seconds'])
    n=64
    task_lists=[[] for _ in range(n)]
    hours=[0.]*n
    count,extra=divmod(len(elapsed),n)
    for case in sorted(elapsed,key=lambda token:(-elapsed[token],token)):
        rank=min((i for i in range(n) if len(task_lists[i])<count+(i<extra)),key=lambda i:(hours[i],i))
        task_lists[rank].append(case)
        hours[rank]+=elapsed[case]
    order=[cases[slot] for slot in range(count+1) for cases in task_lists if slot<len(cases)]
    if [order[i::n] for i in range(n)]!=task_lists:
        raise ValueError('The native strided workers would receive a different layout')
    hug.write_once(HOME/'inputs/hug-layout.json',{'order':order,'estimated_rank_seconds':hours,
                                               'source_protocol':str(original/'protocol.json')})


def audit(root,name,row):
    sys.path.insert(0,str(hug.ALPA_SIM_CODE))
    from batch import check_case
    location=hug.simulator_run.scene_folder(root,name,row)
    result,receipt=hug.verify(location,row,check_case,accept=False)
    if receipt!=hug.read(location/'accepted.json') or receipt['first']!=hug.read(BASE/row['scenario_id']/'accepted.json')['first']:
        raise ValueError(f'Changed official HUGSIM rollout or first actual observation at {location}')
    return result['raw_official_scores']


def launch(name,scope,root,protocol):
    original=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    n=1 if scope=='smoke' else 16
    if len(original)!=n or len(set(original))!=n or torch.cuda.device_count()!=n:
        raise ValueError(f'Expected {n} granted physical PPUs')
    cards=original*4
    scenes=roster(protocol)
    if len(scenes)!=(4 if scope=='smoke' else 436):
        raise ValueError('Unexpected exact HUGSIM scenario set')
    env=dict(os.environ,LD_LIBRARY_PATH=str(hug.GL)+':'+os.environ.get('LD_LIBRARY_PATH',''),
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    children=[]
    checked={}
    try:
        for rank,card in enumerate(cards):
            argv=[sys.executable,'-Bu',__file__,'worker',name,scope,str(rank),str(len(cards))]
            with (root/f'rank-{rank:02}.log').open('a') as log:
                children.append(subprocess.Popen(argv,env=dict(env,CUDA_VISIBLE_DEVICES=card),stdout=log,stderr=subprocess.STDOUT))
        with ProcessPoolExecutor(4 if scope=='smoke' else 32,mp_context=multiprocessing.get_context('fork')) as pool:
            candidates={row['scenario_id']:row for row in scenes}
            while candidates or any(p.poll() is None for p in children):
                if any(p.poll() not in (None,0) for p in children):
                    raise RuntimeError('A HUGSIM worker failed: see its committed rank log')
                ready=[token for token in candidates if (root/'episodes'/name/token/'accepted.json').is_file()]
                for token in ready:
                    checked[token]=pool.submit(audit,root,name,candidates.pop(token))
                if not ready and candidates and all(p.poll()==0 for p in children):
                    raise ValueError('Native ranks completed without all planned case receipts')
                if candidates or any(p.poll() is None for p in children): sleep(4)
            finished={token:result.result() for token,result in checked.items()}
    finally:
        for p in children:
            if p.poll() is None: p.terminate()
        for p in children: p.wait()
    physical=[hug.read(root/f'worker-{rank:03}'/(name+'.device.json'))['uuid'] for rank in range(len(cards))]
    labels=set(physical)
    if len(finished)!=len(scenes) or len(labels)!=n or any(physical.count(uid)!=4 for uid in labels):
        raise ValueError('Expected all planned outcomes and four lanes on each actual physical device')
    metrics={k:float(np.mean([row[k] for row in finished.values()])) for k in ('hdscore','rc','nc','dac','ttc','c','pdms')}
    hug.write_once(root/'complete.json',{'arm':name,'scenes':len(scenes),'controller':CONTROLLER,'scores':metrics,
                   'reconstructions':len({r['reconstruction'] for r in scenes}),'lanes_per_card':4,
                   'physical_devices':sorted(labels),'paired_first_conditions':True,'protocol_sha256':hug.sha(root/'protocol.json')})
    print(name,len(finished),metrics,flush=True)


if __name__=='__main__':
    if sys.argv[1:] == ['layout']:
        make_layout()
        raise SystemExit(0)
    action,name,scope,*args=sys.argv[1:]
    root,protocol=register(name,scope)
    if action=='worker':
        native=hug.simulator_run
        native.case_rows=roster
        native.verify_trace=hug.verify
        native.worker(root,int(args[0]),int(args[1]))
    elif action=='launch': launch(name,scope,root,protocol)
