"""Serialize own DSW checks; dynamically queue ready raw-cost controls."""
from pathlib import Path
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';GROUP='b16_s2_raw_cost_v1'
NAMES=['S201_ACTUAL_FIXED','S201_ACTUAL_NORMAL','S202_BASE33','S210_A_BASE','S211_A_SELECTED','S212_G_PREFIX3']

def source(name):
    if name in ['S210_A_BASE','S211_A_SELECTED']:return ROOT/'accepted/S210_S211_A_DIRECT_V1.json'
    if name=='S201_ACTUAL_FIXED':return ROOT/'accepted/S2_01_ACTUAL_FIXED_V1.json'
    cp=ROOT/'configs'/({'S201_ACTUAL_NORMAL':'S201_NORMAL','S212_G_PREFIX3':'S212_G_PREFIX3'}.get(name,'S202_BASE33_S20261027')+'.json')
    return ROOT/'accepted'/(read(cp)['name']+'.json')

def dispatch(name):
    worker=ROOT/'code/stage2_raw_cost_v1.py'
    codes=[worker,ROOT/'code/preview_action_runtime_v1.py',ROOT/'code/actual_candidate_runtime_v1.py',
           ROOT/'code/actual_runtime_DSW_v1.py',ROOT/'code/s201_actual_matching_v1.py',
           B16/'code/native_reference_runtime.py',
           B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation/code/runtime_perf.py',
           B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation/code/affine_kv.py',
           B16.parent/'1102-repair_framework_consolidation_batch13/code/b13_deployment_summary.py']
    codes+=list((B16/'frozen/train_v1').glob('*.py'))
    def submit(tail,gpus,cpus,memory,priority,after,scope):
        ident=f'b16_s2_raw_{name}_{tail}_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
        if receipt.exists():return ident
        command=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
                 '--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1800']
        for parent in after:command+=['--after',parent]
        for code in codes:command+=['--code',str(code)]
        command+=['--','{python}','-u','-B',str(worker),'audit' if tail=='accept' else 'launch',
                  '--name',name,'--scope',scope]
        task=json.loads(subprocess.check_output(command,text=True));save(receipt,task);return ident
    real=submit('real16',16,128,384,149,[],'REAL16')
    formal=submit('formal',16,128,384,154,[real],'formal')
    final=submit('accept',0,32,96,136,[formal],'formal')
    save(ROOT/f'resources/RAW_{name}_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_B16_STAGE2_RAW_FUNCTIONAL_AND_COST',group=GROUP,
        name=name,tasks=[real,formal,final],source=ref(source(name)),
        protocol=ref(ROOT/f'deployment/{name}/PROTOCOL.json'),
        DSW=ref(ROOT/f'deployment/{name}/card00/DSW/{name}/COMPLETE.json'),
        priority_only_no_unrelated_completion_gates=True))
    print('STAGE2_RAW_CONTROL_PROMOTED',name,flush=True)

def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    lock=ROOT/'runtime/DSW_SINGLE_GPU.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    while True:
        pending=[]
        for name in NAMES:
            if (ROOT/f'resources/RAW_{name}_TASK_GRAPH_V1.json').exists():continue
            pending.append(name)
            if not source(name).exists():continue
            worker=ROOT/'code/stage2_raw_cost_v1.py'
            logs=ROOT/'logs/stage2_raw_DSW';logs.mkdir(parents=True,exist_ok=True)
            with lock.open('a') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                with (logs/(name+'.log')).open('a') as log:
                    if not (ROOT/f'deployment/{name}/PROTOCOL.json').exists():
                        subprocess.run([sys.executable,'-u','-B',worker,'prepare','--name',name],
                            stdout=log,stderr=subprocess.STDOUT,check=True)
                    if not (ROOT/f'deployment/{name}/card00/DSW/{name}/COMPLETE.json').exists():
                        subprocess.run([sys.executable,'-u','-B',worker,'worker','--name',name,'--scope','DSW'],
                            stdout=log,stderr=subprocess.STDOUT,check=True)
                fcntl.flock(handle,fcntl.LOCK_UN)
            dispatch(name)
        if not pending:
            save(ROOT/'resources/S2_RAW_ALL_SIX_PROMOTED_V1.json',dict(
                status='COMPLETE_SIX_DECLARED_RAW_CONTROLS_DSW_AND_QUEUED',names=NAMES))
            print('STAGE2_RAW_ALL_SIX_PROMOTED',flush=True);return
        time.sleep(30)

if __name__=='__main__':main()
