"""Raw costs for both capacities at their declared full-TUNE selected dose."""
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

def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    selection=ROOT/'resources/S203_DOSE_SELECTION_V1.json'
    while not selection.exists():time.sleep(30)
    assert read(selection)['no_TEST_based_dose_choice']
    worker=ROOT/'code/stage2_raw_cost_v2.py';graphs=[]
    for width in [256,512]:
        name=f'S203_K1_W{width}'
        with (ROOT/'runtime/DSW_SINGLE_GPU.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            logpath=ROOT/'logs'/f'{name}_raw_DSW_v1.log'
            with logpath.open('x') as log:
                subprocess.run([sys.executable,'-u','-B',worker,'prepare','--name',name],stdout=log,stderr=subprocess.STDOUT,check=True)
                subprocess.run([sys.executable,'-u','-B',worker,'worker','--name',name,'--scope','DSW'],stdout=log,stderr=subprocess.STDOUT,check=True)
            fcntl.flock(lock,fcntl.LOCK_UN)
        codes=[worker,ROOT/'code/conditional_K1_runtime_v1.py',ROOT/'code/s201_actual_matching_v1.py',
               ROOT/'code/actual_runtime_DSW_v1.py',ROOT/'code/actual_candidate_runtime_v1.py']
        codes+=list((B16/'frozen/train_v1').glob('*.py'))+list((ROOT/'frozen/feedback_v3').glob('*.py'))
        def submit(tail,gpu,cpu,mem,priority,after,action,scope):
            ident=f'b16_s2_raw_{name}_{tail}_v1'
            cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpu),'--cpus',str(cpu),
                 '--mem-gb',str(mem),'--priority',str(priority),'--stall-seconds','1800']
            for parent in after:cmd+=['--after',parent]
            for code in codes:cmd+=['--code',str(code)]
            task=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B',str(worker),action,
                '--name',name,'--scope',scope],text=True))
            save(ROOT/'resources/tasks'/(ident+'.json'),task);return ident
        real=submit('real16',16,128,384,149,[],'launch','REAL16')
        formal=submit('formal',16,128,384,154,[real],'launch','formal')
        final=submit('accept',0,32,96,136,[formal],'audit','formal')
        graph=dict(name=name,tasks=[real,formal,final],selection=ref(selection))
        save(ROOT/f'resources/RAW_{name}_TASK_GRAPH_V1.json',dict(
            status='SUBMITTED_TUNE_SELECTED_STRONG_K1_RAW_COST',**graph))
        graphs.append(graph);print('STRONG_K1_RAW_DSW_AND_COST_PROMOTED',width,flush=True)
    save(ROOT/'resources/S203_RAW_COST_PROMOTION_COMPLETE_V1.json',dict(
        status='COMPLETE_BOTH_TUNE_SELECTED_K1_RAW_COSTS_DSW_AND_QUEUED',graphs=graphs))

if __name__=='__main__':main()
