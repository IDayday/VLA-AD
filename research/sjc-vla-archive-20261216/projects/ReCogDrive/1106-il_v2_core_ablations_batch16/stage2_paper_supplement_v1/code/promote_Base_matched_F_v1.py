"""Await accepted Base source, then serialized DSW and priority-only F jobs."""
from pathlib import Path
import fcntl
import os
import socket
import subprocess
import sys
import time
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]

def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    source=ROOT/'resources/S202_SOURCE_ACCEPTANCE_V1.json'
    while not source.exists():time.sleep(30)
    assert read(source)['status']=='PASS_B16_S202_FULL_BASE_SAMPLING_NATIVE_FEEDBACK'
    logs=ROOT/'logs/Base_matched_F_DSW';logs.mkdir(parents=True,exist_ok=True)
    lock=ROOT/'runtime/DSW_SINGLE_GPU.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        gate=ROOT/'cache/query/BASE33/DSW/rank00/COMPLETE.json'
        if not gate.exists():
            with (logs/'query.log').open('x') as log:
                subprocess.run([sys.executable,'-u','-B',ROOT/'code/query_cache_v1.py','rank',
                    '--name','BASE33','--scope','DSW','--rank','0','--world','1'],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        fcntl.flock(handle,fcntl.LOCK_UN)
    subprocess.run([sys.executable,'-u','-B',ROOT/'code/dispatch_query_cache_v1.py','--name','BASE33'],check=True)
    subprocess.run([sys.executable,'-u','-B',ROOT/'code/prepare_Base_F_v1.py'],check=True)
    paths=[]
    for seed in [20261027,20261026,20261028]:
        cp=ROOT/f'configs/S202_BASE33_S{seed}.json';cfg=read(cp)
        gate=ROOT/f'resources/{cfg["name"]}_DSW_GATE_V1.json'
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            if not gate.exists():
                with (logs/f'F_S{seed}.log').open('x') as log:
                    subprocess.run([sys.executable,'-u','-B',ROOT/'code/noise_matched_F_v1.py',
                        'smoke','--config',cp],stdout=log,stderr=subprocess.STDOUT,check=True)
            fcntl.flock(handle,fcntl.LOCK_UN)
        dispatcher=ROOT/'code'/('dispatch_noise_F_v1.py' if seed==20261027 else 'dispatch_noise_F_repeats_v1.py')
        subprocess.run([sys.executable,'-u','-B',dispatcher,'--config',cp],check=True)
        paths.append(ref(ROOT/f'resources/{cfg["name"]}_TASK_GRAPH_V1.json'))
        print('BASE_MATCHED_OWN_NOISE_F_PROMOTED',seed,flush=True)
    frozen=read(ROOT/'resources/S202_BUDGET_N_FROZEN_V1.json')
    assert frozen['selected_N']==33,'An extra timing-frozen N requires its own prefix Oracle and matched F; never silently skip it.'
    save(ROOT/'resources/S202_MATCHED_F_ALL_THREE_PROMOTED_V1.json',dict(
        status='PASS_BASE33_MATCHED_F_DSW_AND_THREE_DECLARED_SEEDS_QUEUED',
        source=ref(source),query_tasks=ref(ROOT/'resources/QUERY_BASE33_TASK_GRAPH_V1.json'),
        model_tasks=paths,N33_is_also_timing_budget_match=True,
        no_extra_N_justified_by_frozen_timing=True,all_models_jointly_score_33_actual_current_candidates=True))
    print('ALL_BASE_MATCHED_F_SEEDS_QUEUED',flush=True)

if __name__=='__main__':main()
