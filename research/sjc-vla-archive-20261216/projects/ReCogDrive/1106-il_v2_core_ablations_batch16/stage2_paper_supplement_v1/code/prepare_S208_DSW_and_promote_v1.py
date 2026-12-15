"""Serial DSW GPU checks for the other two fixed seeds, then public promotion."""
from pathlib import Path
import os
import socket
import subprocess
import sys
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]


def execute(root,script,args,label):
    log=root/'runtime'/(label+'.log')
    with log.open('x') as handle:
        subprocess.run([sys.executable,'-u','-B',root/'code'/script,*args],
                       env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),
                       stdout=handle,stderr=subprocess.STDOUT,check=True)


def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    outputs=[]
    for seed in [20261026,20261028]:
        root=ROOT/f'S208_transfers/S{seed}'
        if not (root/'resources/RAW_PREFLIGHT.json').exists():
            execute(root,'hugsim_final_job_v3.py',['preflight'],'DSW_raw_v2')
        if not (root/'resources/DSW_SMOKE.json').exists():
            execute(root,'hugsim_final_job_v3.py',['smoke'],'DSW_HUG_v2')
        if not (root/'navhard/DSW_generate_GATE.json').exists():
            execute(root,'navhard_job.py',['run','--scope','DSW','--kind','policy'],'DSW_navhard_policy_v1')
        if not (root/'navhard/scores/DSW/COMPLETE.json').exists():
            execute(root,'navhard_job.py',['run','--scope','DSW','--kind','metric','--workers','2'],'DSW_navhard_metric_v1')
        subprocess.run([sys.executable,'-u','-B',ROOT/'code/dispatch_transfer_v1.py',
                        '--root',root,'--prefix',f'S208_S{seed}',
                        '--hugsim-job','hugsim_chunked_v1.py','--navhard-job','navhard_job.py',
                        '--priority','180'],check=True)
        outputs.append(dict(seed=seed,task_graph=ref(root/'resources/TASK_GRAPH_V1.json')))
        print('S208_DSW_CHECKED_AND_PROMOTED',seed,flush=True)
    save(ROOT/'resources/S208_DSW_AND_PROMOTION_COMPLETE_V1.json',dict(
        status='PASS_S208_TWO_OTHER_SEEDS_DSW_AND_QUEUED_FULL_TRANSFER',models=outputs,
        main_model_unchanged=True,new_policy_episodes_required=True))


if __name__=='__main__':main()
