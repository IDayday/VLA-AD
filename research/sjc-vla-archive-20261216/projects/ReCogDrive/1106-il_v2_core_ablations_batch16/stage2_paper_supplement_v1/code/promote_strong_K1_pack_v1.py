"""After CAL selection/refit: DSW real G, complete packed feedback and K1 slices."""
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';GROUP='b16_s203_full_K1_feedback_v1'


def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    library=ROOT/'libraries/S203_ALLTRAIN_PACK6/COMPLETE.json'
    assert read(library)['pack_only_for_shared_G_feedback']
    frozen=ROOT/'frozen/feedback_v3'
    gate=B16/'feedback/S2/S203_ALLTRAIN_PACK6/K6/DSW_GATE.json'
    if not gate.exists():
        with (ROOT/'logs/S203_full_pack_DSW_v1.log').open('x') as handle:
            subprocess.run([sys.executable,'-u','-B',frozen/'b16_feedback_worker.py',
                            '--scope','DSW','--rank','0','--world','1'],
                env=dict(os.environ,B16_LIBRARY_PATH=str(library),PYTHONDONTWRITEBYTECODE='1',
                         PYTHONPATH=os.pathsep.join([str(frozen),str(B16/'frozen/train_v1')])),
                stdout=handle,stderr=subprocess.STDOUT,check=True)
    assert read(gate)['status']=='PASS_B13_IL_FULL_FEEDBACK_DSW'
    codes=list(frozen.glob('*.py'))+[ROOT/'code/slice_strong_K1_v1.py',ROOT/'code/dispatch_strong_K1_training_v1.py']
    job=ROOT/'code/conditional_feedback_job_v1.py'
    def submit(tail,gpus,cpus,memory,priority,after,command):
        ident='b16_s203_full_pack_'+tail+'_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
        if receipt.exists():return ident
        cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
             '--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1800']
        for parent in after:cmd+=['--after',parent]
        for code in codes:cmd+=['--code',str(code)]
        task=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True));save(receipt,task);return ident
    real=submit('real16',16,160,512,143,[],['{python}','-u','-B',job,'pool','--library',library,'--scope','real16'])
    real_accept=submit('real16_accept',0,8,48,128,[real],['{python}','-u','-B',ROOT/'code/static_workflow_dispatch_v1.py','real16_accept','--library',library])
    parts=[]
    for shard in range(16):
        parts.append(submit(f'G_p{shard:02d}',16,160,512,148,[real_accept],
            ['{python}','-u','-B',job,'pool','--library',library,'--pool',str(shard),'--world','1024']))
    policy_gate=submit('official_gate',0,8,48,128,parts,
        ['{python}','-u','-B',ROOT/'code/check_conditional_policy_gate_v1.py','--library',library])
    merged=submit('merge',0,32,128,135,[policy_gate],['{python}','-u','-B',job,'merge','--library',library])
    sliced=submit('six_K1_sources',0,8,128,128,[merged],['{python}','-u','-B',ROOT/'code/slice_strong_K1_v1.py'])
    train=submit('submit_six_K1_train',0,8,48,128,[sliced],['{python}','-u','-B',ROOT/'code/dispatch_strong_K1_training_v1.py'])
    save(ROOT/'resources/S203_FULL_PACK_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_EXACT_PACKED_G_AND_SIX_K1_WORKFLOWS',group=GROUP,library=ref(library),
        DSW_gate=ref(gate),tasks=[real,real_accept,*parts,policy_gate,merged,sliced,train],
        only_feedback_collection_combined=True,ordinary_K1_models_trained_and_scored_separately=True,
        no_false_joint_K6_method=True))
    print('STRONG_K1_PACK_DSW_AND_FULL_FEEDBACK_PROMOTED',flush=True)


if __name__=='__main__':main()
