"""Explicit immutable code closures; public queue only, no node binding."""
from b22_optsft_common_v1 import *
import subprocess

def submit(ident,args,deps=(),gpus=16,cpus=128,mem=512,priority=-35,files=(),requires=(),exclusive=False):
    assert ident.startswith('b22_optsft_')
    receipt=ROOT/'resources/submissions'/(ident+'.json')
    if receipt.exists():return ident
    command=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b22_optsft_v1',
        '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),
        '--cwd',str(ROOT),'--no-fill','--stall-seconds','1800',
        '--env','PYTHONDONTWRITEBYTECODE=1','--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1']
    if exclusive:command+=['--exclusive']
    for dep in deps:command+=['--after',dep]
    for path,status in requires:command+=['--require-status',str(path)+'='+status]
    for path in files:command+=['--code',str(path)]
    value=json.loads(subprocess.check_output(command+['--']+list(map(str,args)),text=True));save(receipt,value);return ident

def engineering():
    files=[ROOT/'code'/n for n in ['b22_optsft_common_v1.py','b22_optsft_model_v1.py','b22_optsft_engineering_gates_v1.py','b22_optsft_real16_compare_v1.py']]
    files += [PARENT/'code'/n for n in ['b22_common_v1.py','b22_model_v1.py','b22_model_v2.py','b22_original_v3.py','b22_schedule_v1.py']]
    files += [ROOT/'engineering/NUMERICAL_CAPS_BEFORE_QUALITY_V1.json',PARENT/'manifests/ORIGINAL_MODELS_V1.json']
    requires=[(ROOT/'engineering'/('DSW_TIMING_'+v+'_V1.json'),'PASS_DSW_INTERLEAVED_THROUGHPUT_ONLY_NOT_REAL16') for v in ['NAT','BAL']]
    ident=submit('b22_optsft_actual16_batch_organization_benchmark_v1',
        ['{python}','-u','-B',ROOT/'code/b22_optsft_real16_compare_v1.py','pool'],files=files,requires=requires)
    save(ROOT/'resources/ENGINEERING_GRAPH_V1.json',dict(time=stamp(),actual16=ident,waiting_for_DSW_NAT_and_BAL=True,
        engineering_only=True,no_TUNE_TEST_read=True,formal_training_not_yet_submitted=True))
    print('OPTSFT_ACTUAL16_ENGINEERING_QUEUED',ident,flush=True)

if __name__=='__main__':raise RuntimeError('Use the private stage3 controller; original engineering task already queued')
