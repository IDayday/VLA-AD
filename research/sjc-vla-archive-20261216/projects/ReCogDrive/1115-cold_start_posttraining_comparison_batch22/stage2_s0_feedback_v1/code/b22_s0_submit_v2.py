"""Stage-private public-pool submissions; no global scheduling or running-task changes."""
from b21_common_v1 import *
import subprocess


def submit(ident,args,deps=(),gpus=16,cpus=128,mem=512,priority=-60,exclusive=False,extra_files=()):
    assert ident.startswith('b22_s0_')
    out=ROOT/'resources/submissions'/(ident+'.json')
    if out.exists():return ident
    files=[p for folder in ['code','frozen/main_train_v1','frozen/feedback_v1'] for p in (ROOT/folder).iterdir() if p.is_file() and p.suffix=='.py']
    files += [ROOT/'frozen/main_runtime_v1.py',ROOT/'configs/RAW_BASE_V1.json']+list(map(Path,extra_files))
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b22_s0_v1',
        '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),
        '--cwd',str(ROOT),'--no-fill','--stall-seconds','1800',
        '--env','PYTHONDONTWRITEBYTECODE=1','--env','OPENBLAS_NUM_THREADS=1','--env','OMP_NUM_THREADS=1']
    if exclusive:cmd+=['--exclusive']
    for dep in deps:cmd+=['--after',dep]
    for p in files:cmd+=['--code',str(p)]
    value=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True))
    save(out,value);return ident


