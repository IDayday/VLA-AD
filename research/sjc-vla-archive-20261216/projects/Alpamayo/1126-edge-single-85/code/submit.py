"""Register immutable task definitions, scripts, and the required DSW receipt."""
import argparse
import subprocess
from checkpoint import TASK,checked,verify,save,read,digest
p=argparse.ArgumentParser()
p.add_argument('version');p.add_argument('cohort');p.add_argument('--seeds',nargs='+',type=int,default=[20261121])
a=p.parse_args()
verify(a.version)
folder=checked(a.version)
out=TASK/'records'/a.version/a.cohort
out.mkdir(parents=True,exist_ok=True)
base=f'edge85-{a.version}-{a.cohort}'
sources=[TASK/'code/checkpoint.py',TASK/'code/dev_run.py',folder/'CHECKPOINT.json']
for phase in ('infer','score'):
    name=base+'-'+phase
    receipt=out/(name+'.json')
    if receipt.exists():
        if read(receipt)['id']!=name:raise ValueError(receipt)
        continue
    gpu=phase=='infer'
    deps=['--require-status',str(TASK/'records'/a.version/'smoke.json')+'=accepted'] if gpu else ['--after',base+'-infer']
    command=[TASK.parents[1]/'compute-pool/bin/pool','submit','--group','edge85','--id',name,
             '--priority','10','--require-path','/tmp/alpamayo-edge85-assigned-20261126','--label','mode=production','--require-path','/usr/local/PPU_SDK',
             '--require-path',str(TASK.parent/'public/models/Alpamayo2-Edge/config.json'),
             '--gpus','16' if gpu else '0','--cpus','112' if gpu else '8','--mem-gb','512' if gpu else '32',*deps,
             *[s for f in sources for s in ['--code',str(f)]],'--','{python}','-B',TASK/'code/dev_run.py',phase,a.version,a.cohort,'--seeds',*map(str,a.seeds)]
    result=subprocess.run(command,text=True,capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr+result.stdout)
    import json
    save(receipt,json.loads(result.stdout))
