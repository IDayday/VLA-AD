"""Queue the frozen wide-camera NAVTEST evaluation after paired acceptance."""
import subprocess
from cohorts import TASK
from pathlib import Path
import json
root=TASK/'work/full'
variant='wide'
for i in (1,2):
    gate=json.loads((TASK/'work/holdout/edge-single'/f'wide-v{i}.json').read_text())
    assert gate['endpoints']==96 and gate['ci'][0]>0 and gate['seeds']==[20261121,20261122,20261123]
    assert json.loads((TASK/'work/full-smoke'/f'accepted-{i}.json').read_text())['status']=='accepted'
def submit(name,gpu,cores,mem,priority,needs,args):
    out=root/(name+'.json')
    if out.exists():return
    code=TASK/'code'
    sources=[code/f for f in ['policy.py','adapter.py','vision.py','cohorts.py','resample.py','full.py']]+[TASK/'run_policy.sh']
    command=[TASK.parents[1]/'compute-pool/bin/pool','submit','--id',name,'--group','navadapt1126-full','--priority',str(priority),
             '--label','mode=production','--require-path','/usr/local/PPU_SDK','--gpus',str(gpu),'--cpus',str(cores),'--mem-gb',str(mem),
             *[v for n in needs for v in ['--after',n]],*[v for f in sources for v in ['--code',str(f)]],'--','{python}','-B',str(code/'full.py'),*args]
    result=subprocess.run(command,text=True,capture_output=True)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    out.write_text(result.stdout)
scores=[]
for j in range(12):
    base=f'navadapt1126-wide-full-{j:02}'
    submit(base+'-infer',16,112,512,14,[],['infer',variant,str(j)])
    submit(base+'-score',0,24,96,13,[base+'-infer'],['score',variant,str(j)])
    scores.append(base+'-score')
for v in (1,2):
    submit(f'navadapt1126-wide-full-final-v{v}',0,8,64,13,scores,['aggregate',variant,'--version',str(v)])
