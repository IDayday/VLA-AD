"""Submit terminally checkable scoring tasks for a frozen cohort."""
import subprocess,json,sys
from checkpoint import TASK,checked,digest,read,save,verify
name='v008-original-residual';verify(name);stage=sys.argv[1];rec=TASK/'records'/name/stage
if stage not in ('confirm768','fulltest'):raise ValueError(stage)
if stage=='fulltest' and not (rec/'FREEZE.json').is_file():raise ValueError('Full TEST requires a frozen selection record')
manifest=read(rec/'inputs/MANIFEST.json')
files=[TASK/'code/replay_eval_r2.py',TASK/'code/checkpoint.py',checked(name)/'CHECKPOINT.json',rec/'inputs/MANIFEST.json']
base=f'edge85-{name}-{stage}-r2'
def submit(id,argv,deps,n):
    path=rec/(id+'.json')
    if path.exists():
        assert read(path)['id']==id
        return
    cmd=[TASK.parents[1]/'compute-pool/bin/pool','submit','--group','edge85-confirm','--id',id,'--priority','9','--gpus','0','--cpus',str(n),'--mem-gb','48','--label','mode=production',
      '--require-status',str(TASK/'records'/name/'smoke.json')+'=accepted',*[v for dep in deps for v in ['--after',dep]],
      *[v for f in files for v in ['--code',str(f)]],'--','{python}','-B',str(TASK/'code/replay_eval_r2.py'),*argv]
    r=subprocess.run(cmd,capture_output=True,text=True)
    if r.returncode:raise RuntimeError(r.stderr+r.stdout)
    save(path,json.loads(r.stdout))
ids=[]
for part in range(len(manifest['parts'])):
    id=f'{base}-p{part:02}';submit(id,['score',stage,str(part)],[],16);ids.append(id)
for v in (1,2):submit(f'{base}-final-v{v}',['aggregate',stage,'--version',str(v)],ids,8)
