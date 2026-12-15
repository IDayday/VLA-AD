"""Submit supplemental probes without modifying frozen first-round jobs."""
import subprocess,sys
from cohorts import TASK
phase,stage,model=sys.argv[1:]
base=f'navadapt1126-{phase}-{stage}-{model}'
node=TASK/'code/probe_node.py'
for mode,gpus,cpus,mem in [('infer',16,112,512),('score',0,8,24)]:
    code=['probe.sh','probe.py','resample.py','adapter.py','cohorts.py'] if gpus else ['evaluate.py','probe_score.py','cohorts.py']
    extra=[] if gpus else ['--after',base+'-infer']
    command=[TASK.parents[1]/'compute-pool/bin/pool','submit','--group','navadapt1126','--id',base+'-'+mode,
             '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority','10','--label','mode=production',
             '--require-path','/usr/local/PPU_SDK','--require-path',str(TASK.parent/'public/envs/alpamayo-drivers-ppu22/bin/python'),
             *extra,*[v for f in code for v in ['--code',str(TASK/'code'/f)]],'--','{python}','-B',str(node),mode,phase,stage,model]
    if phase=='navigation' and mode=='infer':
        at=command.index('--')
        command[at:at+1]=['--code',str(TASK/'code/cfg_compat.sh'),'--code',str(TASK/'work/navigation/alpamayo1_5.py'),
                          '--','bash',str(TASK/'code/cfg_compat.sh')]
    r=subprocess.run(command,capture_output=True,text=True)
    if r.returncode: raise RuntimeError(r.stdout+r.stderr)
    (TASK/'work'/(base+'-'+mode+'-receipt.json')).write_text(r.stdout)
