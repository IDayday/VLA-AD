import subprocess
from cohorts import TASK
for phase in ['gpu','cpu']:
    gpu=phase=='gpu'
    name='navadapt1126-dense-confirm-1.5'
    code=TASK/'code'
    run=[code/'probe_node.py','infer','frequency','confirm','1.5'] if gpu else [code/'confirm_score.py']
    files=['probe.sh','probe.py','resample.py','adapter.py'] if gpu else ['evaluate.py','probe_score.py']
    args=[TASK.parents[1]/'compute-pool/bin/pool','submit','--id',name+'-'+phase,'--group','navadapt1126',
          '--priority','11','--label','mode=production','--require-path','/usr/local/PPU_SDK','--gpus','16' if gpu else '0',
          '--cpus','112' if gpu else '8','--mem-gb','512' if gpu else '24',*[val for f in files for val in ['--code',str(code/f)]],
          *([] if gpu else ['--after',name+'-gpu']),'--','{python}','-B',*run]
    r=subprocess.run(args,capture_output=True,text=True)
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    (TASK/'work'/(name+'-'+phase+'-receipt.json')).write_text(r.stdout)
