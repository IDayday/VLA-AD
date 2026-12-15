"""Queue a route-only inference followed by both official scorers."""
from cohorts import TASK
import sys,subprocess
stage,m=sys.argv[1:]
root=TASK/'work/route'
prefix=f'navadapt1126-route-{stage}-{m}'
for phase in ('gpu','cpu'):
    code=['route_node.py','route.py','policy.py','adapter.py'] if phase=='gpu' else ['probe_score.py','evaluate.py']
    g=phase=='gpu'
    args=[TASK.parents[1]/'compute-pool/bin/pool','submit','--id',prefix+'-'+phase,'--group','navadapt1126','--priority','10',
          '--label','mode=production','--require-path','/usr/local/PPU_SDK','--gpus','16' if g else '0','--cpus','112' if g else '8',
          '--mem-gb','512' if g else '24',*[val for f in code for val in ['--code',str(TASK/'code'/f)]]]
    if g:
        args+=['--code',str(TASK/'run_policy.sh'),'--','{python}','-B',str(TASK/'code/route_node.py'),stage,m]
    else:
        args+=['--after',prefix+'-gpu','--','{python}','-B',str(TASK/'code/route_score.py'),stage,m]
    r=subprocess.run(args,text=True,capture_output=True)
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    (TASK/'work'/(prefix+'-'+phase+'-receipt.json')).write_text(r.stdout)
