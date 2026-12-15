"""Submit the frozen inference and both scoring versions to the shared queue."""
import argparse,json,subprocess
from pathlib import Path
task=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('stage',choices=['dev','holdout'])
p.add_argument('model',choices=['edge-single','1.5'])
p.add_argument('variants',nargs='+')
a=p.parse_args()
project=task.parent
queue=project.parent/'compute-pool/bin/pool'
base=f'navadapt1126-{a.stage}-{a.model}'
shared=['--group','navadapt1126','--label','mode=production','--require-path',str(project/'public/envs/alpamayo-drivers-ppu22/bin/python'),'--require-path','/usr/local/PPU_SDK','--priority','10']
args=[a.stage,a.model,*a.variants]
for phase in ('gpu','cpu'):
    if phase=='gpu':
        res=['--gpus','16','--cpus','112','--mem-gb','512']
        codes=['run_node.py','adapter.py','vision.py','predict.py','predict.sh']
    else:
        res=['--gpus','0','--cpus','8','--mem-gb','24','--after',base+'-gpu']
        codes=['score_node.py','evaluate.py']
    codeargs=[item for name in codes for item in ['--code',str(task/'code'/name)]]
    command=[str(queue),'submit','--id',base+'-'+phase,*shared,*res,*codeargs,'--','{python}','-B',str(task/'code'/codes[0]),*args]
    result=subprocess.run(command,capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    (task/'work'/f'{base}-{phase}-receipt.json').write_text(result.stdout)
