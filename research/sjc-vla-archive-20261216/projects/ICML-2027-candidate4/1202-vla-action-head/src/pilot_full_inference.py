from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

commands=[['src/infer_policies.py','--corpus','runtime/corpus-full','--split','TUNE','--models','manifests/pilot-models.json','--out','runs/pilot-full-tune','--devices','16'],['src/vision_swap.py','--out','runtime/vision_swap_formal','--device','cuda:0']]

def run(item):
    i,cmd=item
    with Path(f'logs/pilot-full-inference-{i}.log').open('w') as f:subprocess.run([sys.executable,'-u','-B',*cmd],check=True,stdout=f,stderr=subprocess.STDOUT)

if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(run,enumerate(commands)))
