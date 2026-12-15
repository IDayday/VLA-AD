from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

def audit(source):
    root=f'runtime/witness_audit-formal-{source}'
    with Path(f'logs/witness-audit-{source}.log').open('w') as f:
        for command in [ ['prepare','--source',source,'--config','config/witness-audit.json','--output',root], ['evaluate','--input',root,'--output','records/witness-audit-formal-'+source] ]:
            subprocess.run([sys.executable,'-u','-B','src/witness_audit.py',*command],stdout=f,stderr=subprocess.STDOUT,check=True)
    print(source,flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(audit,['clean','public']))
