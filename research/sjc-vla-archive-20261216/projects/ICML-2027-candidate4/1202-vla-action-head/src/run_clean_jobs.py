"""Use the CPU task allocation for six independent, fully bound scoring shards."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

root = Path('results/clean-scores');root.mkdir(parents=True,exist_ok=True)
source='manifests/score-clean-4096-512'

def run(item):
    protocol,split,shard=item
    log=root/f'{protocol}-{split}-{shard}.log'
    with log.open('w') as handle:
        subprocess.run(['bash','src/score_clean_run.sh',protocol,split,shard,source,str(root),'10'],stdout=handle,stderr=subprocess.STDOUT,check=True)
    print('Completed',protocol,split,shard,flush=True)

if __name__=='__main__':
    specs=[(p,s,i) for p in ['v1','v2'] for s,i in [('TRAIN','00'),('TRAIN','01'),('TUNE','00')]]
    with ThreadPoolExecutor(max_workers=6) as executor:list(executor.map(run,specs))
    subprocess.run([sys.executable,'-B','src/score_clean_check.py','--input',source,'--scores',str(root),'--output','results/clean-labels'],check=True)
