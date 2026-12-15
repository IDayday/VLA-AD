from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

root='runtime/vision_swap_formal'
def run(proto):
    with Path(f'logs/vision-swap-formal-{proto}.log').open('w') as f:
        subprocess.run([sys.executable,'-B','-u','src/vision_swap_score.py','--root',root,'--protocol',proto,'--workers','24','--verify-per-scene','3'],stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(run,['v1','v2']))
    subprocess.run([sys.executable,'-B','src/vision_swap_summary.py','--root',root],check=True)
