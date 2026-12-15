from datetime import datetime,timezone
import subprocess
import sys
import time
from checkpoint import TASK,read,save
from final_round2 import select
LOOP=TASK/'work/round2-final-live.json'
def status(stage,**other):save(LOOP,dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),**other))
def main():
    rule=read(TASK/'records/round2-cohorts/SELECTION.json')
    while True:
        ready=[v for v in rule['candidates'] if (TASK/'records'/v/'selection.json').is_file()]
        status('waiting_for_development_selection',completed=ready)
        if ready==rule['candidates']:break
        time.sleep(45)
    name,out=select()
    subprocess.run([sys.executable,'-B',TASK/'code/final_round2.py'],check=True)
    while not all((out/f'v{v}.json').exists() for v in (1,2)):
        status('fulltest',policy=name);time.sleep(45)
    subprocess.run([sys.executable,'-B',TASK/'code/final_comparison.py',name],check=True)
    while not (out/'direct16.json').exists():
        status('fresh_16_card_parity',policy=name);time.sleep(45)
    status('science_receipts_ready',policy=name,above85=read(out/'comparison.json')['both_scores_above_85'])
if __name__=='__main__':
    try:main()
    except Exception as e:status('needs_investigation',error=repr(e));raise
