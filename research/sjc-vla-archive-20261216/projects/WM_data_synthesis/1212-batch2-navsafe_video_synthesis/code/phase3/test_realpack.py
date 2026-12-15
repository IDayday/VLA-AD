"""Exercise the grouped nCoC index path on real and revised examples without rendering."""
from common import *
from realcache import write_index
from collections import defaultdict
import subprocess
p=ROOT/'test-grouped'
choices={};revised={}
for f in sorted((ROOT/'drivers/shards').glob('*.json')):
    for row in read(f)['ok']:
        k=row['event']['kind'];src=row['stage3_source']
        if row['stage3_source']=='relabel' and row['selected']['end_mps']<.5 and row['final_speed']>1.:continue
        if src=='real':choices.setdefault(k,row)
        else:revised.setdefault(k,row)
    if len(choices)>=21 and len(revised)>=5:break
selection=[*choices.values(),*list(revised.values())[:5]]
records=write_index(selection,p/'index')
if len(records)!=len(selection):raise ValueError('Exposure mismatch')
print('ASSEMBLED',len(selection),Counter(r['stage3_source'] for r in selection),flush=True)
subprocess.run(['bash','code/run.sh','verify_index',str(p/'index'),str(p/'loader.json'),'--workers','1'],cwd=TASK,check=True)
