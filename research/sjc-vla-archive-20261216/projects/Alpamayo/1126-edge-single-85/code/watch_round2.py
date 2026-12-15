"""Release the second session-disjoint cohort only after the parent comparison passes."""
from datetime import datetime,timezone
import subprocess
import sys
import time
from checkpoint import TASK,read,save
from round2_pair import compare,PARENT
CANDIDATE='v009-original-large'
POOL=TASK.parents[1]/'compute-pool/pools/main'
def main():
    for stage in ('dev2048','confirm3072'):
        if stage=='confirm3072':
            for name in (PARENT,CANDIDATE):
                subprocess.run([sys.executable,'-B',TASK/'code/submit_round2.py',name,stage],check=True)
        folders=[TASK/'records'/name/stage for name in (PARENT,CANDIDATE)]
        while not all((f/f'v{v}.json').exists() for f in folders for v in (1,2)):
            statuses={}
            for f in folders:
                for p in f.glob('edge85*.json'):
                    r=POOL/'results'/p.name;s=POOL/'claims'/p.stem/'STARTED.json'
                    statuses[p.stem]=read(r)['status'] if r.exists() else ('running' if s.exists() else 'waiting')
                    if statuses[p.stem] not in ('running','waiting','COMPLETE'):raise RuntimeError(str(statuses))
            save(TASK/'work/v009-live.json',dict(stage=stage,time=datetime.now(timezone.utc).isoformat(),status=statuses))
            time.sleep(30)
        result=compare(CANDIDATE,stage)
        if min(x['delta'] for x in result.values())<=0:
            save(TASK/'records'/CANDIDATE/'selection.json',dict(status='held',reason='A paired development mean did not improve.',stage=stage,result=result));return
    scores=[read(TASK/'records'/CANDIDATE/stage/'PARENT_COMPARISON.json') for stage in ('dev2048','confirm3072')]
    good=all(q['delta']>=1.5 for s in scores for q in s['results'].values())
    save(TASK/'records'/CANDIDATE/'selection.json',dict(status='eligible' if good else 'held',
         reason='1.5-point minimum improvement over v008 on each protocol and both training-side cohorts.',evidence=scores))
if __name__=='__main__':main()
