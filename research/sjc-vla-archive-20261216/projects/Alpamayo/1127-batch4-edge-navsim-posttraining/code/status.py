"""Read the current run and last verified optimizer update for each assigned DLC node."""
from datetime import datetime,timezone
from pathlib import Path
import json
import errno
import time
task=Path(__file__).resolve().parents[1]
pool=task.parent.parent/'compute-pool/pools/main'
def read(path):
    for attempt in range(5):
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            return {}
        except OSError as error:
            if error.errno!=errno.ESTALE or attempt==4: raise
            time.sleep(.1)
def status():
    rows=[]
    for group,node in read(task/'configs/nodes.json').items():
        attempt=max((task/'records').glob(f'edge1127-b4-{group}-*'),key=lambda p:int(p.name.rsplit('-r',1)[-1])) if list((task/'records').glob(f'edge1127-b4-{group}-*')) else None
        if not attempt: continue
        ident=attempt.name
        output=task/'runs'/f"{group}-{ident.rsplit('-',1)[1]}"
        live=read(pool/'nodes'/f'{node}-master-0'/'LIVE.json')
        row=dict(group=group,job=node,task=ident,node_status=live.get('status'),node_tasks=[t['id'] for t in live.get('tasks',[])],
                 pool_result=read(pool/'results'/f'{ident}.json').get('status'),progress=read(output/'progress.json'))
        loss=output/'loss.jsonl'
        if loss.exists():
            with loss.open('rb') as f:
                f.seek(max(0,loss.stat().st_size-4096));lines=f.read().splitlines()
                if lines: row['last_training_log']=json.loads(lines[-1])
        probes=[p for p in sorted(output.glob('update-*.json')) if read(p).get('changed_probes')]
        if probes: row['verified_parameter_change']=read(probes[-1])
        rows.append(row)
    return dict(time_utc=datetime.now(timezone.utc).isoformat(),groups=rows)
if __name__=='__main__': print(json.dumps(status(),indent=2))
