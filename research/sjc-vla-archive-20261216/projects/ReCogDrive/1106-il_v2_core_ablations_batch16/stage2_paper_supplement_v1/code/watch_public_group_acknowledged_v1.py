"""Use the public monitor, retaining acknowledged failures without alert loops.

Only exact task IDs in a task-local audit may be excluded. Node health and
every new failure remain visible. Nothing in the public queue is modified.
"""
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool
from poollib.monitor import snapshot

def main(group,audit):
    audit=Path(audit)
    pool=Pool('/mnt/workspace/compute-pool/pools/main')
    while True:
        ack=json.loads(audit.read_text());ignored=set(ack['acknowledged_task_ids'])
        state=snapshot(pool,group)
        state['alerts']=[row for row in state['alerts'] if row['subject'] not in ignored]
        active=[row for row in state['tasks'] if row['id'] not in ignored]
        state['all_complete']=bool(active) and all(row['status']=='COMPLETE' for row in active)
        if state['alerts'] or state['all_complete']:
            summary=dict(event='ATTENTION_REQUIRED' if state['alerts'] else 'GROUP_COMPLETE',
                time=state['time'],group=group,alerts=state['alerts'],
                acknowledged_failure_audit=str(audit),acknowledged_task_ids=sorted(ignored),
                active_tasks=[{k:row[k] for k in ['id','status','progress','reasons'] if k in row}
                              for row in active if row['status']!='COMPLETE'],
                nodes=[dict(node=row['node'],status=row['status'],
                       tasks=[task['id'] for task in row.get('tasks',[])]) for row in state['nodes']],
                all_complete=state['all_complete'])
            print(json.dumps(summary,ensure_ascii=False),flush=True)
            return 2 if state['alerts'] else 0
        time.sleep(60)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--audit',required=True)
    a=p.parse_args();raise SystemExit(main(a.group,a.audit))
