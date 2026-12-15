"""Track this project's authorized scientific-task reservations separately from cloud occupancy."""
from datetime import datetime, timezone
import json
from pathlib import Path
import argparse


POOL = Path('/mnt/workspace/compute-pool/pools/main')
ALLOWED = {'dlc73kxsbupkbrtb','dlch36bkb1sl1c3u'}


def load(path):
    return json.loads(path.read_text())


def stamp(s):
    return datetime.fromisoformat(s).timestamp()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();records=[]
    for file in sorted((POOL/'tasks').glob('c4-1202-*.json')):
        task=load(file)
        if task['group']!='c4-vla1202':continue
        key=task['id'];started=POOL/'claims'/key/'STARTED.json';finished=POOL/'results'/(key+'.json')
        row=dict(task=key,declared=task['resources'],submitted=task['submitted'],state='queued')
        if started.is_file():
            begin=load(started);owner=load(started.with_name('OWNER.json'));node=owner['node'];jid=node.removesuffix('-master-0')
            if jid not in ALLOWED:raise ValueError('A study task was assigned to an unapproved node')
            row.update(started=begin['time'],node=jid,state='running')
        if finished.is_file():
            end=load(finished);row.update(finished=end['time'],state=end['status'])
            if 'started' in row:
                hours=(stamp(row['finished'])-stamp(row['started']))/3600
                row.update(reservation_gpu_h=hours*task['resources']['gpus'],reservation_cpu_core_h=hours*task['resources']['cpus'])
        records.append(row)
    result=dict(as_of=datetime.now(timezone.utc).isoformat(),reservation_gpu_h=sum(r.get('reservation_gpu_h',0) for r in records),reservation_cpu_core_h=sum(r.get('reservation_cpu_core_h',0) for r in records),scope='Completed project-specific allocations. Excludes DSW, prebinding, idle fill, queued and in-flight time, and historical production of reused assets.',tasks=records)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(len(records),round(result['reservation_gpu_h'],2),round(result['reservation_cpu_core_h'],1))


if __name__=='__main__':main()
