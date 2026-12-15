"""Read only processes in one verified owned cache task's process group."""
from pathlib import Path
import argparse,os,json,time,datetime,shutil

p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args()
assert a.task.startswith('b16_') and 'metric_cache' in a.task
q=Path('/mnt/workspace/compute-pool/pools/main');started=json.loads((q/'claims'/a.task/'STARTED.json').read_text())
assert started['owner']['node']==os.environ['HOSTNAME'];group=started['pgid']
def sample():
    rows=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():continue
        try:
            fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
            if int(fields[2])!=group:continue
            rows.append(dict(pid=int(proc.name),state=fields[0],parent=int(fields[1]),group=int(fields[2]),
                user_ticks=int(fields[11]),system_ticks=int(fields[12]),threads=int(fields[17]),rss_pages=int(fields[21]),
                wait_channel=(proc/'wchan').read_text().strip(),command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()[:200]))
        except (OSError,ValueError):continue
    return rows
first=sample();time.sleep(2);second=sample()
root=Path(__file__).resolve().parents[1]/'resources/cache_worker_recovery_v3'
d=dict(status='READONLY_VERIFIED_CACHE_TASK_PROCESS_GROUP',task=a.task,node=os.environ['HOSTNAME'],
    time=datetime.datetime.now(datetime.timezone.utc).isoformat(),first=first,second=second,
    available_debuggers={v:shutil.which(v) for v in ['gdb','py-spy']},no_process_signals_sent=True)
path=root/(a.task+'_PROCESS_SNAPSHOT_V1.json');path.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)
