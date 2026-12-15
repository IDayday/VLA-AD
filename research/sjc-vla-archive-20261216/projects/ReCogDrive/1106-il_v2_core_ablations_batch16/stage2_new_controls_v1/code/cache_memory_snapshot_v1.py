"""Read-only own-node cgroup memory evidence; no process or environment changes."""
from pathlib import Path
import os,json,datetime

root=Path(__file__).resolve().parents[1]/'resources/cache_worker_recovery_v2/node_memory'
root.mkdir(parents=True,exist_ok=True)
node=os.environ.get('HOSTNAME','unknown')
values={}
for name in ['memory.events','memory.current','memory.max','memory.peak','memory/memory.oom_control',
             'memory/memory.limit_in_bytes','memory/memory.usage_in_bytes','memory/memory.failcnt']:
    p=Path('/sys/fs/cgroup')/name
    if p.exists():values[name]=p.read_text().strip()
mem={}
for line in Path('/proc/meminfo').read_text().splitlines():
    key,value=line.split(':',1)
    if key in ['MemTotal','MemAvailable','SwapTotal','SwapFree']:mem[key]=value.strip()
d=dict(status='READONLY_NODE_CGROUP_MEMORY_SNAPSHOT',node=node,
    time=datetime.datetime.now(datetime.timezone.utc).isoformat(),cgroup=values,meminfo=mem,
    no_process_or_environment_changes=True)
(root/(node+'.json')).write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps(d),flush=True)
