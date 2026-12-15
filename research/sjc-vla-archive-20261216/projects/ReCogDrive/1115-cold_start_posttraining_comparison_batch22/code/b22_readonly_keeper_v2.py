"""Private DSW read-only monitor lifetime, independent of tool terminal lifetime."""
from pathlib import Path
import argparse, fcntl, json, os, runpy, time, traceback

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('kind',choices=['content','utilization'])
a = parser.parse_args()
entry = ROOT/'code'/('b22_phase_content_wait_v2.py' if a.kind == 'content' else 'b22_node_utilization_wait_v2.py')
state = ROOT/'resources/readonly_services_v1'/a.kind
state.mkdir(parents=True,exist_ok=True)
lock = (state/'LOCK').open('a+')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
(state/'SERVICE_IDENTITY.json').write_text(json.dumps(dict(pid=os.getpid(),
    start_ticks=Path('/proc/self/stat').read_text().split()[21],
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    started_epoch=time.time(),entry=str(entry),same_process_runpy=True,
    no_GPU_work_no_scientific_restarts_no_public_mutations=True),indent=2)+'\n')
try:
    runpy.run_path(str(entry),run_name='__main__')
except BaseException:
    (state/'ATTENTION.json').write_text(json.dumps(dict(time=time.time(),traceback=traceback.format_exc()),indent=2)+'\n')
    raise
