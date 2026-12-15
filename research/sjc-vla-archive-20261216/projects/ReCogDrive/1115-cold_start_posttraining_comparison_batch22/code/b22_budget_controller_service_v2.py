"""Task-private DSW keeper for the independent budget delivery lane."""
from pathlib import Path
import fcntl,json,os,runpy,time
ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/'resources/budget_controller_service_v2'
STATE.mkdir(parents=True,exist_ok=True)
lock = (STATE/'LOCK').open('a+')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
entry = ROOT/'code/b22_budget_controller_v2.py'
(STATE/'SERVICE_IDENTITY.json').write_text(json.dumps(dict(pid=os.getpid(),
    start_ticks=Path('/proc/self/stat').read_text().split()[21],
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    started_epoch=time.time(),entry=str(entry),same_process_runpy=True,
    no_GPU_work_no_scientific_restarts=True),indent=2)+'\n')
runpy.run_path(str(entry),run_name='__main__')
