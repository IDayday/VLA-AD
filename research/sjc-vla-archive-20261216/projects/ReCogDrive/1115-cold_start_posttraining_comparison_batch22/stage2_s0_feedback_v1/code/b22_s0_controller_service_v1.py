"""Detached DSW observer lifetime; public tasks remain in the shared pool."""
from pathlib import Path
import fcntl,json,os,runpy,time
ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'resources/controller_service_v1';STATE.mkdir(parents=True,exist_ok=True)
lock=(STATE/'LOCK').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
entry=ROOT/'code/b22_s0_controller_v1.py'
(STATE/'IDENTITY.json').write_text(json.dumps(dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),started_epoch=time.time(),entry=str(entry)),indent=2)+'\n')
runpy.run_path(str(entry),run_name='__main__')
