"""Private DSW orchestration keeper; no cloud/worker/global-control changes."""
from pathlib import Path
import fcntl, json, os, runpy, time

ROOT=Path(__file__).resolve().parents[1]
lock=(ROOT/'resources/monitor/CONTROLLER_SERVICE.lock').open('a+')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
identity=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    controller=str(ROOT/'code/controller_v5.py'),started_epoch=time.time(),
    private_DSW_orchestration_only=True,scientific_jobs_still_public_queue=True)
(ROOT/'resources/monitor/SERVICE_IDENTITY.json').write_text(json.dumps(identity,indent=2)+'\n')
# Keep this lock descriptor in the same process while the original controller runs.
runpy.run_path(str(ROOT/'code/controller_v5.py'),run_name='__main__')
