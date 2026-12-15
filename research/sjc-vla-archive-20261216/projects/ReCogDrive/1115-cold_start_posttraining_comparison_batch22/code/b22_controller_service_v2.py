"""Task-private detached DSW orchestration, following accepted Batch16 keeper.

No GPU work and no auto-retry of scientific failures. Explicit SIGTERM still
stops this service; public DLC workers and scientific processes remain separate.
"""
from pathlib import Path
import fcntl,json,os,runpy,time
ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'resources/controller_service_v2';STATE.mkdir(parents=True,exist_ok=True)
lock=(STATE/'LOCK').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
identity=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),controller=str(ROOT/'code/b22_controller_v14.py'),
    started_epoch=time.time(),private_DSW_orchestration_only=True,scientific_jobs_still_public_queue=True,
    no_automatic_scientific_task_retry=True,same_process_runpy=True)
(STATE/'SERVICE_IDENTITY.json').write_text(json.dumps(identity,indent=2)+'\n')
runpy.run_path(str(ROOT/'code/b22_controller_v14.py'),run_name='__main__')
