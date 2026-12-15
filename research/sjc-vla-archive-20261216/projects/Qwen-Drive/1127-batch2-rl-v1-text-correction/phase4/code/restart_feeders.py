"""Restart only this campaign's submission workers after an atomic queue or policy change."""
import fcntl
from contextlib import ExitStack
from pathlib import Path
import os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
W=ROOT/'work'
def main():
    campaign=ROOT.parent;project=campaign.parent
    jobs=[('card-search','card_search.py',['--watch']),('screen-search','screen_search.py',[]),('sequence-search','sequence_search.py',[]),
          ('refine-search','refine_search.py',[]),('compact','compact.py',[]),('boundary-search','boundary_search.py',[])]
    (W/'stop-card-search').touch();(W/'stop-screen-search').touch()
    with ExitStack() as all_locks:
        for name,_,_ in jobs:
            fd=all_locks.enter_context((W/f'{name}.lock').open('a'));fcntl.flock(fd.fileno(),fcntl.LOCK_EX)
        (W/'stop-card-search').unlink(missing_ok=True);(W/'stop-screen-search').unlink(missing_ok=True)
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','QWEN_DRIVE_RUN_CACHE':str(campaign/'phase3/work/runtime')}
    procs=[]
    for name,script,args in jobs:
        log=W/f'{name}.log'
        prefix=[str(project/'1125-qwen_drive_integration/code/run_model.sh')] if name=='boundary-search' else [sys.executable,'-B']
        procs.append((name,subprocess.Popen(prefix+[str(ROOT/'code/guard.py'),str(ROOT/'code'/script),str(log),*args],cwd=ROOT,env=env)))
    while procs:
        for name,ch in list(procs):
            if ch.poll() is not None:
                print(name,ch.returncode,flush=True);procs.remove((name,ch))
        time.sleep(4)
if __name__=='__main__':main()
