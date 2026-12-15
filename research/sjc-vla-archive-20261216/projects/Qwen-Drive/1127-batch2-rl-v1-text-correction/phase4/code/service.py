"""Use the certified phase-three inference and official v1 scoring against the campaign queue."""
import sys
from pathlib import Path
from state import DATA,STAGE,retry_io
from functools import lru_cache
import common
# The small, frozen baseline trace rows are reused by several candidate replays.
common.prediction=lru_cache(maxsize=1536)(common.prediction.__wrapped__)
import importlib.util
spec=importlib.util.spec_from_file_location('prior_worker',STAGE.parent/'phase3/code/worker.py')
prior_worker=importlib.util.module_from_spec(spec)
# phase2's module is named service; exclude this directory while the prior worker loads it.
spec.loader.exec_module(prior_worker)
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from batch_contract import exclusive,read,write
import time,traceback
def infer(p):return retry_io(prior_worker.inference,p)
def score(p):return retry_io(prior_worker.scoring,p)
def screen_infer(p):
    if (p/'visual-writer').exists():
        from visual_writer import draft as infer_batch
    elif (p/'native-author').exists():
        from native_author import draft as infer_batch
    elif (p/'native-tree').exists():
        from trie_screen import infer_batch
    else:
        from screen import infer_batch
    return retry_io(infer_batch,p,prior_worker.phase2.gpu)
def screen_score(p):
    from screen import score_batch
    return retry_io(score_batch,p,prior_worker.phase2.cpu)
def formal_order(markers,priority):
    buckets=[[],[]]
    for m in markers:
        stem=m.stem.split('-')
        hot=len(stem)>=3 and ('/'.join(stem[-2:])) in priority
        buckets[0 if hot else 1].append(m)
    urgent,normal=buckets;ordered=[]
    for i in range(max((len(urgent)+1)//2,len(normal))):
        ordered.extend(urgent[2*i:2*i+2]);ordered.extend(normal[i:i+1])
    return ordered
def main():
    ctx=mp.get_context('spawn')
    with exclusive(DATA/'service.lock'), ProcessPoolExecutor(4,mp_context=ctx) as gpu, ProcessPoolExecutor(3,mp_context=ctx) as cpu:
        active={}; pending=set();priority=set();last_priority_check=0.
        while True:
            # Screen streams use different filenames. Compare creation/update times for a fair queue.
            screens=[]
            for marker in (DATA/'screen-incoming').glob('*.json'):
                if marker in pending:continue
                try:screens.append((0 if 'calibrate' in marker.name else 1,marker.stat().st_mtime_ns,marker))
                except FileNotFoundError:continue
            screens=[m for _,_,m in sorted(screens)]
            if time.monotonic()-last_priority_check>8:
                last_priority_check=time.monotonic()
                try:priority=set(retry_io(read,DATA/'priority.json'))
                except FileNotFoundError:priority=set()
            formal=formal_order(sorted(m for m in (DATA/'incoming').glob('*.json') if m not in pending),priority)
            if (DATA/'rotate').exists():
                screens=[];formal=[]
            screen_active=sum(v[3] for v in active.values())
            # Admit both streams even when formal jobs have filled the backlog.
            screen_slots=7 if len(formal)<8 else 3
            for m in screens[:max(0,screen_slots-screen_active)]+formal:
                if len(active)>=28:break
                if m in pending:continue
                try:p=Path(read(m))
                except FileNotFoundError:continue
                proxy=m.parent.name=='screen-incoming'
                if (p/('screen-scores.json' if proxy else 'decision.json')).exists():m.unlink(missing_ok=True);continue
                if (p/'error.json').exists():continue
                ready=(p/('screen-actions.json' if proxy else 'inference.json')).exists()
                f=cpu.submit(screen_score if proxy else score,p) if ready else gpu.submit(screen_infer if proxy else infer,p)
                active[f]=(m,p,ready,proxy);pending.add(m)
            if not active:
                if (DATA/'stop').exists():break
                time.sleep(.5);continue
            done,_=wait(active,timeout=.5,return_when=FIRST_COMPLETED)
            for f in done:
                m,p,ready,proxy=active.pop(f)
                try:f.result()
                except Exception:
                    write(p/'error.json',{'error':traceback.format_exc()});pending.remove(m);print('error',p,flush=True)
                    continue
                if ready:
                    m.unlink(missing_ok=True);pending.remove(m);print(p,flush=True)
                else:active[cpu.submit(screen_score if proxy else score,p)]=(m,p,True,proxy)
if __name__=='__main__':main()
