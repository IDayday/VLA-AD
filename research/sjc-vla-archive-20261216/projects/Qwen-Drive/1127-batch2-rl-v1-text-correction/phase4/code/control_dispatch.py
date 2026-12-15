"""Dispatch each reviewed control text once, with per-text receipts and bounded submission concurrency."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from state import DATA,read,write,submit,exclusive,retry_io
from screen_search import acceptance_state,key,fixed

def dispatch(o):
    p,t,txt,spec,g=o
    dst=DATA/'control-proposals'/t/f'{key(txt)}.json'
    if not dst.exists():
        write(dst,dict(token=t,text=txt,parent=g['parent'],method='time_specific_control',
                       strategy=spec.get('relative_change') or '按经验证的时机和方向控制，保留当前场景要求。',
                       evidence=spec['evidence'],offline_test=str(DATA/'control-tests'/f'{t}.json')))
    try:job=submit(t,dst)
    except ValueError as e:
        if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
        job=str(e)
    write(p,{'job':job,'source':str(dst)})
    return p

def main():
    with ThreadPoolExecutor(4) as workers:
        while not (DATA/'target-reached').exists() and not (DATA/'end-control-dispatch').exists():
            queue=len(list((DATA/'incoming').glob('*.json')))
            if queue>=150:time.sleep(10);continue
            done,_=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
            todo=[]
            for f in (DATA/'control-language').glob('*.json'):
                t=f.stem
                if t in done:continue
                spec=read(f);texts=spec.get('texts') or []
                guide=DATA/'control-tests'/f.name
                if not texts or not spec.get('evidence') or not guide.exists():continue
                g=fixed(guide)
                if not g.get('repair'):continue
                for i,txt in enumerate(texts):
                    if not isinstance(txt,str) or not txt.strip() or txt!=txt.strip():continue
                    receipt=DATA/'control-dispatched'/t/f'{key(txt)}.json'
                    if not receipt.exists():todo.append((i,g['repair']['average_xy_m'],(receipt,t,txt,spec,g)))
            tasks=[a[-1] for a in sorted(todo,key=lambda v:v[:2])[:min(150-queue,65)]]
            list(workers.map(lambda a:retry_io(dispatch,a),tasks))
            print('submitted_or_reused',len(tasks),'snapshot_unsent',len(todo),'preexisting_queue',queue,flush=True)
            time.sleep(6 if tasks else 35)
if __name__=='__main__':
    with exclusive(DATA/'control-dispatch.lock',wait=True):main()
