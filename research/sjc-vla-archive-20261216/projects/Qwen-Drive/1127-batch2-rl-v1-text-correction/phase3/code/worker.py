"""Single DSW PPU with four persistent inferencers and separate CPU scoring."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
import os,time,traceback
from criteria import *
from batch_contract import exclusive
sys.path.insert(0,str(ROOT.parent/'phase2/code'))
import service as phase2

def inference(p):
    return phase2.infer(p/'request.json',load_case=case)

def scoring(p):
    import numpy as np
    t=p.parent.name;c=case(t);pred=read(p/'inference.json')['runs']
    engine=phase2.cpu()
    evidence=read(WORK3/'evidence'/t/'ready.json')
    metrics={};brief={};details={}
    for s in SEEDS:
        k=str(s);r=engine(c,pred[k]['submitted_trajectory']);metrics[k]=r['metrics']
        b=evidence['trajectories'][k]
        def lengths(row):
            xy=np.array(row['simulated_poses'])[:,:2]
            return np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        first=min([v for v in b['simulated_events'].values() if v is not None] or [4.])
        idx=max(0,round(first*10)-1)
        delta=(np.array(r['simulated_poses'])-np.array(b['simulated_poses']))[idx]
        a=lengths(b);y=lengths(r)
        brief[k]={'base':c['scores'][k],'metrics':metrics[k],'event':r['simulated_events'],
                  'pre_event_s':idx/10,'pre_event_distance_delta_m':float(y[idx]-a[idx]),
                  'pre_event_xy_delta_m':delta[:2].tolist(),'distance4_m':float(y[-1]),'distance4_delta_m':float(y[-1]-a[-1])}
        details[k]=r
    decision=evaluate(metrics,c['scores'])
    write(p/'scoring.json',details)
    write(p/'decision.json',{**decision,'feedback':brief,'style':style(original(c),pred[str(MAIN_SEED)])})
    return p

def serve():
    ctx=mp.get_context('spawn')
    with exclusive(WORK3/'service.lock'), ProcessPoolExecutor(4,mp_context=ctx) as gpu, ProcessPoolExecutor(3,mp_context=ctx) as cpu:
        futures={};active=set()
        while True:
            for marker in sorted((WORK3/'incoming').glob('*.json'),key=lambda f:f.name):
                if len(futures)>=28:break
                if marker in active:continue
                p=Path(read(marker))
                if (p/'decision.json').is_file():marker.unlink(missing_ok=True);continue
                if (p/'error.json').is_file():continue
                ready=(p/'inference.json').exists()
                fut=(cpu.submit(scoring,p) if ready else gpu.submit(inference,p))
                futures[fut]=(marker,p,ready);active.add(marker)
            if not futures:
                if (WORK3/'stop').is_file():break
                time.sleep(1);continue
            finished,_=wait(futures,timeout=1,return_when=FIRST_COMPLETED)
            for f in finished:
                marker,p,ready=futures.pop(f)
                try:f.result()
                except Exception:
                    active.discard(marker);write(p/'error.json',{'error':traceback.format_exc()});print(p,'error',flush=True)
                else:
                    if not ready:
                        futures[cpu.submit(scoring,p)]=(marker,p,True)
                    else:
                        marker.unlink(missing_ok=True);active.remove(marker);print(p,flush=True)
if __name__=='__main__':serve()
