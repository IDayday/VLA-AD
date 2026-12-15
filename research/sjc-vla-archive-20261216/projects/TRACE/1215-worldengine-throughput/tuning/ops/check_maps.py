"""Fresh map-server cold start and independent, paired scoring of real plans."""
import os,sys,json,pickle,zipfile,time
from pathlib import Path
import cpu_pool
import score_stream
from verify import scores
from concurrent.futures import wait
T=Path(__file__).resolve().parents[2]
def main():
    v=int(sys.argv[1])
    t=time.monotonic()
    base=T/'runs/we1215-mine16-02/mine/00-lanes4' if v==2 else T/'runs/we1215-modelmix-02/ga1/00-lanes3'
    cfg=json.loads((Path(os.environ['WORLDENGINE_ROOT'])/'manifests/navtrain-configs.json').read_bytes())
    docs=sorted(base.glob('*/samples.zip'))
    selected={}
    for path in docs:
        r=json.loads((path.parent/'accepted.json').read_bytes())
        city=cfg[r['asset']]['city']
        if city not in selected:selected[city]=path
        if len(selected)==2:break
    cities=list(selected)
    ctx=cpu_pool.prepare(v,cities)
    summary=[]
    with cpu_pool.start(2,ctx) as pool:
        ready=[pool.submit(os.getpid) for _ in range(2)]
        print('startup', [x.result(timeout=240) for x in ready],time.monotonic()-t,flush=True)
        for city,path in selected.items():
            with zipfile.ZipFile(path) as z:d=pickle.loads(z.read('context.pkl'))
            started=time.monotonic()
            tasks=[pool.submit(score_stream.score_one,w,p) for w,p in zip(d['windows'],d['run']['plans'],strict=True)]
            raw=[x.result(timeout=120) for x in tasks]
            rows=pool.submit(score_stream.finish,[x[0] for x in raw]).result()
            err=scores(rows,d['run']['scores'])
            rec=dict(city=city,version=v,elapsed=time.monotonic()-started,token=d['run']['token'],cost=[x[1] for x in raw],error=err)
            print(rec,flush=True)
            summary.append(rec)
    (T/f'tuning/checks/maps-v{v}.json').write_text(json.dumps(summary,indent=1))
if __name__=='__main__':main()
