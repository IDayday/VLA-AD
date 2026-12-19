"""Supplementary bank for verified initial regular-lane opportunities. Never write into the old bank."""
import planner19 as engine
from planner19 import *
from gap19 import directed,track_events,relation
from stats19b import values
from concurrent.futures import ThreadPoolExecutor
import fcntl,traceback
OUT19=HERE19/'expansion'
default_proposals=engine.proposals
def together(x,r):
    a,src=default_proposals(x,r);b1,t=directed(x,r)
    return np.concatenate([a,b1]),src+t

def select_shard(f):
    with np.load(f,allow_pickle=False)as file:
        t,c,o,v0=[file[k] for k in ['tokens','city','origin','v']]
    base=int(f.stem)
    assert t.tolist()==[u['token']for u in old.rows[base:base+len(t)]]
    eligible=[]
    for city in np.unique(c):
        m=g.maps[city]
        ids=np.where((v0>=4)&(c==city))[0]
        if not len(ids):continue
        lanes=g.lanes.lookup(m,o[ids,:2],False)
        for i,j in zip(ids,lanes):
            if j<0 or j>=m.regular or not m.neighbors[j]:continue
            line=m.line.get(int(m.info[j,0]))
            if line is None:continue
            rem=line.length-sh.line_locate_point(line,sh.Point(o[i,:2]))
            if rem>=3*v0[i]+2:eligible.append(base+int(i))
    return base,len(t),eligible
def select():
    files=sorted((HERE19.parent/'intentfull17/shards').glob('*.npz'))
    pos=0;ids=[]
    with ThreadPoolExecutor(6)as pool:
        for base,n,t in pool.map(select_shard,files):
            assert pos==base
            pos+=n;ids.extend(t)
    assert len(old.rows)==pos==103288 and len(ids)==len(set(ids))
    ids=sorted(ids)
    np.random.default_rng(191215).shuffle(ids)
    return ids
def path(i):return OUT19/'data'/f'{i//512:04d}'/(str(i)+'.json.gz')
def solve_more(i):
    x=scene(i);r=corridor(x)
    if r is None or not r.adj or x.speed<4 or r.limit<3*x.speed+2:
        return dict(row=i,token=old.rows[i]['token'],labels=[],before=[],outside=True,reason='opportunity_not_confirmed')
    a=engine.solve19(i);labs=a['labels']
    if labs and any(l['mode']!='stay' for l in labs):
        obstacles(x)
        plans=np.array([l['plan']for l in labs],'f')
        e=track_events(x,r,sim(x.c,plans),plan_dynamics(x,plans))
        for li,ev in zip(labs,e):ev['mode']=li['mode'];li['interaction']=ev
        a['events']=relation(e)
    return a
def work(i):
    for attempt in range(3):
        try:
            a=solve_more(i);f=path(i)
            assert a['token']==old.rows[i]['token'] and a.get('err',0.)<=1e-6
            labels=a['labels']
            for l in labels:
                assert l['gap']>=.10 and all(l['raw'][j]==1. for j in (0,1,2,3,5))
                assert l['grade']=='strict' or l['btype']==0
            tx=json.dumps(a,allow_nan=False,default=lambda el:el.item(),separators=(',',':')).encode()
            f.parent.mkdir(exist_ok=True,parents=True)
            atomic_write(f,gzip.compress(tx,compresslevel=1))
            assert gzip.decompress(report.read(f))==tx
            fields=values([l['mode']for l in labels])
            return i,dict(frames=1,eligible=int(not a.get('outside',False)),labels=len(labels),old_pair=int(values(a['before'])['keep_switch']),**fields,**a.get('events',{})),None
        except Exception:
            if attempt==2:return i,{},traceback.format_exc()
            time.sleep(1.)
def main():
    assert __debug__
    OUT19.mkdir(exist_ok=True)
    with (OUT19/'leader.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        n=int(os.getenv('BEHAVIOR_WORKERS','4'))
        total=Counter();fail=0;ids=[]
        def status(mode):
            d=dict(time=clocktime(),pid=os.getpid(),phase=mode,workers=n,source=103288,queue=len(ids),errors=fail,**total)
            atomic_write(OUT19/'status.json',encode(d));print(d,flush=True)
        status('loading');load19();engine.proposals=together
        src=OUT19/'selected.json';dest=OUT19/'events.jsonl'
        status('screening')
        if not src.is_file():atomic_write(src,encode(select()))
        ids=json.loads(report.read(src));todo=set(ids)
        if dest.exists():
            data=report.read(dest)
            if data and not data.endswith(b'\n'):
                data=data[:data.rfind(b'\n')+1];atomic_write(dest,data)
            for line in data.splitlines():
                i,c=json.loads(line);todo.remove(i);total.update(c)
        status('solving')
        with mp.get_context('fork').Pool(n,initializer=init,maxtasksperchild=180)as pool,dest.open('ab',buffering=0)as fout:
            tick=time.monotonic()
            for i,c,err in pool.imap_unordered(work,[q for q in ids if q in todo]):
                if err:
                    print(i,err,flush=True);fail+=1
                    if fail>=8:status('review');return
                else:
                    fout.write(encode([i,c])+b'\n');total.update(c)
                if total['frames'] in (1,5,20) or time.monotonic()-tick>35:
                    status('solving');tick=time.monotonic()
                if (OUT19/'STOP').exists():status('paused');return
        assert total['frames']+fail==len(ids)
        status('review' if fail else 'complete')
if __name__=='__main__':main()
