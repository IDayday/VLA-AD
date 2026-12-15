from inventory import expected,src,receipts,read_inv
from pathlib import Path
from collections import Counter
import datetime, time, json, sys, os
chunks=64*2**20
def report():
    pending=Counter()
    for p in Path('tmp').iterdir():
        name,_,ext=p.name.partition('.')
        if len(name)!=64:continue
        try: ix=int(ext.split('.')[0]);size=p.stat().st_size
        except (FileNotFoundError,ValueError):continue
        pending[name,ix]+=size
    cnt=Counter(); val=Counter(); done=0; total=0; byfile={}
    for r in expected:
        path=src/r['path'];n=r['bytes']
        kind=('CLOVER' if r['path'].startswith('CLOVER') else 'NAV' if '/Navtrainval/' in r['path'] else 'META')
        full=path.is_file() and path.stat().st_size==n
        cur=n if full else sum(min(chunks,n-ix,pending[r['sha256'],ix]) for ix in range(0,n,chunks))
        byfile[path.name]=cur
        if full:cnt[kind]+=1
        val[kind]+=cur
        done+=cur;total+=n
    staged=len(list((receipts/'completed').glob('*.json')))
    now=time.time()
    history=Path('logs/progress.jsonl')
    old=[] if not history.exists() else [json.loads(i) for i in history.read_text().splitlines()]
    base=next((r for r in reversed(old) if now-r['t']>=100),old[0] if old else None)
    rate=((done-base['downloaded'])/(now-base['t'])) if base and now>base['t']+5 else None
    msg=dict(t=now,time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),downloaded=done,total=total,hashed=cnt,group_bytes=val,staged=staged,rate=rate)
    with history.open('a') as fp: fp.write(json.dumps(msg)+'\n')
    print(msg['time'],round(done/1e9,3),'GB',round(done/total*100,1),'%',dict(cnt),{k:round(v/1e9,3) for k,v in val.items()},'staged',staged,('%.1f MB/s'%(rate/1e6)) if rate else '',flush=True)
    return done,cnt,staged
if __name__=='__main__':
    start=time.monotonic()
    while True:
        done,cnt,staged=report()
        if len(sys.argv)<2 or (receipts/'staged.json').exists() or time.monotonic()-start>int(sys.argv[1]):break
        if len(sys.argv)>2 and (cnt['NAV']>=int(sys.argv[2]) or cnt['CLOVER']>=int(sys.argv[3]) or staged>=int(sys.argv[4])): break
        time.sleep(20)
