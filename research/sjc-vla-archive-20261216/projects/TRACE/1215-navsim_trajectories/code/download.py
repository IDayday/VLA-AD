"""Fetch only the pinned originals listed in receipts/. All paths relative to task root."""
from pathlib import Path
import concurrent.futures as cf
import json, hashlib, datetime, time, subprocess, sys, os, threading
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
meta=json.loads(Path('receipts/hf.json').read_text())
cl=json.loads(Path('receipts/clover.json').read_text())
repo='https://huggingface.co/'+meta['repo']+'/resolve/'+meta['sha']+'/'
sums=Path('original/DriveSTA/docs/release/SHA256SUMS')
def gitcheck(f,oid):
    b=f.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()==oid
def digest(f):
    with f.open('rb') as fh: return hashlib.file_digest(fh,'sha256').hexdigest()
def inventory():
    recs=meta['files']
    sr=next(r for r in recs if r['path']=='docs/release/SHA256SUMS')
    gitcheck(sums,sr['oid'])
    hashes={p:h for h,p in (s.split(None,1) for s in sums.read_text().splitlines() if s.strip())}
    hashes[sr['path']]=digest(sums)
    for row in recs:
        path=row['path']
        assert 'simscale' not in path.lower() and path.startswith(('manifests/','docs/release/','weights/Trajectories/Navtrainval/','weights/Trajectories/Metadata/'))
        yield ('DriveSTA/'+path, row['size'],hashes[path],repo+path)
    yield ('CLOVER/'+cl['title'],int(cl['size']),cl['sha256_checksum'],
           'https://drive.usercontent.google.com/download?id='+cl['id']+'&export=download&confirm=t')
lock=threading.Lock()
def log(*args):
    with lock: print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
chunk=64*1024**2
def part(job):
    item,start=job
    name,size,sha,url=item
    length=min(chunk,size-start)
    dest=Path('tmp',sha+'.'+str(start))
    if dest.is_file() and dest.stat().st_size==length:return dest
    tmp=Path(str(dest)+'.part')
    prior=Path(str(dest)+'.mirror')
    if not tmp.exists() and prior.exists():prior.rename(tmp)
    piece=Path(str(dest)+'.piece')
    entry=time.monotonic()
    no_progress=0
    for attempt in range(45):
        pos=tmp.stat().st_size if tmp.exists() else 0
        if pos==length:
            tmp.replace(dest)
            log('received',Path(name).name,start,length,'%.1fs'%(time.monotonic()-entry))
            return dest
        if pos>length:raise ValueError(tmp)
        left=start+pos;right=start+length-1
        mirror=(name.startswith('DriveSTA/weights/') and (start//chunk+attempt)%2==0)
        link=url if not mirror else url.replace('https://huggingface.co','https://hf-mirror.com')
        args=['curl','-q','-fsSL','--connect-timeout','10','--speed-limit','160000','--speed-time','12',
              '--max-time','110','--max-filesize',str(length-pos),'-w','%{response_code} %header{content-range}',
              '-o',str(piece),'--range',f'{left}-{right}']
        if mirror:args+=['--noproxy','*']
        if attempt%2==0:args+=['--http1.1']
        piece.unlink(missing_ok=True)
        proc=subprocess.run(args+[link],capture_output=True,text=True)
        status=proc.stdout.strip()
        n=piece.stat().st_size if piece.exists() else 0
        if (status==f'206 bytes {left}-{right}/{size}' or
            (status=='200' and start==pos==0 and n==size)) and 0<n<=length-pos:
            if pos:
                with tmp.open('ab') as out,piece.open('rb') as f:
                    while buf:=f.read(2**20):out.write(buf)
                piece.unlink()
            else: piece.replace(tmp)
            no_progress=0
            if n==length-pos:continue
        else:no_progress+=1
        log('resume',Path(name).name,start,attempt,'offset',pos,'HTTP',status[:3],'curl',proc.returncode,
             'bytes',n,'mirror' if mirror else 'origin')
        if no_progress>=9:break
        if no_progress:time.sleep(min(2**(no_progress-1),15))
    raise RuntimeError(('download',name,start))
def assemble(item,parts):
    name,size,sha,_=item
    out=Path('original',name); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and out.stat().st_size==size and digest(out)==sha: return
    tmp=out.with_name(out.name+'.joining')
    h=hashlib.sha256()
    with tmp.open('wb') as fp:
        for p in parts:
            with p.open('rb') as block:
                while buf:=block.read(2**20):
                    fp.write(buf); h.update(buf)
    if h.hexdigest()!=sha or tmp.stat().st_size!=size:
        log('mismatch',name,h.hexdigest())
        raise RuntimeError(name)
    tmp.replace(out)
    for p in parts: p.unlink()
    log('verified',name,size,sha)
def run(workers):
    records=list(inventory())
    assert len(records)==42 and len({r[2] for r in records})==42
    Path('receipts/expected.json').write_text(json.dumps([dict(path=n,bytes=s,sha256=h) for n,s,h,_ in records],indent=2)+'\n')
    parts={}; remaining={}; plan=[]; failures=[]; merges=[]
    for item in records:
        name,size,sha,url=item
        f=Path('original',name)
        if f.exists() and f.stat().st_size==size and digest(f)==sha:
            log('verified',name,size,sha);continue
        offsets=list(range(0,size,chunk))
        remaining[name]=len(offsets);parts[name]={}
        for k,start in enumerate(offsets):
            rank=-2 if size<=chunk else k/len(offsets)+(0 if name.startswith('CLOVER') else max(0,records.index(item)-24)*0.84)
            plan.append((rank,item,start))
    log('start',workers,len(plan),'blocks')
    with cf.ThreadPoolExecutor(max_workers=workers) as pool, cf.ThreadPoolExecutor(max_workers=2) as merger:
        jobs={pool.submit(part,(r,i)):(r,i) for _,r,i in sorted(plan)}
        for future in cf.as_completed(jobs):
            item,i=jobs[future]; n=item[0]
            try: parts[n][i]=future.result()
            except Exception as exc: log('failed',str(exc));failures.append(n);continue
            remaining[n]-=1
            if not remaining[n]:
                merges.append(merger.submit(assemble,item,[parts[n][j] for j in sorted(parts[n])]))
        for future in merges:
            try: future.result()
            except Exception as exc: log('failed',str(exc)); failures.append(str(exc))
    if failures: raise RuntimeError(failures)
    log('complete',len(records),sum(r[1] for r in records))
if __name__=='__main__': run(int(sys.argv[1]) if len(sys.argv)>1 else 14)
