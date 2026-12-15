"""Stage only pinned files and allowlisted members on the team's target filesystem."""
from inventory import src, dst, receipts, raw, read_inv, write_json, checkfile, members, log, digest
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from io import BytesIO
import fcntl,gzip,hashlib,json,os,tarfile,tempfile,time,stat,sys
from datetime import datetime
state=receipts/'stage.json'
done=receipts/'completed'
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def get_stage(create=False):
    if os.path.lexists(dst): raise FileExistsError(dst)
    if not state.exists() and create:
        assert dst.parent.resolve()==dst.parent
        tmp=Path(tempfile.mkdtemp(dir=dst.parent,prefix='.trajectories.1215-'))
        write_json(state,dict(directory=str(tmp),inode=tmp.stat().st_ino,created=now()))
    saved=json.loads(state.read_text()); base=Path(saved['directory'])
    if (base.parent!=dst.parent or not base.name.startswith('.trajectories.1215-') or
        base.resolve()!=base or not base.is_dir() or base.stat().st_ino!=saved['inode']):
        raise RuntimeError('unexpected staging directory')
    return base
def store(root,rel,source,length,sha):
    # Only called for unique, catalogued regular files, never tar links or special files.
    p=root/rel
    if p.is_symlink(): raise ValueError(p)
    if p.exists():
        if p.stat().st_size==length and digest(p)==sha: return
        raise ValueError(f'conflict at {p}')
    parent=p.parent
    if not parent.is_dir(): parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name('.'+p.name+'.partial')
    if tmp.is_symlink(): raise ValueError(tmp)
    h=hashlib.sha256(); n=0
    with tmp.open('wb') as fp:
        while chunk:=source.read(2**20):
            h.update(chunk); n+=len(chunk);fp.write(chunk)
    if n!=length or h.hexdigest()!=sha or digest(tmp)!=sha: raise ValueError(f'bad data {rel}')
    tmp.rename(p)
def copy_original(stage,r):
    with (src/r['path']).open('rb') as f: store(stage,r['path'],f,r['bytes'],r['sha256'])
    if r['path'].startswith('CLOVER/'):
        with (stage/r['path']).open('rb') as f: md5=hashlib.file_digest(f,'md5').hexdigest()
        if md5!=json.loads((receipts/'clover.json').read_text())['md5_checksum']:raise ValueError('MD5')
        log('CLOVER MD5 verified',md5)
def unpack(stage,a):
    start=time.monotonic(); archive=a['archive']; out=stage/'DriveSTA'
    log('checking archive',archive)
    path=src/a['path'];checkfile(path,a)
    index=dict(members(archive))
    if len(index)!=a['members']:raise ValueError('member count')
    count=total=0; pending=deque(); embedded=None
    with ThreadPoolExecutor(max_workers=12) as pool,gzip.open(path,'rb') as stream:
        with tarfile.open(fileobj=stream,mode='r|',bufsize=1024*1024) as tar:
            for t in tar:
                if t.isdir():continue
                if t.name==('data/trajectories/navtrainval/manifests/'+archive+'.jsonl' if a['scenes'] else 'release_manifests/'+archive+'.json'):
                    if embedded or not t.isreg() or t.sparse or t.size>64*1024**2:raise ValueError(t.name)
                    with tar.extractfile(t) as source: data=source.read()
                    parsed=([json.loads(line) for line in data.splitlines()] if a['scenes'] else json.loads(data))
                    given={i['path']:(i['size'],i['sha256']) for i in parsed}
                    if len(parsed)!=a['members'] or given!=dict(members(archive)):
                        raise ValueError('outer and inner inventories differ '+archive)
                    embedded=dict(path='DriveSTA/'+t.name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                    store(out,t.name,BytesIO(data),len(data),embedded['sha256'])
                    continue
                if not t.isreg() or t.name not in index or t.sparse: raise ValueError(t.name)
                length,sha=index.pop(t.name)
                if t.size!=length:raise ValueError(t.name)
                with tar.extractfile(t) as source:
                    if length>4*1024**2:
                        store(out,t.name,source,length,sha)
                    else:
                        buf=BytesIO(source.read())
                        pending.append(pool.submit(store,out,t.name,buf,length,sha))
                        if len(pending)>=72:pending.popleft().result()
                count+=1; total+=length
                if count%10000==0: log('members',archive,count,total)
        while stream.read(1024*1024): pass
        for job in pending: job.result()
    if not embedded or index or total!=a['source_bytes'] or count!=a['members']:raise ValueError('incomplete '+archive)
    return dict(archive=archive,files=count,bytes=total,embedded=embedded,sha256=a['sha256'],elapsed_seconds=round(time.monotonic()-start,2),
                checked='archive SHA256, gzip CRC, file names and sizes, extracted and destination SHA256',at=now())
def mark(base,a):
    row=unpack(base,a)
    write_json(done/(a['archive']+'.json'),row)
    log('checked',row)
def main():
    os.umask(0o022)
    inv=read_inv()
    lock=(receipts/'stage.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base=get_stage(True)
    if not os.access(base,os.W_OK):raise PermissionError(base)
    done.mkdir(exist_ok=True)
    log('stage',base)
    small=[r for r in raw if r['path'].startswith('DriveSTA/')]
    for r in small: copy_original(base,r)
    log('verified reference files',len(small))
    cl=next(r for r in raw if r['path'].startswith('CLOVER/'))
    copied=False
    queue=[a for a in inv['archives'] if not (done/(a['archive']+'.json')).exists()]
    active={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        while queue or active or not copied:
            for job in list(active):
                if job.done():
                    job.result();active.pop(job)
            for a in queue.copy():
                if len(active)>=3:break
                if (src/a['path']).is_file():
                    active[pool.submit(mark,base,a)]=a['archive']
                    queue.remove(a)
            if not copied and (src/cl['path']).is_file():
                copy_original(base,cl);copied=True
                log('checked CLOVER',cl['bytes'],cl['sha256'])
            if queue or active or not copied:
                if '--once' in sys.argv and not active:return
                time.sleep(6)
    rows=[json.loads((done/(a['archive']+'.json')).read_text()) for a in inv['archives']]
    assert len(rows)==17 and all(r['sha256']==a['sha256'] for r,a in zip(rows,inv['archives']))
    embedded=[r['embedded'] for r in rows if r['embedded']]
    n=inv['source_files']+len(embedded)
    b=inv['source_bytes']+sum(r['bytes'] for r in embedded)
    write_json(receipts/'staged.json',dict(at=now(),inode=base.stat().st_ino,
        raw=raw,extracted=rows,files=n,bytes=b,embedded=embedded))
    log('ALL STAGED',n,b)
if __name__=='__main__': main()
