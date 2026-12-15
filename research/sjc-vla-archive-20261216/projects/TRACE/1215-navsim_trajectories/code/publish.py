"""Publish an already verified staging directory. Never replace an existing destination."""
from stage import get_stage, now, store, state
from inventory import src,dst,receipts,ROOT,raw,read_inv,checkfile,members,write_json,digest,log
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,ctypes,errno,json,hashlib,stat,fcntl,re
def require(test,msg):
    if not test: raise ValueError(msg)
def check_links(base):
    text=(base/'README.md').read_text()
    require(text==(ROOT/'README.publish.md').read_text(),'README')
    links=re.findall(r'\]\(([^)]+)\)',text)
    for ref in links:
        if '://' not in ref: require((base/ref).exists(),ref)
    return len(links)
def check_path(base):
    require(base.resolve()==base,'unexpected target')
    require(base.stat().st_ino==json.loads(state.read_text())['inode'],'wrong directory')
    require(os.stat(base).st_mode & 0o055==0o055,'directory access')
    require({i.name for i in base.iterdir()}=={'README.md','CLOVER','DriveSTA'},'unexpected top level')
    require({i.name for i in (base/'DriveSTA').iterdir()}=={'data','docs','manifests','release_manifests'},'unexpected library')
    require(not (base/'DriveSTA/data/trajectories/simscale/scenes').exists(),'SimScale scene directory')
    return check_links(base)
def move_noreplace(source,dest):
    libc=ctypes.CDLL(None,use_errno=True)
    result=libc.renameat2(-100,os.fsencode(source),-100,os.fsencode(dest),1)
    if result!=0:
        err=ctypes.get_errno()
        if err not in (errno.EINVAL,errno.ENOSYS,errno.EOPNOTSUPP):
            raise OSError(err,os.strerror(err),str(dest))
        # The team FUSE mount lacks renameat2 flags. Claim a new empty directory exclusively.
        dest.mkdir(mode=0o700,exist_ok=False)
        owned=dest.lstat().st_ino
        try:
            require(dest.lstat().st_ino==owned and not dest.is_symlink() and not any(dest.iterdir()),'target changed')
            os.rename(source,dest)
        except Exception:
            if dest.lstat().st_ino==owned and not any(dest.iterdir()):dest.rmdir()
            raise
def publish():
    os.umask(0o022)
    lock=(receipts/'stage.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base=get_stage()
    inv=read_inv()
    staged=json.loads((receipts/'staged.json').read_text())
    require(staged['inode']==base.stat().st_ino and staged['raw']==raw,'receipts')
    require(len(staged['extracted'])==len(inv['archives'])==17,'shards')
    for row,a in zip(staged['extracted'],inv['archives']):
        require((row['archive'],row['sha256'],row['files'],row['bytes'])==(a['archive'],a['sha256'],a['members'],a['source_bytes']),row)
    for r in raw: checkfile(base/r['path'],r)
    require(len(staged['embedded'])==17,'expected an embedded list in every package')
    for r in staged['embedded']: checkfile(base/r['path'],r)
    path=ROOT/'README.publish.md'
    with path.open('rb') as f:store(base,'README.md',f,path.stat().st_size,digest(path))
    base.chmod(0o755)
    check_path(base)
    move_noreplace(base,dst)
    row={'published':now(),'path':str(dst),'inode':dst.stat().st_ino,'links':check_path(dst),'README_sha256':digest(dst/'README.md')}
    write_json(receipts/'published.json',row)
    log('published',row)
def verify_shard(a):
    base=dst/'DriveSTA'; name=a['archive']
    n=b=0; tokens=set()
    for p,(length,h) in members(name,base):
        file=base/p
        s=file.lstat()
        require(stat.S_ISREG(s.st_mode) and s.st_mode&0o044==0o044 and s.st_size==length and digest(file)==h,p)
        n+=1;b+=length
        if n%10000==0:log("readback progress",name,n,b)
        if p.endswith('/candidates.npy'):tokens.add(file.parent.name)
    require((n,b,len(tokens))==(a['members'],a['source_bytes'],a['scenes']),name)
    log('read back',name,n,b,len(tokens))
    return dict(archive=name,files=n,bytes=b,scenes=len(tokens))
def verify():
    inv=read_inv()
    links=check_path(dst)
    for r in raw:
        checkfile(dst/r['path'],r)
        require((dst/r['path']).stat().st_mode&0o044==0o044,r)
    embedded=json.loads((receipts/'staged.json').read_text())['embedded']
    for r in embedded: checkfile(dst/r['path'],r)
    for parent in ('DriveSTA/release_manifests','DriveSTA/data/trajectories/navtrainval/manifests'):
        require({p.name for p in (dst/parent).iterdir()}=={Path(r['path']).name for r in embedded if r['path'].startswith(parent+'/')},'embedded')
    with ThreadPoolExecutor(max_workers=17) as pool: rows=list(pool.map(verify_shard,inv['archives']))
    n=sum(r['files'] for r in rows)+len(raw);b=sum(r['bytes'] for r in rows)+sum(r['bytes'] for r in raw)
    require(n==inv['source_files'] and b==inv['source_bytes'],'totals')
    n+=len(embedded);b+=sum(r['bytes'] for r in embedded)
    row=dict(status='PASS',embedded=embedded,verified=now(),path=str(dst),directories=sorted(i.name for i in dst.iterdir() if i.is_dir()),
        checked='SHA-256 of each final-path file from pinned receipts and upstream member inventories',
        files=n,bytes=b,scenes=sum(r['scenes'] for r in rows),shards=rows,
        raw_files=len(raw),README_sha256=digest(dst/'README.md'),README_links=links)
    write_json(receipts/'ACCEPTANCE.json',row)
    log('validated',n,b)
if __name__=='__main__':
    if sys.argv[1:]==['publish']:publish()
    elif sys.argv[1:]==['verify']:verify()
    else:sys.exit('choose publish or verify')
