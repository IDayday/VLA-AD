"""Extract verified archives into an unpublished transaction. Verify each file after closing."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, json, os, fcntl, tarfile, time, shutil, gzip, uuid, re
from catalog import ROOT,write,ASSETS
from fetch import rows,ok,order,log,digest
TEAM=Path('/mnt/data/WorldEngine')
receipt=ROOT/'receipts/staging.json'
def staging():
    if not receipt.exists():
        if TEAM.exists() or TEAM.is_symlink(): raise FileExistsError(TEAM)
        name='.WorldEngine-1215-'+uuid.uuid4().hex[:14]
        p=TEAM.parent/name;p.mkdir(mode=0o700)
        (p/'.owner').write_text(name)
        write(receipt,dict(root=str(p)))
    p=Path(json.loads(receipt.read_text())['root'])
    assert p.parent==TEAM.parent and re.fullmatch(r'\.WorldEngine-1215-[0-9a-f]{14}',p.name) and not p.is_symlink()
    assert (p/'.owner').read_text()==p.name
    return p
def member(root,rel,stream,size):
    p=root/rel;p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_symlink() or root not in p.resolve().parents:raise ValueError(rel)
    tmp=p.with_name(p.name+'.receiving')
    h=hashlib.sha256()
    with tmp.open('wb') as out:
        while b:=stream.read(4<<20):
            h.update(b);out.write(b)
    if tmp.stat().st_size!=size:raise IOError(rel)
    if p.exists():
        if p.stat().st_size!=size or digest(p)!=h.hexdigest():raise FileExistsError(p)
        tmp.unlink()
    else:
        tmp.replace(p);p.chmod(0o644)
        if digest(p)!=h.hexdigest():raise IOError(p)
    return h.hexdigest()
def run(row,root):
    name=row['path'];sha=row['sha256']
    proof=ROOT/'receipts/extracted'/(sha+'.json')
    src=ROOT/'original'/name
    if proof.exists():return
    if not ok(row) or not src.exists():raise ValueError(name)
    prev=json.loads((ROOT/'receipts/downloads'/(sha+'.json')).read_text())
    if src.stat().st_mtime_ns!=prev['mtime_ns'] and digest(src)!=sha:raise IOError(src)
    log('extract',name)
    files={};units=set()
    if name.startswith(ASSETS):
        sp=name.split('/')[3]; configs=name.endswith('configs.tar.gz')
        expected=json.loads((ROOT/f'receipts/{sp}-configs.json').read_text())
        with gzip.open(src,'rb') as compressed, tarfile.open(mode='r|',fileobj=compressed,bufsize=1024*1024) as t:
            for i in t:
                path=PurePosixPath(i.name)
                if path.is_absolute() or '..' in path.parts or not i.name.startswith(sp+'/'):raise ValueError(i.name)
                if i.isdir():continue
                assert i.isfile() and len(path.parts)>=3 and i.size<128*2**30
                if configs:
                    assert path.parts[1]=='configs' and len(path.parts)==3 and path.suffix=='.yaml' and path.stem in expected
                    units.add(path.stem)
                else:
                    assert path.parts[1]=='assets' and len(path.parts)>=4
                    units.add(path.parts[2])
                out='data/sim_engine/assets/'+str(path)
                if out in files:raise ValueError(out)
                with t.extractfile(i) as buf:
                    checksum=member(root,out,buf,i.size)
                if configs:assert checksum==expected[path.stem]['sha256']
                files[out]=[i.size,checksum]
            while compressed.read(1<<20):pass
        assert files
        if configs:assert units==expected.keys()
    else:
        with src.open('rb') as buf:check=member(root,name,buf,row['size'])
        assert check==sha
        files[name]=[row['size'],check]
    write(proof,dict(verified=True,source=name,sha256=sha,units=sorted(units),files=files,bytes=sum(v[0] for v in files.values())))
    log('staged',name,len(units),len(files),sum(v[0] for v in files.values()))
def main():
    g=open('work/unpack.lock','a+');fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    root=staging();(ROOT/'receipts/extracted').mkdir(exist_ok=True)
    while True:
        pending=[r for r in sorted(rows,key=order) if not (ROOT/'receipts/extracted'/(r['sha256']+'.json')).exists()]
        if not pending:break
        ready=[r for r in pending if ok(r)]
        if not ready or shutil.disk_usage(root).free<1.5*10**12:
            time.sleep(30);continue
        for r in ready:run(r,root)
    write('receipts/staged.json',dict(verified=len(rows),source_bytes=sum(r['size'] for r in rows)))
if __name__=='__main__':main()
