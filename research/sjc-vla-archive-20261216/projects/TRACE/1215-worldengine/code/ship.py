"""Install read-only runtime, code and upstream manifests in our private release transaction."""
import os,shutil,hashlib,json,time,stat
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from catalog import ROOT,write
from unpack import staging,member,digest
def copy_runtime():
    src=ROOT/'stage';dst=staging()
    assert dst.is_dir() and dst.name.startswith('.WorldEngine-1215-')
    for f in ['selected.json','upstream.json','runtime-sha256.json','parity-v1.json','parity-v2.json','velocity.json','bwm-smoke.json','frames-first-drive-r3.json','frames-drive-generated.json']:
        shutil.copyfile(ROOT/'receipts'/f,src/'manifests'/f)
    def copy(f):
        rel=str(f.relative_to(src));to=dst/rel
        if f.is_symlink():
            target=os.readlink(f)
            if not rel.startswith('data/raw/') or not target.startswith('/mnt/data/') or not f.exists():raise ValueError(rel)
            to.parent.mkdir(exist_ok=True,parents=True)
            if not to.is_symlink():to.symlink_to(target)
            if os.readlink(to)!=target or not to.exists():raise ValueError(to)
            return rel,{'target':target}
        if not f.is_file():return None
        if f.name in ('.netrc','.env','.git-credentials') or f.suffix in ('.pyc','.pyo') or '__pycache__' in f.parts:raise ValueError(rel)
        if to.is_symlink():raise ValueError(rel)
        if to.exists() and to.stat().st_size==f.stat().st_size and digest(to)==digest(f):h=digest(to)
        else:
            if to.exists():
                # The stage is private and unconsumed. Only replace tracked package code.
                if not rel.startswith(('tools/','bin/','manifests/','evaluation/','examples/','README.md')):raise FileExistsError(rel)
                temp=to.with_name('.'+to.name+'.upgrade')
                shutil.copyfile(f,temp)
                h=digest(temp)
                assert h==digest(f)
                temp.replace(to)
            else:
                with f.open('rb') as stream:h=member(dst,rel,stream,f.stat().st_size)
        to.chmod(0o755 if f.stat().st_mode & 0o111 else 0o644)
        return rel,dict(sha256=h,bytes=to.stat().st_size)
    def files():
        for d,dirs,fs in os.walk(src):
            for fname in fs:yield Path(d)/fname
            for folder in dirs:
                path=Path(d)/folder
                if path.is_symlink():yield path
    manifest={}
    with ThreadPoolExecutor(8) as pool:
        for result in pool.map(copy,files()):
            if result:
                manifest[result[0]]=result[1]
                if not len(manifest)%1000:print(time.time(),len(manifest),flush=True)
    write(ROOT/'receipts/software.json',manifest);write(dst/'manifests/software.json',manifest)
    print('software readback',len(manifest),sum(x.get('bytes',0) for x in manifest.values()))
if __name__=='__main__':copy_runtime()
