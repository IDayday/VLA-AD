"""Resume pinned HF LFS downloads. Use ModelScope only for byte-identical assets."""
import argparse, concurrent.futures as cf, hashlib, json, os, time, subprocess, shutil, fcntl, threading, datetime
from pathlib import Path
from catalog import ROOT,META,write
os.chdir(ROOT)
CHUNK=64<<20
# Legacy diagnostic scripts cannot bypass the shared budget.
curl=str(ROOT/'code/task-curl')
rows=json.loads(Path('receipts/selected.json').read_text())
ms={i['Path']:i['Sha256'] for f in Path('receipts').glob('modelscope-*.json') for i in json.loads(f.read_text())['Data']['Files']}
rec=Path('receipts/downloads');rec.mkdir(exist_ok=True)
lock=threading.Lock()
def log(*args):
    with lock: print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),*args,flush=True)
def digest(p):
    with p.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def ok(row):
    f=Path('original')/row['path']
    proof=rec/(row['sha256']+'.json')
    if proof.exists() and json.loads(proof.read_text())['path']==row['path']:
        if f.exists() and f.stat().st_size==row['size']: return True
        done=Path('receipts/extracted')/(row['sha256']+'.json')
        if done.exists() and json.loads(done.read_text())['verified']:return True
    return False
def transfer(row, start, retryhf=False):
    path,sha,size=row['path'],row['sha256'],row['size']
    folder=Path('tmp/parts')/sha
    out=folder/str(start)
    stop=min(start+CHUNK,size)-1
    length=stop-start+1
    if out.is_file() and out.stat().st_size==length: return out
    tmp=out.with_suffix('.writing')
    hf='https://huggingface.co/datasets/OpenDriveLab/WorldEngine/resolve/'+META['sha']+'/'+path
    mirror='https://www.modelscope.cn/api/v1/datasets/OpenDriveLab/WorldEngine/repo?Revision=master&FilePath='+path
    for trial in range(14):
        usems=ms.get(path)==sha and not retryhf and trial%4!=3
        tmp.unlink(missing_ok=True)
        r=subprocess.run([curl,'-q','-fsSL','--connect-timeout','12','--speed-limit','180000','--speed-time','22','--max-time','250','--range',f'{start}-{stop}','--max-filesize',str(length),'-o',str(tmp),'-w','%{response_code} %header{content-range}',mirror if usems else hf],capture_output=True,text=True)
        status=r.stdout.strip()
        if r.returncode==0 and (status==f'206 bytes {start}-{stop}/{size}' or (length==size and status=='200')) and tmp.stat().st_size==length:
            tmp.replace(out)
            log('range',path,start,length,'MS' if usems else 'HF')
            return out
        log('retry',path,start,trial,'MS' if usems else 'HF',r.returncode,status[:3])
        time.sleep(min(2**trial,20))
    raise OSError((path,start))
def assemble(row,parts):
    dst=Path('original')/row['path']
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp=Path(str(dst)+'.joining')
    h=hashlib.sha256()
    with tmp.open('wb') as fp:
        for p in parts:
            with p.open('rb') as src:
                while data:=src.read(4<<20):
                    h.update(data);fp.write(data)
        fp.flush();os.fsync(fp.fileno())
    if h.hexdigest()!=row['sha256'] or tmp.stat().st_size!=row['size']:
        tmp.unlink()
        for p in parts:p.unlink()
        log('mismatch',row['path'],h.hexdigest())
        raise ValueError(row['path'])
    tmp.replace(dst)
    confirm(row,dst)
    for p in parts:p.unlink()
def confirm(row,f):
    write(rec/(row['sha256']+'.json'),dict(**row,verified=True,at=time.time(),mtime_ns=f.stat().st_mtime_ns))
    log('verified',row['path'],row['size'],row['sha256'])
def order(r):
    p=r['path']
    if p.endswith('configs.tar.gz') or 'alg_engine/' in p:return 0,p
    if p.endswith('navtrain/assets/part129.tar.gz'):return 1,p
    if p.endswith('navtest/assets/part015.tar.gz'):return 2,p
    if 'scenarios/' in p:return 3,r['size']
    if 'navtest_failures/' in p:return 4,p
    if 'navtest/' in p:return 5,p
    return 6,p
if __name__=='__main__':
    raise SystemExit('Only use python3 -B -u code/stream.py --workers 10 (one shared rate budget)')
