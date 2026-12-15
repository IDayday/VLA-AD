"""Fill far-end HF ranges via the configured mirror. The main fetcher validates originals."""
import download as d
from concurrent.futures import ThreadPoolExecutor
import os, sys
from pathlib import Path
import time
origin=os.environ['HF_ENDPOINT'].rstrip('/')
assert origin=='https://hf-mirror.com'
items=[i for i in d.inventory() if 'Navtrainval/' in i[0]]
def fill(job):
    item,start=job
    name,size,sha,url=item
    target=Path('tmp',sha+'.'+str(start))
    if Path(str(target)+'.mirror').exists() or target.exists() or Path(str(target)+'.part').exists() or Path('original',name).exists():return
    temp=Path(str(target)+'.mirror')
    length=min(d.chunk,size-start)
    now=time.monotonic()
    proc=d.subprocess.run(['curl','-q','-fsSL','--connect-timeout','10','--max-time','135',
        '--speed-limit','65536','--speed-time','20','--max-filesize',str(length),'-w','%{response_code}',
        '--range',f'{start}-{start+length-1}','-o',str(temp),url.replace('https://huggingface.co',origin)],capture_output=True,text=True)
    if proc.returncode==0 and proc.stdout=='206' and temp.stat().st_size==length:
        if not (target.exists() or Path(str(target)+'.part').exists() or Path('original',name).exists()):
            temp.replace(target)
            d.log('cached',Path(name).name,start,length,'%.1fs'%(time.monotonic()-now))
            return
    d.log('skipped',Path(name).name,start,proc.returncode,proc.stdout)
    temp.unlink(missing_ok=True)
if __name__=='__main__':
    workers,n=int(sys.argv[1]),int(sys.argv[2])
    jobs=[(i,s) for i in reversed(items) for s in range(0,i[1],d.chunk)]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fill,jobs[:n]))
