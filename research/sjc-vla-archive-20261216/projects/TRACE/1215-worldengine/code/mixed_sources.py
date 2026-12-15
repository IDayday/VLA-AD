"""Bounded second-source throughput trial. Only healthy local rule proxies, no persistent changes."""
from netcheck import verify,status
from catalog import write,ROOT
from fetch import CHUNK,META,rows,curl,ok
import sys,time,os,subprocess,json,concurrent.futures as cf,threading
sys.path.insert(0,str(ROOT.parents[1]/'compute-pool'))
from poollib.monitor import progress
node=verify()
index=int(sys.argv[1]);assert 0<=index<=2
part=110+index
row=next(r for r in rows if r['path'].endswith(f'navtrain/assets/part{part:03d}.tar.gz'))
outdir=ROOT/'tmp/parts'/row['sha256']
outdir.mkdir(exist_ok=True,parents=True)
p=ROOT/'receipts/mixed'/(os.environ['COMPUTE_POOL_TASK']+'.json')
health=status()
if health['state'] not in ('managed','unmanaged'):raise SystemExit('proxy needs separate health check')
if not any(x['node']==node for x in json.loads((ROOT/'receipts/probe-nodes.json').read_text())):raise SystemExit('wrong instance')
rec=dict(node=node,health=health,source='HF',started=time.time(),part=part,events=[])
guard=threading.Lock();write(p,rec)
def unit(i):
    if time.time()-rec['started']>=145:return
    j=i*CHUNK
    target=outdir/str(j);tmp=outdir/(str(j)+'.hf')
    if target.exists():return
    url='https://huggingface.co/datasets/OpenDriveLab/WorldEngine/resolve/'+META['sha']+'/'+row['path']
    ts=time.time();end=j+CHUNK-1
    offset=0
    while offset<CHUNK and time.time()-rec['started']<145:
        left=j+offset;piece=outdir/(str(j)+'.slice')
        remaining=max(3,min(60,round(154-(time.time()-rec['started']))))
        result=subprocess.run(['/bin/bash','-c','source /mnt/workspace/config.sh >/dev/null 2>&1 && exec "$@"','download',curl,'-q','-fsSL','--connect-timeout','10','--max-time',str(remaining),'--max-filesize',str(CHUNK-offset),'--range',f'{left}-{end}','-o',str(piece),'-w','%{response_code} %header{content-range}',url],capture_output=True,text=True)
        n=piece.stat().st_size if piece.exists() else 0
        if not (0<n<=CHUNK-offset and result.stdout.strip()==f'206 bytes {left}-{end}/{row["size"]}'):
            piece.unlink(missing_ok=True);break
        if not offset:piece.replace(tmp)
        else:
            import shutil
            with piece.open('rb') as src,tmp.open('ab') as dest:shutil.copyfileobj(src,dest)
            piece.unlink()
        offset+=n
    if offset==CHUNK:tmp.replace(target)
    with guard:
        rec['events'].append(dict(index=i,bytes=offset,completed=offset==CHUNK,start=ts,end=time.time()))
        write(p,rec);progress(len(rec['events']),128,'second source')
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(unit,range(128)))
rec['finished']=time.time();rec['complete_bytes']=sum(e['bytes'] for e in rec['events'] if e['completed']);rec['total_bytes']=sum(e['bytes'] for e in rec['events'])
write(p,rec);print(node,part,rec['complete_bytes'],rec['total_bytes'])
