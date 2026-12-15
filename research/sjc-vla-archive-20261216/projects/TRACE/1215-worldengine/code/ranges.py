"""Receive disjoint subsets of future shards; the regular verifier handles the full SHA-256."""
import concurrent.futures as cf,os,sys,time,subprocess,json,threading
from netcheck import status
from catalog import write,ROOT
from fetch import ms,rows,CHUNK,curl,ok
sys.path.insert(0,str(ROOT.parents[1]/'compute-pool'))
from poollib.monitor import progress
idx=int(sys.argv[1]);num=int(sys.argv[2]);budget=int(sys.argv[3])
assert os.environ['COMPUTE_POOL_DEVICES']=='[]'
node=os.environ['COMPUTE_POOL_NODE'];task=os.environ['COMPUTE_POOL_TASK']
result=ROOT/'receipts/probes'/(task+'.json')
health=status()
if health['state']=='error':raise SystemExit('unknown process ownership')
record=dict(node=node,proxy=health,started=time.time(),interval=budget,events=[])
write(result,record)
guard=threading.Lock()
def get(item):
    row,pos=item
    left=pos*CHUNK;right=min(row['size'],left+CHUNK)-1
    if time.time()>=record['started']+budget:return
    folder=ROOT/'tmp/parts'/row['sha256']
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/str(left)
    if dest.exists() or ok(row):return
    part=folder/(str(left)+'.'+task)
    assert ms[row['path']]==row['sha256']
    url='https://www.modelscope.cn/api/v1/datasets/OpenDriveLab/WorldEngine/repo?Revision=master&FilePath='+row['path']
    ts=time.time()
    out=subprocess.run([curl,'-q','-fsSL','--noproxy','*','--connect-timeout','10','--max-time','105','--max-filesize',str(right-left+1),'--range',f'{left}-{right}','-o',str(part),'-w','%{response_code} %header{content-range}',url],capture_output=True,text=True)
    good=out.returncode==0 and out.stdout.strip()==f"206 bytes {left}-{right}/{row['size']}" and part.stat().st_size==right-left+1
    if good:part.replace(dest)
    else:part.unlink(missing_ok=True)
    now=time.time()
    with guard:
        record['events'].append(dict(start=ts,finish=now,path=row['path'],offset=left,curl=out.returncode,bytes=right-left+1 if good else 0))
        write(result,record)
        progress(len(record['events']),len(items),'fetch blocks')
items=[]
for r in sorted([x for x in rows if x['path'].startswith('data/sim_engine/assets/navtrain/assets/') and not ok(x)],key=lambda x:x['path'],reverse=True):
    if int(r['path'].split('part')[-1][:3])<115:continue
    items.extend((r,i) for i in range(idx,(r['size']+CHUNK-1)//CHUNK,num))
with cf.ThreadPoolExecutor(3) as pool:
    for _ in pool.map(get,items):pass
record['finished']=time.time();record['bytes']=sum(i['bytes'] for i in record['events']);record['MBps']=record['bytes']/(record['finished']-record['started'])/1e6
write(result,record);print(node,record['MBps'])
