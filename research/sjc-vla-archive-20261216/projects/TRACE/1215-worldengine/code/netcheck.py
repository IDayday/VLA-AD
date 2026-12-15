"""CPU-only public-pool download check. Do not expose proxy configuration or signed URLs."""
from pathlib import Path
import os,json,subprocess,time,concurrent.futures as cf,sys,runpy
from catalog import ROOT,write
from nodes import approved,base
def verify():
    node=os.environ['COMPUTE_POOL_NODE'];assert json.loads(os.environ['COMPUTE_POOL_DEVICES'])==[]
    h=json.loads((base/'nodes'/node/'HELLO.json').read_text());b=json.loads((base/'bindings'/(node+'.json')).read_text())
    assert h['instance_id']==b['instance_id'] and h['instance_id'] in approved and h['fingerprint']==b['fingerprint'] and b['status']=='BOUND'
    assert h['node']==b['node']==node
    return node
def status():
    try:rc=subprocess.run(['/mnt/workspace/mihomo/status.sh'],capture_output=True,timeout=75).returncode
    except subprocess.TimeoutExpired:rc=124
    state=runpy.run_path('/mnt/workspace/terminal-init.py')['health']()
    return dict(code=rc,state=state)
def attempt(i):
    from fetch import rows,ms,CHUNK,curl
    row=next(r for r in rows if r['path'].endswith('navtrain/assets/part128.tar.gz'))
    assert ms[row['path']]==row['sha256']
    tmp=ROOT/'tmp/parts'/row['sha256'];tmp.mkdir(exist_ok=True,parents=True)
    left=i*CHUNK;right=left+CHUNK-1
    f=tmp/str(left);part=tmp/(str(left)+'.probe')
    url='https://www.modelscope.cn/api/v1/datasets/OpenDriveLab/WorldEngine/repo?Revision=master&FilePath='+row['path']
    t=time.monotonic()
    out=subprocess.run([curl,'-q','-fsSL','--noproxy','*','--connect-timeout','8','--max-time','55','--max-filesize',str(CHUNK),'--range',f'{left}-{right}','-o',str(part),'-w','%{response_code} %header{content-range}',url],capture_output=True,text=True)
    good=out.returncode==0 and out.stdout.strip()==f"206 bytes {left}-{right}/{row['size']}" and part.stat().st_size==CHUNK
    if good:part.replace(f)
    else:part.unlink(missing_ok=True)
    return dict(i=i,seconds=time.monotonic()-t,curl=out.returncode,status=out.stdout[:3],ok=good,bytes=CHUNK if good else 0)
def main():
    node=verify();idx=int(sys.argv[1]);p=ROOT/'receipts/probes'/(os.environ['COMPUTE_POOL_TASK']+'.json')
    entry=dict(node=node,proxy=status(),at=time.time())
    write(p,entry);print(entry,flush=True)
    if entry['proxy']['state']=='error':raise RuntimeError('unverified process or port')
    t=time.monotonic()
    with cf.ThreadPoolExecutor(4) as pool:tests=list(pool.map(attempt,range(4*idx,4*idx+4)))
    dt=time.monotonic()-t
    entry.update(tests=tests,elapsed=dt,MBps=sum(x['bytes'] for x in tests)/dt/1e6,finished=time.time())
    write(p,entry);print(entry,flush=True)
    time.sleep(max(0,45-dt))
if __name__=='__main__':main()
