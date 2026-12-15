"""One host per assigned set, no custom queue. Reuses completed ranges from fetch.py."""
from fetch import *
from budget import train,ceiling,baseline
from train_manifest import emit,number
import socket,signal,threading
def priority(row):
    return (1,-number(row)) if train(row) else (0,order(row))
def apply_budget(training,workers):
    bps=ceiling(training)
    per_worker=bps//workers
    if per_worker<=0:raise ValueError('invalid per-worker budget')
    os.environ['WORLDENGINE_LANE_BPS']=str(baseline(training)//workers)
    os.environ['WORLDENGINE_WORKERS']=str(workers)
    active=dict(phase='navtrain' if training else 'other',total_Bps=per_worker*workers,
                workers=workers,per_worker_Bps=per_worker,pid=os.getpid(),at=time.time())
    write('receipts/active-budget.json',active)
    log('rate budget',active)
def certify(row,parts):
    assemble(row,parts)
    if train(row):emit()
def pump(row,workers):
    dest=Path('original')/row['path']
    if ok(row):return
    if dest.exists():
        if dest.stat().st_size==row['size'] and digest(dest)==row['sha256']:
            confirm(row,dest);return
        raise RuntimeError(f'Unexpected existing file {dest}')
    while shutil.disk_usage(ROOT).free<2*10**12:
        log('capacity wait');time.sleep(180)
    (Path('tmp/parts')/row['sha256']).mkdir(exist_ok=True,parents=True)
    log('begin',socket.gethostname(),row['path'],row['size'])
    with cf.ThreadPoolExecutor(workers) as executor:
        parts=list(executor.map(lambda pos:transfer(row,pos),range(0,row['size'],CHUNK)))
    return parts
def run(workers,subset,limit,claim):
    import fetch
    if workers<1 or workers>32: raise ValueError('invalid lane count')
    if claim!='fetch':raise ValueError('one network coordinator for the shared download budget')
    fetch.curl=str(ROOT/'code/task-curl')
    guard=open('work/'+claim+'.lock','a+');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    Path('work/'+claim+'.pid').write_text(str(os.getpid()))
    if subset is not None:
        selected=set(json.loads(Path(subset).read_text()))
        files=[r for r in rows if r['sha256'] in selected]
        assert len(files)==len(selected)
    else:files=rows
    if set((ROOT/'work/train-sha').read_text().splitlines())!={r['sha256'] for r in rows if train(r)}:
        raise ValueError('train classification')
    files=sorted(files,key=priority)
    primary=[r for r in rows if not train(r)]
    assert len(primary)==31
    active=None
    assert all(ms.get(f['path'])==f['sha256'] for f in files if not ok(f))
    log('worker',claim,len(files))
    for attempt in range(6):
        if not any(not ok(row) for row in files):break
        with cf.ThreadPoolExecutor(1) as verifier:
            prev=None;errors=0
            def finish():
                if prev:
                    try:
                        prev.result()
                    except ValueError:log('corrupt shard; will retry')
            for row in files:
                if ok(row):continue
                if Path('work/'+claim+'.pause').exists() or (limit and time.time()>limit):break
                training=train(row)
                if active!=training:
                    # Join the final verifier and confirm all 31 non-train objects.
                    finish();prev=None
                    if training and not all(ok(r) for r in primary):
                        log('train waiting for primary files');break
                    apply_budget(training,workers)
                    active=training
                try:parts=pump(row,workers)
                except OSError as e:
                    log('transfer issue',row['path'],str(e)[:120]);errors+=1
                    if errors>=3:break
                    continue
                finish();prev=None
                if parts:prev=verifier.submit(certify,row,parts)
            finish()
        emit()
        todo=[r['path'] for r in files if not ok(r)]
        write('receipts/'+claim+'-status.json',dict(todo=todo,at=time.time()))
        if not todo:
            if subset is None:write('receipts/dsw-finished.json',dict(files=len(files),at=time.time()))
            return
        if Path('work/'+claim+'.pause').exists() or (limit and time.time()>limit):return
        if errors:time.sleep(40+attempt*20)
    remain=[r['path'] for r in files if not ok(r)]
    if remain: raise RuntimeError(('unverified',len(remain)))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--subset');parser.add_argument('--claim',default='fetch');parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--limit',type=float)
    a=parser.parse_args()
    if a.claim!='fetch' and not a.subset:parser.error('set a disjoint subset')
    run(a.workers,a.subset,a.limit,a.claim)
