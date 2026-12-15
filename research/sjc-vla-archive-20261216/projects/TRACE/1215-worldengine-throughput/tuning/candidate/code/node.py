"""Node-local dynamic pool: per-world mining, per-episode evaluation."""
import argparse,collections,concurrent.futures as cf,csv,json,hashlib,multiprocessing as mp,os,sys,time,pickle,threading,queue
from pathlib import Path
import numpy as np
from rpc import Client,driver,HERE
import simulation,score_stream as scoring,store
from windows import future
ROOT=Path(os.environ['WORLDENGINE_ROOT'])
clock=time.monotonic

def input_scene(split,token):
    return next(iter(pickle.loads((ROOT/f'data/sim_engine/scenarios/original/{split}/chunks/{token}.pkl').read_bytes()).values()))

def launch(args,device):
    render=[Client([sys.executable,HERE/'render.py'],args.split,args.seed,args.encoders,device=device) for _ in range(args.renderers)]
    actors=[driver(args.model,args.seed,args.driver,args.python,device=device) for _ in range(args.replicas)]
    return render,actors

def prepare(args):
    records=json.loads((ROOT/f'manifests/{args.split}-scenes.json').read_text())
    inputs=args.manifest.read_text().split()
    if len(inputs)!=len(set(inputs)) or not inputs:raise ValueError('manifest must be unique nonempty tokens')
    groups=collections.defaultdict(list)
    extra={1:9,2:7}[args.version] if args.mine else 0
    for token in inputs:
        r=records[token]
        if args.mine and r['official_split']!='train':raise ValueError('training split required')
        if r['max_steps']<args.steps+extra:raise ValueError(f'insufficient future for {token}')
        groups[r['unit']].append(token)
    return groups

def pid():return os.getpid()
def child(pool):
    a,b=pool.Pipe()
    proc=pool.Process(target=simulation.loop,args=(b,),daemon=True)
    proc.start();b.close()
    return proc,a

def run(args):
    startup=clock()
    devices=args.devices.split(',')
    if len(set(devices))!=len(devices) or not all(d.isdigit() for d in devices):raise ValueError('devices')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if visible:devices=[visible.split(',')[int(i)] for i in devices]
    groups=prepare(args)
    max_lanes=max(args.sweep)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.mine:os.environ['WE_NR_RGB']='1'
    if args.mine and args.driver.resolve()==(HERE/'ga_driver.py').resolve():
        os.environ['WE_GA_REUSE']='1'
    services=[launch(args,d) for d in devices]
    os.environ['CUDA_VISIBLE_DEVICES']=''
    scorer=None
    workers=[]
    try:
        if args.mine:
            import cpu_pool
            cities=json.loads((ROOT/f'manifests/{args.split}-configs.json').read_text())
            context=cpu_pool.prepare(args.version,[cities[unit]['city'] for unit in groups])
        simulation.warm()
        workers=[[child(mp.get_context('fork')) for i in range(max_lanes)] for d in devices]
        if args.mine:
            scorer=cpu_pool.start(args.cpu,context)
            ready=[scorer.submit(pid) for _ in range(args.cpu)]
        for renderers,actors in services:
            for r in renderers:
                if r.rx()!='ready':raise RuntimeError('renderer not ready')
                r.mutex=threading.Lock()
            for a in actors:
                cams,info=a.rx()
                if hasattr(args,'info') and info!=args.info:raise ValueError('driver mismatch')
                args.info=info
                a.mutex=threading.Lock()
        if scorer:
            for task in ready:task.result()
        args.keep=tuple(args.save.split(',')) if args.save else tuple(cams)
        args.cams=tuple(dict.fromkeys([*cams,*args.keep]))
        if not set(args.cams)<=set('CAM_L0 CAM_L1 CAM_L2 CAM_F0 CAM_R0 CAM_R1 CAM_R2 CAM_B0'.split()):raise ValueError('cameras')
        print('ready after',clock()-startup,info,flush=True)
        for trial,lanes in enumerate(args.sweep):
            dest=args.out/f'{trial:02d}-lanes{lanes}'
            dest.mkdir(exist_ok=True)
            mapping={k:u for u,keys in groups.items() for k in keys}
            spec=dict(driver=info,split=args.split,seed=args.seed,mode='mine' if args.mine else 'eval',version=args.version if args.mine else None,
                      cameras=args.cams,save=args.keep,threshold=args.threshold,steps=args.steps,lanes=lanes,replicas=args.replicas,
                      tokens=list(mapping),cpu=args.cpu,render_all=args.all_cameras,devices=devices,encoders=args.encoders,renderers=args.renderers,
                      code={f.name:store.digest(f) for f in [*sorted(HERE.glob('*.py')),args.driver,HERE/'env']})
            tag=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
            config=dest/'config.json'
            if config.exists() and json.loads(config.read_text())['tag']!=tag:raise ValueError('run parameters changed, use fresh output')
            store.atomic(config,dict(spec,tag=tag))
            todo=queue.Queue()
            skipped=0
            for unit,keys in groups.items():
                pending=[]
                for key in keys:
                    done=dest/key/'accepted.json'
                    if done.exists():
                        p=json.loads(done.read_text())
                        if p['tag']!=tag or p['token']!=key:raise ValueError('receipt mismatch')
                        if 'archive' in p and store.digest(done.parent/'samples.zip')!=p['archive']['sha256']:raise ValueError('archive mismatch')
                        skipped+=1
                    else:pending.append(key)
                if args.mine and pending:todo.put(pending)
                elif not args.mine:
                    for key in pending:todo.put([key])
            from telemetry import Samples
            monitor=Samples(devices);monitor.start()
            start=clock(); jobs=[]; committed=[]
            inflight=threading.BoundedSemaphore(max(2,len(devices)*lanes*2))
            def finalize(result,frames,images,windows,scored,path):
                try:
                    if scored:
                        raw=[ft.result() for ft in scored]
                        scored_at=clock()
                        results=scorer.submit(scoring.finish,[p[0] for p in raw]).result()
                        result['score_ready']=scored_at-start
                        result['aggregation_s']=clock()-scored_at
                        result['score_times']=[p[1] for p in raw]
                        if len(results)!=args.steps:raise ValueError('score coverage')
                        result['score_cpu_s']=sum(p[1] for p in raw)
                        result['scores']=results
                        keep=[i for i,r in enumerate(results) if r['score']<args.threshold]
                        result['selected']=keep
                        if keep:result['archive']=store.commit(path/'samples.zip',result,frames,images,windows,keep,args.keep)
                    result['complete']=clock()-start
                    store.atomic(path/'accepted.json',result)
                    committed.append(result)
                    print('accepted',result['device'],result['token'],round(result['drive_end'],2),round(result['complete'],2),flush=True)
                finally:inflight.release()
            def episode(card,lane,key):
                inflight.acquire()
                renderers,actors=services[card]
                render=renderers[lane%len(renderers)]
                actor=actors[lane%len(actors)]
                proc,pipe=workers[card][lane]
                path=dest/key;path.mkdir(exist_ok=True)
                unit=mapping[key]; slot=0 if args.mine else lane
                sid=f'{trial}/{key}'
                stats=collections.Counter(); images=[]; frames=[]; plans=[]; hashes=[];windows=[];scored=[];events=[]
                begin=clock()-start
                pipe.send((key,args.split,unit,args.steps,args.seed,path,not args.mine,tuple(args.cams) if not args.all_cameras else tuple('CAM_L0 CAM_L1 CAM_L2 CAM_F0 CAM_R0 CAM_R1 CAM_R2 CAM_B0'.split())))
                if args.mine:tail=list(future(input_scene(args.split,key)))
                while True:
                    if not pipe.poll(420):raise TimeoutError((key,proc.exitcode))
                    op,payload=pipe.recv()
                    if op=='error':raise RuntimeError(payload)
                    if op=='done':
                        poses=payload
                        break
                    if op=='bind':
                        with render.mutex:cold,load_s=render.call('bind',slot,lane,(unit,payload))
                        stats['load_s']=load_s
                        stats['loads']=int(cold)
                    elif op=='render':
                        start_r=clock()
                        with render.mutex:
                            stats['render_wait_s']+=clock()-start_r
                            pose,buf,r,j,peak=render.call('frame',slot,lane,(payload,args.cams))
                        pipe.send(pose)
                        stats['render_s']+=r;stats['jpeg_s']+=j
                        images.append(buf)
                    elif op=='frame':
                        frames.append(payload);i=len(frames)-1
                        hashes.append({k:hashlib.sha256(v).hexdigest() for k,v in images[i].items()})
                        if i<3:continue
                        hist=[store.observation(f,{k:b[k] for k in cams}) for f,b in zip(frames[-4:],images[-4:])]
                        wait=clock()
                        with actor.mutex:
                            infer=clock()
                            plan=actor.call('plan',sid,hist if i==3 else hist[-1:])
                            stop=clock()
                        pipe.send(plan)
                        stats['driver_s']+=stop-infer;stats['driver_wait_s']+=infer-wait
                        if args.mine:
                            window=frames[-4:]+tail[i+1:i+1+(10 if args.version==1 else 8)]
                            windows.append(window);scored.append(scorer.submit(scoring.score_one,window,plan))
                        plans.append(plan.tolist());events.append([wait-start,infer-start,stop-start])
                with actor.mutex:actor.call('reset',sid)
                if len(plans)!=args.steps or len(images)!=args.steps+3:raise ValueError('episode length')
                result=dict(tag=tag,token=key,asset=unit,driver=info,device=devices[card],lane=lane,seed=args.seed,
                            version=spec['version'],start=begin,drive_end=clock()-start,phases=dict(stats),events=events,render_reserved=peak,plans=plans,hashes=hashes,poses=poses)
                if not args.mine:
                    with (path/'openscene_format/all_scenes_pdm_averages_NR.csv').open() as f:result['native']=next(csv.DictReader(f))
                jobs.append(writer.submit(finalize,result,frames,images,windows,scored,path))
            def lane_work(card,lane,q):
                while True:
                    try:key=q.get_nowait()
                    except queue.Empty:return
                    episode(card,lane,key[0] if isinstance(key,list) else key)
            def gpu(card):
                with cf.ThreadPoolExecutor(lanes) as threads:
                    while True:
                        q=todo
                        if args.mine:
                            try:batch=todo.get_nowait()
                            except queue.Empty:return
                            q=queue.Queue()
                            for k in batch:q.put(k)
                        fs=[threads.submit(lane_work,card,lane,q) for lane in range(lanes)]
                        for f in fs:f.result()
                        if not args.mine:return
            with cf.ThreadPoolExecutor(max(2,len(devices)*2)) as writer,cf.ThreadPoolExecutor(len(devices)) as gpu_pool:
                list(gpu_pool.map(gpu,range(len(devices))))
                for job in jobs:job.result()
            elapsed=clock()-start
            monitor.close(dest/('samples-'+str(time.time_ns())+'.csv'))
            if len(committed)+skipped!=len(mapping):raise ValueError('incomplete')
            summary=dict(tag=tag,monotonic=start,elapsed=elapsed,finished=len(committed),resumed=skipped,planned=len(mapping),steps=args.steps,
                         samples=sum(len(x.get('selected',[])) for x in committed),decisions=len(committed)*args.steps)
            store.atomic(dest/'summary.json' if not skipped else dest/'resume.json',summary)
            print('summary',summary)
    finally:
        for group in workers:
            for proc,pipe in group:
                if proc.is_alive():
                    try:pipe.send(None)
                    except OSError:pass
                pipe.close()
        # Send every stop signal before waiting for any PPU runtime teardown.
        clients=[client for renders,actors in services for client in [*renders,*actors]]
        for client in clients:client.conn.close()
        if scorer:scorer.shutdown(cancel_futures=True)
        failed=[]
        for client in clients:
            if client.proc.wait(timeout=180):failed.append(client.proc.pid)
        if failed and sys.exc_info()[0] is None:raise RuntimeError(('service exit',failed))
        for group in workers:
            for proc,pipe in group:proc.join(3)
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['eval','mine']);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--model',default='ga2-ec');p.add_argument('--driver',type=Path,default=HERE/'ga_driver.py')
    p.add_argument('--python',type=Path,default=HERE/'ga')
    p.add_argument('--split',choices=['navtest','navtrain'])
    p.add_argument('--version',type=int,choices=[1,2],default=2);p.add_argument('--threshold',type=float)
    p.add_argument('--seed',type=int,default=20261122);p.add_argument('--lanes',default='1')
    p.add_argument('--devices',default='0');p.add_argument('--cpu',type=int,default=2)
    p.add_argument('--steps',type=int,default=8);p.add_argument('--replicas',type=int,default=1)
    p.add_argument('--renderers',type=int,default=1)
    p.add_argument('--encoders',type=int,default=3);p.add_argument('--save');p.add_argument('--all-cameras',action='store_true')
    args=p.parse_args()
    args.sweep=list(map(int,args.lanes.split(',')));args.mine=args.mode=='mine'
    if not args.split:args.split='navtrain' if args.mine else 'navtest'
    if min(*args.sweep,args.cpu,args.replicas,args.steps,args.encoders)<1:p.error('positive concurrency/steps')
    if args.mine and (args.split!='navtrain' or args.threshold is None or not 0<=args.threshold<=1):p.error('mine needs navtrain and threshold [0,1]')
    if args.renderers<1 or args.mine and args.renderers!=1:p.error('mining shares one renderer per device')
    if not args.mine and args.steps!=8:p.error('native evaluation uses 8 steps')
    args.out=args.out.resolve()
    return args
if __name__=='__main__':run(parse())
