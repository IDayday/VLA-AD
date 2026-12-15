"""Foreground monitor and serial DSW gates; never changes a running DLC task."""
from pathlib import Path
import os,sys,json,time,datetime,subprocess,uuid,fcntl,socket,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;POOL=Path('/mnt/workspace/compute-pool/pools/main')
def read(p):
    for attempt in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if attempt==7:raise
            time.sleep(min(3.,.2*2**attempt))
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');os.replace(q,p)
def done(ident):
    p=POOL/'results'/(ident+'.json')
    return p.exists() and read(p)['status']=='COMPLETE'
def phase_gate(m,part):
    cfg=read(m['config']);run=Path(cfg['workflow_root'])/('runs' if part=='A3' else 'scorers')/cfg['name']/'DSW'
    d=read(run/'COMPLETE.json');assert d['engineering_only']
    rows=[]
    for e in range(1,5):
        v=read(run/f'epoch{e}/COMPLETE.json');assert v['exposed']==(2 if part=='A3' else 64)
        assert v['trace'] and all(math.isfinite(t['loss']) and math.isfinite(t['gradient']) for t in v['trace'])
        assert any(t['gradient']>0 for t in v['trace'])
        rows.append(dict(epoch=e,exposure=v['exposed'],finite_nonzero_gradient=True))
    p=ROOT/'acceptance'/m['slug']/(part+'_DSW_V1.json')
    assert not p.exists();write(p,dict(status='PASS_RANDOM_DIFF_A3_SINGLE_CARD_UPDATE' if part=='A3' else 'PASS_RANDOM_DIFF_SCORER_SINGLE_CARD_UPDATE',time=stamp(),
        config=m['config'],own_actual_candidate_labels=True,rows=rows,not_formal_or_multicard_acceptance=True))
    print('B16_S255_RANDOM_D48_DSW_UPDATE_ACCEPTED',m['slug'],part,flush=True)

def main():
    graph=read(ROOT/'resources/TASK_GRAPH_V1.json');models=graph['models'];last={};early={m['slug'] for m in models if (ROOT/'acceptance'/m['slug']/'EARLY_A3_V1.json').exists()};feedback_early={m['slug'] for m in models if (ROOT/'acceptance'/m['slug']/'EARLY_FEEDBACK_V1.json').exists()};child=None;handle=None;lock=None
    try:
        while True:
            changes={}
            for ident in graph['tasks']:
                p=POOL/'results'/(ident+'.json');status=read(p)['status'] if p.exists() else ('RUNNING' if (POOL/'claims'/ident/'STARTED.json').exists() else 'WAITING')
                if last.get(ident)!=status:changes[ident]=status
                last[ident]=status
                if status in ['FAILED','INVALID','LOST']:raise RuntimeError(('public_task_failed',ident,status))
            if changes:print('B16_S255_RANDOM_D48_TASK_CHANGES '+json.dumps(dict(time=stamp(),changes=changes)),flush=True)
            if child is not None and child.poll() is not None:
                assert child.returncode==0,('DSW_child_failed',active[0]['slug'],active[1])
                handle.close();handle=None;lock.close();lock=None;phase_gate(*active);child=None
            for m in models:
                if m['slug'] not in feedback_early:
                    starts=[POOL/'claims'/t/'STARTED.json' for t in m['feedback_tasks']]
                    starts=[p for p in starts if p.exists()]
                    if starts:
                        started=min(datetime.datetime.fromisoformat(read(p)['time']).timestamp() for p in starts)
                        elapsed=time.time()-started
                        if elapsed>=300 or any(done(t) for t in m['feedback_tasks']):
                            folder=Path(m['folder'])/'K32/formal/cases';cases=[]
                            for sub in folder.iterdir():
                                if (sub/'COMPLETE.json').exists():cases.append(sub/'COMPLETE.json')
                                if len(cases)==4:break
                            assert len(cases)==4,('insufficient_written_prefix',m['slug'],elapsed,len(cases))
                            lib=read(m['library']);bias=np.load(lib['artifact']['path'])['delta'];checked=[]
                            for p in cases:
                                d=read(p);z=np.load(d['arrays']['path'])
                                assert z['trajectories'].shape==(1,33,5,8,3)
                                assert np.array_equal(z['delta'][0],bias)
                                assert np.isfinite(z['terms']).all() and np.isfinite(z['components']).all()
                                checked.append(dict(case=str(p),token=d['token']))
                            write(ROOT/'acceptance'/m['slug']/'EARLY_FEEDBACK_V1.json',dict(status='PASS_S255_RANDOM_D48_FIRST_FORMAL_FEEDBACK_CONTENT',time=stamp(),elapsed_seconds=elapsed,checked=checked,actual_33_candidates_five_noises=True))
                            feedback_early.add(m['slug']);print('B16_S255_RANDOM_D48_SCIENTIFIC_FEEDBACK_EARLY_PASS',m['slug'],elapsed,flush=True)
                cfg=read(m['config']);run=Path(cfg['workflow_root'])/'runs'/cfg['name']/'formal';p=run/'epoch1/LIVE.json'
                if m['slug'] not in early and p.exists():
                    v=read(p);end=(run/'COMPLETE.json').exists()
                    if v['seconds']>=300 or end:
                        assert v['calls']==3 and v['total']==1024 and math.isfinite(v['loss']) and v['gradient']>0
                        write(ROOT/'acceptance'/m['slug']/'EARLY_A3_V1.json',dict(status='PASS_S255_RANDOM_D48_FORMAL_A3_PROGRESS',time=stamp(),live_snapshot=v,completed_course=end))
                        early.add(m['slug']);print('B16_S255_RANDOM_D48_SCIENTIFIC_EARLY_PASS',m['slug'],v['step'],flush=True)
            if child is None:
                for m in models:
                    for part,ready in [('A3',done(m['teacher_task'])),('F',done(m['prediction_task']) and done(m['source_accept_task']))]:
                        proof=ROOT/'acceptance'/m['slug']/(part+'_DSW_V1.json')
                        if proof.exists() or not ready:continue
                        lp=B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock';lock=lp.open('a+')
                        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:lock.close();lock=None;continue
                        cfg=read(m['config']);env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                        if part=='A3':
                            small=ROOT/'configs'/(m['slug']+'_A3_DSW_batch2.json')
                            if not small.exists():write(small,dict(cfg,global_batch=2,engineering_DSW_only_batch_change=True,formal_configuration=m['config']))
                            argv=[sys.executable,'-u','-B',str(ROOT/'code/measured_train_job_v1.py'),'train','--config',str(small),'--scope','DSW','--steps','1','--single']
                        else:
                            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
                            env.update(MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),PYTHONPATH=str(B16/'frozen/train_v1'))
                            argv=[sys.executable,'-u','-B',str(ROOT/'code/measured_kernel_v1.py'),'--kernel',str(B16/'code/score_ddp.py'),'--config',m['config'],'--scope','DSW','--prediction-scope','formal','--steps','1','--rank','0','--world','1']
                        log=ROOT/'logs'/(m['slug']+'_'+part+'_DSW_controller.log');log.parent.mkdir(parents=True,exist_ok=True);handle=log.open('x')
                        child=subprocess.Popen(argv,env=env,stdout=handle,stderr=subprocess.STDOUT);active=(m,part)
                        print('B16_S255_RANDOM_D48_DSW_UPDATE_STARTED',m['slug'],part,child.pid,flush=True);break
                    if child is not None:break
            all_done=all(done(m['final_task']) for m in models)
            write(ROOT/'resources/monitor/LIVE.json',dict(status='ACTIVE_HIGHEST_PRIORITY_S255_RANDOM_D48_WORKFLOWS',pid=os.getpid(),time=stamp(),
                completed_final_models=sum(done(m['final_task']) for m in models),models=3,DSW_child_pid=child.pid if child else None))
            if all_done:
                result=subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/finalize_numeric_v2.py')],check=True)
                print('B16_S255_RANDOM_D48_ALL_FULL_ACCEPTED',flush=True);return
            time.sleep(60)
    finally:
        if child is not None and child.poll() is None:child.terminate();child.wait(timeout=60)
        if handle is not None:handle.close()
        if lock is not None:lock.close()
if __name__=='__main__':main()
