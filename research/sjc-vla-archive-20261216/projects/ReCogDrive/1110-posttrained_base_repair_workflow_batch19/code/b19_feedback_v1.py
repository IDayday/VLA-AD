"""Public resource accounting and disjoint teacher/rest partitions of exact feedback."""
from b19_common import *
import argparse,subprocess
CODE=ROOT/'frozen/workflow_v1'

def verify():
    d=read(ROOT/'resources/WORKFLOW_RUNTIME_BUILD_V1.json')
    for row in d['files'].values():assert ref(row['path'])==row

def main(a):
    verify();root=branch_root(a.branch)
    env=dict(os.environ,B19_BRANCH=a.branch,B19_FEEDBACK_SUBSET=a.subset,
        PYTHONPATH=os.pathsep.join([str(CODE),str(ROOT/'code')]))
    if a.action in ['merge','mixed_gate']:
        command=[sys.executable,'-u','-B',str(CODE/'b16_feedback_merge.py'),a.action]
        child=subprocess.Popen(command,env=env)
        try:
            while child.poll() is None:
                p=root/'feedback/K32/merged/v1/LIVE.json'
                if p.exists():d=read(p);progress(d['done'],d['total'],'b19_merge_'+a.branch)
                time.sleep(10)
            assert child.returncode==0
        finally:
            if child.poll() is None:child.terminate();child.wait()
        return
    if a.action=='DSW':
        import fcntl
        lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+')
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run([sys.executable,'-u','-B',str(CODE/'b16_feedback_worker.py'),'--scope','DSW'],env=env,check=True)
        return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    world=64 if a.scope=='real16' else a.world;offset=a.pool*64
    cases=read(root/'resources/FEEDBACK_CASES.json');count=128 if a.scope=='real16' else len(cases['teacher32']) if a.subset=='teacher' else 115434-len(cases['teacher32']) if a.subset=='rest' else 115434
    dest=root/f'feedback/K32/{a.scope}/launches'/os.environ['COMPUTE_POOL_TASK'];dest.mkdir(parents=True,exist_ok=False)
    jobs=[];total=sum(len(range(r,count,world)) for r in range(offset,offset+64))
    try:
        for j in range(64):
            rank=offset+j;device=devices[j%16];log=(dest/f'rank{rank:04d}.log').open('x')
            command=[sys.executable,'-u','-B',str(CODE/'b16_feedback_worker.py'),'--scope',a.scope,'--rank',str(rank),'--world',str(world)]
            jobs.append((subprocess.Popen(command,env=dict(env,CUDA_VISIBLE_DEVICES=device,K32_PHYSICAL_DEVICE=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
        while any(p.poll() is None for p,_,_ in jobs):
            bad=[dict(rank=r,rc=p.returncode) for p,_,r in jobs if p.poll() not in [None,0]]
            assert not bad,bad
            done=0
            for _,_,rank in jobs:
                path=root/f'feedback/K32/{a.scope}/workers/{a.subset}/rank{rank:03d}'
                if (path/'COMPLETE.json').exists():done+=read(path/'COMPLETE.json')['scenes']
                elif (path/'LIVE.json').exists():done+=read(path/'LIVE.json')['done']
            progress(min(done,total),total,'b19_feedback_'+a.branch+'_'+a.scope+'_'+a.subset)
            time.sleep(15)
        assert all(p.returncode==0 for p,_,_ in jobs)
        save(dest/'COMPLETE.json',dict(status='COMPLETE_B19_EXACT_FEEDBACK_PUBLIC_SHARD',scope=a.scope,
            subset=a.subset,pool=a.pool,world=world,devices=16,workers=64,scenes=total))
    finally:
        for p,_,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,f,_ in jobs:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            f.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['DSW','pool','merge','mixed_gate'])
    p.add_argument('--branch',required=True,choices=BRANCHES);p.add_argument('--scope',default='formal')
    p.add_argument('--subset',default='all',choices=['all','teacher','rest']);p.add_argument('--pool',type=int,default=0)
    p.add_argument('--world',type=int,default=768);main(p.parse_args())
