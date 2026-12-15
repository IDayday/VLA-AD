"""Unchanged A3 training and prediction kernels, private new-Base context."""
from b19_common import *
import argparse,subprocess
CODE=ROOT/'frozen/workflow_v1'

def main(a):
    cfg=read(a.config);branch=cfg['posttrained_base_branch'];root=branch_root(branch)
    for row in read(ROOT/'resources/WORKFLOW_RUNTIME_BUILD_V1.json')['files'].values():assert ref(row['path'])==row
    env=dict(os.environ,B19_BRANCH=branch,PYTHONPATH=os.pathsep.join([str(CODE),str(ROOT/'code')]))
    if a.action=='train':
        argv=[sys.executable,'-u','-B',str(ROOT/'code/b19_measured_a3_launch_v1.py'),'launch','--config',a.config,'--scope',a.scope]
        if a.steps:argv+=['--steps',str(a.steps)]
        final=root/'workflow/runs'/cfg['name']/a.scope/'COMPLETE.json'
    elif a.action=='predict':
        argv=[sys.executable,'-u','-B',str(CODE/'b13_v1_prediction.py'),'pool','--config',a.config,'--scope',a.scope,'--training-scope',a.scope]
        if a.small:argv+=['--small']
        final=root/'workflow/predictions'/cfg['name']/a.scope/'COMPLETE.json'
    else:
        argv=[sys.executable,'-u','-B',str(ROOT/'code/b19_measured_kernel_v1.py'),'--kernel',str(CODE/'b13_il_score.py'),'--config',a.config,'--scope',a.scope,'--prediction-scope',a.scope]
        if a.steps:argv+=['--steps',str(a.steps)]
        # Exact accepted F kernel is single-device. Other slots are not used for additional seeds.
        env['CUDA_VISIBLE_DEVICES']=os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]
        final=root/'workflow/scorers'/cfg['name']/a.scope/'COMPLETE.json'
    folder=root/'workflow/logs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
    log=(folder/f'{a.scope}_{a.action}.log').open('x');child=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        while child.poll() is None:
            if a.action=='train':
                total=4*(a.steps or 1024);done=0
                for epoch in range(1,5):
                    base=final.parent/f'epoch{epoch}'
                    if (base/'COMPLETE.json').exists():done+=a.steps or 1024
                    elif (base/'LIVE.json').exists():done+=read(base/'LIVE.json')['step']
            elif a.action=='predict':
                total=48 if a.small else 115434;done=0
                for rank in range(16):
                    base=final.parent/f'rank{rank:02d}'
                    if (base/'COMPLETE.json').exists():done+=read(base/'COMPLETE.json')['scenes']
                    elif (base/'LIVE.json').exists():done+=read(base/'LIVE.json')['done']
            else:
                total=4*1341;done=0
                if (final.parent/'LIVE.json').exists():
                    d=read(final.parent/'LIVE.json');done=(d['epoch']-1)*1341+d['step']
            progress(min(done,total),total,'b19_'+a.action+'_'+branch);time.sleep(15)
        assert child.returncode==0,(argv,str(folder))
        assert final.exists();progress(total,total,'b19_'+a.action+'_'+branch)
    finally:
        if child.poll() is None:child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
        log.close()
    print('B19_WORKFLOW_STAGE_COMPLETE',branch,a.action,a.scope,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','predict','score']);p.add_argument('--config',required=True)
    p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);p.add_argument('--small',action='store_true');main(p.parse_args())
