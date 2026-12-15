"""Own synchronous 16-GPU launcher; no node pinning and no stacked training."""
from s215_common_v1 import *
import argparse,socket,subprocess
EXTRA=ROOT/'S218_v2_component_alignment'
def main(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    if not a.steps:
        assert read(EXTRA/'labels_v2/merged/COMPLETE.json')['status']=='READY_S218_FULL_OFFICIAL_EXTRA_LABELS_AND_TRAIN_PRIORS'
        assert read(EXTRA/f'workflow/scorers/{a.mode}_S{a.seed}/real16_gate_v1/COMPLETE.json')['distributed_world']==16
    folder=EXTRA/'launches'/f'{a.mode}_S{a.seed}'/a.scope;folder.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    jobs=[]
    try:
        for rank,device in enumerate(devices):
            handle=(folder/f'rank{rank:02d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(ROOT/'code/s218_score_v2.py'),'--mode',a.mode,'--seed',str(a.seed),
                 '--scope',a.scope,'--rank',str(rank),'--world','16','--steps',str(a.steps)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),PYTHONDONTWRITEBYTECODE='1')
            jobs.append((subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT),handle,rank))
        while any(p.poll() is None for p,_,_ in jobs):
            errors=[dict(rank=r,returncode=p.returncode) for p,_,r in jobs if p.poll() not in [None,0]]
            if errors:raise RuntimeError(errors)
            live=EXTRA/f'workflow/scorers/{a.mode}_S{a.seed}/{a.scope}/LIVE.json';total=4*(a.steps or 1341);done=0
            if live.exists():
                v=read(live);done=(v['epoch']-1)*(a.steps or 1341)+min(v['step']+1,a.steps or 1341)
            progress(done,total,'S218_'+a.mode+'_F_matched_training');time.sleep(15)
        assert all(p.returncode==0 for p,_,_ in jobs),[(r,p.returncode) for p,_,r in jobs]
        result=EXTRA/f'workflow/scorers/{a.mode}_S{a.seed}/{a.scope}/COMPLETE.json';assert read(result)['distributed_world']==16
        save(folder/'COMPLETE.json',dict(status='COMPLETE_S218_SYNCHRONOUS_ACTUAL16_TRAINING',result=ref(result),world=16))
    finally:
        for child,_,_ in jobs:
            if child.poll() is None:child.terminate()
        for child,handle,_ in jobs:
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            handle.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['AUX8','JOINT8'],required=True);p.add_argument('--seed',type=int,default=20261027)
    p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);main(p.parse_args())
