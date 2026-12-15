"""Matched extra-BCE scorer training on a real synchronous sixteen-card group."""
from s215_common_v1 import *
import argparse,socket,subprocess
def main(a):
    cfg=read(a.config);devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/a.scope
    if not a.steps:
        assert read(cfg['extra_inputs_proof'])['status']=='READY_MATCHED_REAL_AND_SYNTHETIC_F_EXTRA_INPUTS'
        assert read(run.parent/'real16_gate_v1/COMPLETE.json')['engineering_only']
    out=ROOT/'S217_score_aux/launches'/cfg['name']/a.scope;out.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(out/f'rank{rank:02d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(ROOT/'code/s217_extra_score_v1.py'),'--config',a.config,
                '--scope',a.scope,'--rank',str(rank),'--world','16','--steps',str(a.steps)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),PYTHONDONTWRITEBYTECODE='1')
            jobs.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log))
        while any(p.poll() is None for p,_ in jobs):
            assert all(p.poll() in [None,0] for p,_ in jobs),[p.poll() for p,_ in jobs]
            live=run/'LIVE.json';done=0;total=4*(a.steps or 1341)
            if live.exists():
                v=read(live);done=(v['epoch']-1)*(a.steps or 1341)+min(v['step']+1,a.steps or 1341)
            progress(done,total,'S217_matched_extra_'+cfg['extra_kind']);time.sleep(15)
        assert all(p.returncode==0 for p,_ in jobs)
        assert read(run/'COMPLETE.json')['no_A3_training']
        save(out/'COMPLETE.json',dict(status='COMPLETE_S217_EXTRA_F_ACTUAL16',world=16,result=ref(run/'COMPLETE.json')))
    finally:
        for p,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,log in jobs:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            log.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);main(p.parse_args())
