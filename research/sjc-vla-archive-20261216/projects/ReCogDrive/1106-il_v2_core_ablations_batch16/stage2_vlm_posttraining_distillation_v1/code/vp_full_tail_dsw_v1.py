"""Locked one-card full-language optimizer restore before a formal decay tail."""
from vp_common_v2 import *
import fcntl,subprocess

def main():
    exp='S241';tailpath=ROOT/'configs/conditional_tails/S241_TAIL_V1.json';tail=read(tailpath)
    previous=Path(tail['predecessor_weights']['path']);log=ROOT/'engineering/full_language_tail_dsw_v1/S241.log'
    log.parent.mkdir(parents=True,exist_ok=True);began=time.monotonic()
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('full_language_tail_dsw_v1');import torch
        command=[sys.executable,'-u','-B',str(ROOT/'code/vp_train_tail_v1.py'),'rank',
            '--experiment',exp,'--scope','full_tail_dsw_v1','--segment','6','--steps','1','--rank','0','--world','1',
            '--previous',str(previous),'--tail-config',str(tailpath)]
        print('FULL_LANGUAGE_TAIL_DSW_STARTED',exp,flush=True)
        with log.open('x') as output:
            p=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'))
        assert p.returncode==0,(p.returncode,str(log))
        folder=ROOT/'runs'/exp/'full_tail_dsw_v1/segment06';d=read(folder/'COMPLETE.json')
        assert d['world']==1 and d['steps']==1 and d['completed_updates']==8047 and d['engineering_only']
        assert d['rank_statistics'][0]['actual_updates']==1 and d['rank_statistics'][0]['exposure']['total']==64
        assert d['trace'][0]['language_gradient']>0 and abs(d['trace'][0]['lr_factor']-.1)<1e-12
        before=torch.load(previous,map_location='cpu',weights_only=False)
        steps0=sorted({int(v['step']) for v in before['optimizer']['state'].values()});count0=len(before['optimizer']['state'])
        h=hashlib.sha256()
        for n,v in before['actor'].items():h.update(n.encode());h.update(v.contiguous().view(torch.uint8).numpy().tobytes())
        actor0=h.hexdigest();del before
        after=torch.load(folder/'weights.pt',map_location='cpu',weights_only=False)
        steps1=sorted({int(v['step']) for v in after['optimizer']['state'].values()});count1=len(after['optimizer']['state'])
        assert steps0==[8046] and steps1==[8047] and count0==count1>0
        assert actor0!=after['actor_digest'];assert after['completed_updates']==8047
        manifest=read(folder/'INITIALIZATION.json')['manifest'];assert manifest['trainable_parameters']==1310930816
        del after
        save(ROOT/'acceptance/FULL_LANGUAGE_TAIL_DSW_V1.json',dict(status='PASS_FULL_LANGUAGE_TAIL_DSW_STATE_RESTORE',
            experiment=exp,world=1,not_actual16_acceptance=True,actual_updates=1,global_exposures=64,
            optimizer_steps_before=steps0,optimizer_steps_after=steps1,optimizer_state_count=count1,
            positive_language_gradient=d['trace'][0]['language_gradient'],learning_rate_factor=.1,
            actor_changed=True,trainable_parameters=manifest['trainable_parameters'],source=ref(folder/'COMPLETE.json'),
            tail_config=ref(tailpath),trainer=ref(ROOT/'code/vp_train_tail_v1.py'),log=ref(log),
            wall_seconds_including_lock_wait_and_state_check=time.monotonic()-began,time=stamp()))
        print('FULL_LANGUAGE_TAIL_DSW_ACCEPTED',exp,flush=True)

if __name__=='__main__':main()
