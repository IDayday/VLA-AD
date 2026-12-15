"""Rolling recovery replay on DSW; no extra scientific selection checkpoint."""
from b22_common_v1 import *
import fcntl,subprocess

def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        group='B22-GRPO-NAT';trial='RECOVERY_DSW_V1'
        cfg=dict(read(ROOT/'configs'/group/'LR1_R8.json'),trial=trial,global_batch=2,updates_per_epoch=1,target_updates=3,
            checkpoints=[3],reward_processes_per_rank=2,engineering_only=True)
        config=ROOT/'configs'/group/(trial+'.json')
        if not config.exists():save(config,cfg)
        records=[]
        for scope,target,interval,ident in [('DSW_REC_CONTROL',3,0,'b22_REC_DSW_control_v1'),('DSW_REC_SPLIT',2,1,'b22_REC_DSW_splitA_v1'),('DSW_REC_SPLIT',3,1,'b22_REC_DSW_splitB_v1')]:
            args=[sys.executable,'-u','-B',str(ROOT/'code/b22_train_v14.py'),'rank','--group',group,'--trial',trial,'--scope',scope,
                '--world','1','--target',str(target),'--recovery-interval',str(interval)]
            if ident.endswith('splitB_v1'):args+=['--resume',read(ROOT/'runs'/group/trial/scope/'recovery/LATEST.json')['weights']['path']]
            log=ROOT/'resources'/(ident+'.log')
            with log.open('x') as f:subprocess.run(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',COMPUTE_POOL_TASK=ident,PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT,check=True)
            records.append(ROOT/'runs'/group/trial/scope/'attempts'/ident/'COMPLETE.json')
        setup('recovery_DSW_acceptance')
        import torch,numpy as np
        a,b=[torch.load(read(p)['weights']['path'],map_location='cpu',weights_only=False,mmap=True) for p in [records[0],records[-1]]]
        error=max(float((a['actor'][k]-b['actor'][k]).abs().max()) for k in a['actor']);assert error<2e-6,error
        assert a['completed_updates']==b['completed_updates']==3 and a['sampling']==b['sampling'] and a['scheduler']==b['scheduler'] and a['scaler']==b['scaler']
        for key in ['torch','cuda']:assert torch.equal(a['rank_rng'][0][key],b['rank_rng'][0][key])
        assert np.array_equal(a['rank_rng'][0]['numpy'][1],b['rank_rng'][0]['numpy'][1])
        assert a['rank_rng'][0]['python']==b['rank_rng'][0]['python']
        assert a['rank_call_counts']==b['rank_call_counts']
        run=ROOT/'runs'/group/trial/'DSW_REC_SPLIT'
        for task in ['b22_REC_DSW_splitA_v1','b22_REC_DSW_splitB_v1']:assert len(list((run/'recovery').glob('SLOT*_'+task+'.pt')))<=2
        end=read(run/'recovery/LATEST.json');assert end['recovery_only'] and not end['normal_validation_checkpoint']
        save(ROOT/'acceptance/ROLLING_RECOVERY_DSW_V1.json',dict(status='PASS_B22_ROLLING_RECOVERY_REPLAY_DSW',time=stamp(),
            actual_GPU_count=1,global_batch_engineering_override=2,actor_maximum_replay_error=error,
            RNG_scaler_sampling_and_schedule_exact=True,cumulative_call_counters_exact=True,
            two_temporary_slots_per_task=True,no_extra_scientific_selection_points=True,
            sources=[ref(p) for p in records],entry=ref(ROOT/'code/b22_train_v14.py')))
        print('B22_ROLLING_RECOVERY_DSW_REPLAY_PASS',error,flush=True)

if __name__=='__main__':main()
