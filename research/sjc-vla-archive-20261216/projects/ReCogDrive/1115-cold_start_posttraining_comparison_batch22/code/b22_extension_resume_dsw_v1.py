"""Test declared lower-LR continuation without resetting optimizer/RNG/sampler."""
from b22_common_v1 import *
import fcntl,subprocess

def main():
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    group='B22-SFT-NAT';trial='EXTENSION_DSW_V1'
    cfg=dict(read(ROOT/'configs'/group/'LR1_R8.json'),trial=trial,global_batch=2,updates_per_epoch=1,
        schedule_updates=1,target_updates=3,checkpoints=[1,2,3],search_only=False,engineering_only=True)
    config=ROOT/'configs'/group/(trial+'.json')
    if not config.exists():save(config,cfg)
    spec=ROOT/'engineering/EXTENSION_SCHEDULE_DSW_V1.json'
    if not spec.exists():save(spec,dict(group=group,trial=trial,configuration=ref(config),preserve_optimizer_RNG_sampling=True,TEST_used=False,
        blocks=[dict(start_update=1,end_update=2,initial_LR_multiple=.03),dict(start_update=2,end_update=3,initial_LR_multiple=.01)]))
    outputs=[]
    for scope,target,ident in [('DSW_EXT_CONTROL',3,'b22_extension_DSW_control_v1'),('DSW_EXT_SPLIT',1,'b22_extension_DSW_splitA_v1'),('DSW_EXT_SPLIT',3,'b22_extension_DSW_splitB_v1')]:
        log=ROOT/'resources'/(ident+'.log')
        with log.open('x') as f:
            result=subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_train_v9.py'),'rank','--group',group,'--trial',trial,
                '--scope',scope,'--world','1','--target',str(target),'--extension-spec',str(spec)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',COMPUTE_POOL_TASK=ident,PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
        assert result.returncode==0,(ident,str(log))
        outputs.append(ROOT/'runs'/group/trial/scope/'attempts'/ident/'COMPLETE.json')
    setup('extension_resume_acceptance')
    import torch,numpy as np
    left=torch.load(read(outputs[0])['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    right=torch.load(read(outputs[-1])['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    maximum=max(float((left['actor'][k]-right['actor'][k]).abs().max()) for k in left['actor'])
    assert maximum==0.
    for key,value in left['optimizer']['state'].items():
        for field,v in value.items():
            other=right['optimizer']['state'][key][field]
            assert torch.equal(v,other) if torch.is_tensor(v) else v==other
    assert left['completed_updates']==right['completed_updates']==3 and left['sampling']==right['sampling']
    assert left['scheduler']==right['scheduler'] and left['scaler']==right['scaler']
    for key in ['torch','cuda']:assert torch.equal(left['rank_rng'][0][key],right['rank_rng'][0][key])
    assert np.array_equal(left['rank_rng'][0]['numpy'][1],right['rank_rng'][0]['numpy'][1])
    assert left['rank_rng'][0]['python']==right['rank_rng'][0]['python']
    save(ROOT/'acceptance/LOW_LR_EXTENSION_RESUME_DSW_V1.json',dict(status='PASS_B22_LOWER_LR_CONTINUATION_EXACT_RESUME',time=stamp(),
        actor_maximum_error=maximum,optimizer_and_scaler_identical=True,RNG_and_sampling_identical=True,
        single_GPU=True,global_batch_engineering_override=2,not_formal16_throughput=True,
        sources=[ref(p) for p in outputs],schedule=ref(spec)))
    print('B22_LOWER_LR_CONTINUATION_EXACT_RESUME_PASS',flush=True)

if __name__=='__main__':main()
