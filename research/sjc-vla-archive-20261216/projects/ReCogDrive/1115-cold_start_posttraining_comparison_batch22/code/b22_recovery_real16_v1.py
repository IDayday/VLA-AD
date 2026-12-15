"""Actual16 two updates + restart from rolling snapshot + one update, no candidate selection."""
from b22_common_v1 import *
import subprocess,math

def main():
    group='B22-GRPO-NAT';trial='RECOVERY_REAL16_V1';task=os.environ['COMPUTE_POOL_TASK'];records=[]
    for scope,target in [('RECOVERY_NODE_A',2),('RECOVERY_NODE_B',3)]:
        args=[sys.executable,'-u','-B',str(ROOT/'code/b22_train_v14.py'),'pool','--group',group,'--trial',trial,
            '--scope',scope,'--target',str(target),'--recovery-interval','1']
        if scope.endswith('_B'):
            source=read(ROOT/'runs'/group/trial/'RECOVERY_NODE_A/recovery/LATEST.json');assert source['completed_updates']==2
            args+=['--resume',source['weights']['path']]
        subprocess.run(args,check=True)
        records.append(ROOT/'runs'/group/trial/scope/'attempts'/task/'COMPLETE.json')
    a,b=[read(p) for p in records];assert a['world']==b['world']==16
    assert a['starting_update']==0 and a['completed_updates']==2 and b['starting_update']==2 and b['completed_updates']==3
    assert sum(r['valid_scene_exposures'] for d in [a,b] for r in d['ranks'])==192
    for d in [a,b]:
        assert len({r['physical_device'] for r in d['ranks']})==16
        assert all(r['frozen_modules_verified'] and all(math.isfinite(u['gradient']) for u in r['updates']) for r in d['ranks'])
    setup('actual16_recovery_acceptance')
    import torch,numpy as np
    recovery=read(ROOT/'runs'/group/trial/'RECOVERY_NODE_B/recovery/LATEST.json')
    assert recovery['completed_updates']==3 and recovery['recovery_only'] and not recovery['normal_validation_checkpoint']
    x=torch.load(recovery['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    y=torch.load(b['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    assert all(torch.equal(v,y['actor'][k]) for k,v in x['actor'].items())
    assert x['scheduler']==y['scheduler'] and x['scaler']==y['scaler'] and x['sampling']==y['sampling']
    for rank in range(16):
        for key in ['torch','cuda']:assert torch.equal(x['rank_rng'][rank][key],y['rank_rng'][rank][key])
        assert np.array_equal(x['rank_rng'][rank]['numpy'][1],y['rank_rng'][rank]['numpy'][1])
    for k,state in x['optimizer']['state'].items():
        for field,v in state.items():
            other=y['optimizer']['state'][k][field];assert torch.equal(v,other) if torch.is_tensor(v) else v==other
    normal=list((ROOT/'runs'/group/trial/'RECOVERY_NODE_B/checkpoints').glob('*.json'));assert len(normal)==1
    save(ROOT/'acceptance/ROLLING_RECOVERY_REAL16_V1.json',dict(status='PASS_B22_ACTUAL16_ROLLING_CHECKPOINT_RESTART_AND_UPDATE',time=stamp(),
        actual_devices=16,actual_updates=3,global_batch=64,valid_scene_exposures=192,
        initial_update=0,restarted_update=2,final_update=3,all_rank_RNG_scaler_sampling_restored=True,
        final_recovery_and_selection_weights_exact=True,final_optimizer_states_exact=True,
        reference_and_projection_frozen=True,no_scientific_TUNE_point_added=True,
        sources=[ref(p) for p in records],entry=ref(ROOT/'code/b22_train_v14.py'),engineering_only=True,
        cumulative_neural_cost_source=read(ROOT/'runs'/group/trial/'RECOVERY_NODE_B/LATEST.json')['cumulative_training_FLOPs']))
    print('B22_ACTUAL16_ROLLING_RECOVERY_RESTART_PASS',flush=True)

if __name__=='__main__':main()
