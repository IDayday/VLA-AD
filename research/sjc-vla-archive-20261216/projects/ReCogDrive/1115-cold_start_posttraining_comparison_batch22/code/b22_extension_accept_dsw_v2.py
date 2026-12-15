"""Separate resume errors from ordinary accelerator training roundoff."""
from b22_common_v1 import *
import fcntl

def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('extension_accept_dsw_v2')
        import torch,numpy as np
        from b22_original_v3 import load_head
        from b22_evaluate_v1 import restore
        from b22_model_v1 import Reader
        from b10_driver_teacher import sample_chain
        torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        run=ROOT/'runs/B22-SFT-NAT/EXTENSION_DSW_V1';records=[read(run/s/'LATEST.json') for s in ['DSW_EXT_CONTROL','DSW_EXT_SPLIT','DSW_EXT_REPEAT']]
        states=[torch.load(r['weights']['path'],map_location='cpu',weights_only=False,mmap=True) for r in records]
        a,b,c=states
        error=lambda left,right:max(float((left['actor'][k]-right['actor'][k]).abs().max()) for k in left['actor'])
        resume,error_repeat=error(a,b),error(a,c)
        assert resume<=max(2*error_repeat,2e-7) and resume<2e-6
        moment_errors={}
        for field in ['exp_avg','exp_avg_sq','step']:
            diff=lambda x,y:max(float((v[field]-y['optimizer']['state'][k][field]).abs().max()) for k,v in x['optimizer']['state'].items())
            e,r=diff(a,b),diff(a,c);assert e<=max(2*r,1e-10)
            moment_errors[field]=dict(resume_max=e,uninterrupted_repeat_max=r)
        assert a['optimizer']['param_groups']==b['optimizer']['param_groups']
        assert a['scheduler']==b['scheduler'] and a['scaler']==b['scaler'] and a['sampling']==b['sampling']
        for key in ['torch','cuda']:assert torch.equal(a['rank_rng'][0][key],b['rank_rng'][0][key])
        assert np.array_equal(a['rank_rng'][0]['numpy'][1],b['rank_rng'][0]['numpy'][1])
        assert a['rank_rng'][0]['python']==b['rank_rng'][0]['python']
        reader=Reader('B22-SFT-NAT',engineering=ROOT/'engineering/training_inputs_v1/COMPLETE.json');ids=[1,2]
        head=load_head();outputs=[]
        for record in records:
            restore(head,record['weights']);plans=[]
            for i in ids:
                item=reader.one(i);z=torch.from_numpy(item['z'])[None].cuda();aux=torch.from_numpy(item['aux'])[None].cuda()
                with torch.no_grad():plans.extend(sample_chain(head,z,aux,reader.meta['rows'][i]['token'],noise=n)[1].float().cpu().numpy() for n in range(5))
            outputs.append(np.asarray(plans))
        traj_resume=float(np.max(np.abs(outputs[0]-outputs[1])));traj_repeat=float(np.max(np.abs(outputs[0]-outputs[2])))
        assert traj_resume<=max(2*traj_repeat,1e-5)
        save(ROOT/'acceptance/LOW_LR_EXTENSION_RESUME_DSW_V2.json',dict(status='PASS_B22_LR_CONTINUATION_STATE_WITH_MEASURED_ACCELERATOR_ROUNDOFF',time=stamp(),
            original_strict_bitwise_gate_failed=True,original_failure_retained=True,
            resume_actor_max=resume,uninterrupted_repeat_actor_max=error_repeat,moment_errors=moment_errors,
            RNG_scaler_sampling_and_LR_identical=True,optimizer_step_count_identical=True,
            resume_trajectory_max_m=traj_resume,uninterrupted_repeat_trajectory_max_m=traj_repeat,
            trajectory_cases=2,noises=5,small_engineering_panel_not_full_TEST_equality=True,
            interpretation='resume differences no greater than ordinary same-seed uninterrupted rerun variability; not bitwise deterministic training',
            sources=[r['weights'] for r in records],single_GPU=True,global_batch_engineering_override=2,
            not_a_formal16_throughput_measurement=True,TEST_used=False))
        print('B22_LOW_LR_STATE_ACCEPTED_WITH_MEASURED_ROUNDOFF',resume,error_repeat,traj_resume,traj_repeat,flush=True)

if __name__=='__main__':main()
