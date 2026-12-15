"""Raw-image prototype parity before timing-only N selection; no Base TEST score."""
from pathlib import Path
import os
import socket
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path.insert(0,str(B16/'frozen/train_v1'))


def setup():
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('actual_raw_prototype')
    sys.path[:0]=['/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit',str(ROOT/'code')]
    import torch
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def entry():
    cp=ROOT/'configs/S2_01_ACTUAL_FIXED.json';cfg=read(cp)
    run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal';selected=read(run/'SELECTION.json')
    return dict(label='NativeActualFrontMatchedFPrototype',config=ref(cp),
                scorer=ref(run/f'epoch{selected["epoch"]}/weights.pt'),Base_only=False)


def main():
    setup()
    import torch
    from actual_candidate_runtime_v1 import Runtime,payload
    from b10_driver_teacher import sample_chain,random_stream
    assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
    B=ROOT.parent.parent/'1102-repair_framework_consolidation_batch13'
    panel=read(B/'stage7_deployment/PROTOCOL.json');case=panel['cases'][0]
    runtime=Runtime(entry(),base_sampling=True,count=33,per_execution=True)
    tests=[]
    try:
        for n in [0,4]:
            record=runtime.run(payload(case),keep=True,output_noise=n)
            assert record['candidates']==33 and record['zero_intervention'] and record['no_A_loaded']
            actual=runtime.last_actual_plans.numpy();z=runtime.last['z'].cuda();aux=runtime.last['aux'].cuda()
            errors=[]
            with torch.no_grad():
                for k in [0,1,16,32]:
                    index=n if k==0 else 1000003+32*n+k-1
                    initial,increments=random_stream(case['token'],noise=index)
                    draws=runtime.original_noise(case['token'],index)
                    assert torch.equal(draws,torch.cat([initial,*increments],0))
                    expected=sample_chain(runtime.head,z,aux,case['token'],noise=index)[1].cpu().numpy()
                    error=float(abs(expected-actual[k]).max());assert error<2e-4
                    errors.append(dict(candidate=k,noise_stream_index=index,max_trajectory_error=error,random_draws_byte_exact=True))
            tests.append(dict(noise=n,checks=errors,choice=record['choice'],raw_images_recomputed=True))
        runtime.set_count(4);runtime.force_scalar=True
        result=runtime.run(payload(case),keep=True,output_noise=0)
        assert result['candidates']==4 and runtime.last_actual_plans.shape==(4,8,3)
        save(ROOT/'resources/ACTUAL_BASE_RAW_PROTOTYPE_DSW_V1.json',dict(
            status='PASS_S2_ACTUAL_BASE_RAW_PROTOTYPE_DSW',entry=entry(),tests=tests,
            scalar_fallback_works=True,Base_condition_identical_KV_sharing=True,
            native_independent_noise_mapping_preserved=True,
            prototype_F_not_Base_trained=True,only_for_timing_N_not_quality=True,
            full_candidate_choice_and_true_v2_consistency_still_required_for_final_costs=True,
            not_a_DLC_latency_measurement=True))
        print('RAW_BASE_INDEPENDENT_CANDIDATE_AND_RNG_DSW_PASS',flush=True)
    finally:runtime.pool.shutdown(wait=True)


if __name__=='__main__':main()
