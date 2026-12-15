"""Functional raw-image parity for direct A3 driving and native G prefix reuse."""
from pathlib import Path
import socket
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save
from actual_runtime_DSW_v1 import setup

ROOT=Path(__file__).resolve().parents[1]

def main():
    setup()
    import torch
    from preview_action_runtime_v1 import Runtime,payload
    from b10_driver_teacher import random_stream,sample_chain
    from native_prefix3_v2 import trace
    assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
    baseline=read(ROOT.parent/'resources/NEW_BASELINE.json')
    entry=dict(label='FrozenMainPreviewDirectControl',Base_only=False,config=baseline['config'],
               auxiliary=baseline['auxiliary'],scorer=baseline['scorer'])
    protocol=read(ROOT.parent.parent/'1106-il_v2_k32_cross_benchmark_evaluation/deployment_final_v2/PROTOCOL.json')
    cases=protocol['cases'][:2]
    source=read(ROOT/'cache/S210_211_A_direct/INPUTS.json')
    prediction=np.load(source['S0_artifact']['path'])['trajectories']
    choices=np.load(source['choices']['path'])
    records=[]
    for mode in ['A_BASE','A_SELECTED','G_PREFIX3']:
        runtime=Runtime(entry,mode)
        try:
            for case in cases:
                index=int(case['index'])
                result=runtime.run(payload(case),keep=True,output_noise=0)
                choice=result['choice']
                assert choice==(0 if mode=='A_BASE' else choices[index]) if mode!='G_PREFIX3' else 0<=choice<33
                if mode!='G_PREFIX3':
                    expected=prediction[index,choice]
                    error=float(abs(np.asarray(result['trajectory'])-expected).max())
                    assert error<2e-4
                    assert result['original_G_final_calls']==0
                    records.append(dict(mode=mode,index=index,choice=choice,max_error=error,raw_inputs=True))
                else:
                    z=runtime.last['z'].cuda();mask=runtime.last['mask'].cuda();aux=runtime.last['aux'].cuda()
                    delta=runtime.last['delta'].cuda();edited=z+mask[0][None,:,None].float()*delta[0,:,None]
                    initial,increments=random_stream(case['token'],noise=0)
                    draws=torch.cat([initial,*increments],0)
                    with torch.no_grad():
                        states=trace(runtime.core.head,edited[choice:choice+1],aux,draws,5)
                        expected=runtime.core.head.denorm_odo(states[-1])[0].cpu().numpy()
                        x3error=float(abs(states[3][0].cpu()-runtime.last['x3'][choice]).max())
                    error=float(abs(np.asarray(result['trajectory'])-expected).max())
                    assert error<2e-4 and x3error<2e-4
                    assert result['actual_original_G_prefix_reused']
                    records.append(dict(mode=mode,index=index,choice=choice,max_error=error,x3_error=x3error,
                        original_G_prefix_only=True,prototype_F_not_S212_trained=True))
        finally:runtime.pool.shutdown(wait=True)
        del runtime
        torch.cuda.empty_cache()
    save(ROOT/'resources/PREVIEW_RAW_RUNTIME_DSW_V1.json',dict(
        status='PASS_B16_DIRECT_A_AND_NATIVE_PREFIX_RAW_RUNTIME_DSW',records=records,
        baseline=ref(ROOT.parent/'resources/NEW_BASELINE.json'),
        S212_F_prototype_only=True,no_deployment_latency_conclusion=True,
        full_raw_choice_trajectory_and_true_ePDMS_acceptance_still_required=True))
    print('DIRECT_A_AND_NATIVE_G_PREFIX_RAW_DSW_PASS',flush=True)

if __name__=='__main__':main()
