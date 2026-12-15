"""DSW-only batch-layout diagnosis, without changing trajectories or tolerance."""
from pathlib import Path
import fcntl
import os
import socket
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]

def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    with (ROOT/'runtime/DSW_SINGLE_GPU.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        from actual_runtime_DSW_v1 import setup
        setup()
        import torch
        from preview_action_runtime_v2 import Runtime,payload
        protocol=read(ROOT/'deployment/S210_A_BASE/PROTOCOL.json')
        runtime=Runtime(protocol['entries'][0],protocol['mode'])
        reference=np.load(protocol['reference_validation']['path'])
        lookup={int(index):j for j,index in enumerate(reference['indices'])}
        cases={int(row['index']):row for row in protocol['cases']}
        rows=[]
        try:
            original=runtime.core.model.forward
            for size in [1,2,4,8,16,33,66]:
                def padded(value, size=size):
                    expanded=dict(value)
                    expanded['delta']=value['delta'].expand(-1,size,-1).contiguous()
                    result=original(expanded)
                    return dict(trajectory=result['trajectory'][:,:1])
                runtime.core.model.forward=padded
                for index in [105706,103660]:
                    if index not in cases:continue
                    actual=runtime.run(payload(cases[index]),variant='fast_cached',output_noise=0)
                    value=np.asarray(actual['trajectory'],np.float32)
                    error=float(abs(value-reference['trajectory'][lookup[index],0]).max())
                    rows.append(dict(index=index,noise=0,scalar_replicas=size,choice=actual['choice'],maximum_trajectory_error=error))
                    print(rows[-1],flush=True)
            runtime.core.model.forward=original
            save(ROOT/'resources/S210_RAW_BATCH_LAYOUT_DIAGNOSIS_V1.json',dict(
                status='COMPLETE_DSW_BASE_A3_BATCH_LAYOUT_DIAGNOSTIC',rows=rows,
                source=ref(ROOT/'deployment/S210_A_BASE/PROTOCOL.json'),
                existing_sources_and_tolerances_unchanged=True))
        finally:runtime.pool.shutdown(wait=True)

if __name__=='__main__':main()
