"""Short cached-G probe for the actual P3 kernel, separate from raw-prefix G."""
from b21_native_setup_v1 import *


def main():
    native_setup('cached_G_short_flops')
    import torch,numpy as np
    from b13_il_library import Inputs,head
    from b10_driver_teacher import sample_chain
    from b21_flop_counter_v3 import CounterMode
    sys.path.insert(0,str(ROOT/'frozen/feedback_v1'))
    from b16_cross_kv import CrossKV
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    physical=read(ROOT/'resources/PHYSICAL_INPUTS_V1.json');index=read(NV/'resources/DATA.json')['indices']['TRAIN'][0]
    token=read(physical['cases']['path'])['cases'][index]['token'];data=Inputs(physical['driver_conditions']['path']).one(index)
    model=head();z=torch.tensor(data['z'],device='cuda')[None];aux=torch.tensor(data['aux'],device='cuda')[None]
    with torch.no_grad():sample_chain(model,z,aux,token,noise=0)
    cache=CrossKV(model);rows=[]
    with torch.no_grad(),torch._dynamo.config.patch(disable=True):
        for enabled in [False,True]:
            cache.begin(enabled)
            with CounterMode() as counter:states,plan=sample_chain(model,z,aux,token,noise=0)
            hits=cache.hits;cache.end()
            rows.append(dict(cached=enabled,cache_hits=hits,counts=counter.result()))
            if not enabled:reference=(states.clone(),plan.clone())
            else:
                assert torch.equal(states,reference[0]) and torch.equal(plan,reference[1])
    assert rows[1]['cache_hits']>0
    save(ROOT/'engineering/CACHED_G_FLOPS_DSW_V1.json',dict(
        status='COMPLETE_B21_CACHED_NATIVE_G_SHORT_FLOPS_WITH_EXACT_OUTPUT_PARITY',time=stamp(),index=index,
        rows=rows,shapes=dict(z=list(z.shape),aux=list(aux.shape)),
        cached_applies_only_within_each_G5=True,outputs_bit_exact=True,
        MAC_counts_as_two_FLOPs=True,not_hardware_measurement=True,short_probe_not_formal_work=True))
    print('B21_CACHED_G_FLOPS_READY',[(r['cached'],r['cache_hits'],r['counts']['registered_kernel_FLOPs']) for r in rows],flush=True)


if __name__=='__main__':main()
