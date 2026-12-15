"""Repair short-probe compatibility only; reuse passed low-counter timing gate."""
from b21_native_setup_v1 import *

def main():
    native_setup('A_short_flops_v3')
    import torch,numpy as np
    from b13_v1_core import Data,make_model
    from b21_flop_counter_v3 import CounterMode
    old=read(ROOT/'engineering/A_DSW_PROFILE_V1.json')
    assert old['status']=='PASS_B21_A_DSW_NATIVE_GRADIENT_AND_COUNTER_OVERHEAD' and old['median_extra_fraction']<=.02
    torch.set_num_threads(1);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=core_config('B21_A_SHORT_FLOPS_V2');data=Data(cfg);ids=list(map(int,data.ids[:2]))
    e={k:v.cuda() for k,v in data.batch(ids).items()};model=make_model(cfg).cuda()
    params=[p for p in model.bridge.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==33742467
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.0001)
    # The production/timing graph remains compiled. Only this independent
    # FLOPs probe uses identical eager algebra to expose fused scalar kernels.
    with torch._dynamo.config.patch(disable=True):
        with CounterMode() as forward:
            output=model(e);loss=(16*(output['endpoints'][:,:,-1]-e['target']).square().mean((1,2,3))).mean()
        with CounterMode() as backward:loss.backward()
        with CounterMode() as optimizer:
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
    assert torch.isfinite(loss)
    rows={k:v.result() for k,v in [('forward',forward),('backward',backward),('optimizer',optimizer)]}
    assert rows['forward']['registered_kernel_FLOPs']>0 and rows['backward']['registered_kernel_FLOPs']>0
    save(ROOT/'engineering/A_DSW_FLOPS_V3.json',dict(status='COMPLETE_B21_A_SHORT_DISPATCH_FLOPS_PENDING_COVERAGE_AUDIT',time=stamp(),
        actual_main_kernel=True,config=cfg,indices=ids,shapes={k:list(v.shape) for k,v in e.items()},
        phases=rows,parameters=33742467,overhead_source=ref(ROOT/'engineering/A_DSW_PROFILE_V1.json'),
        profile_only_process_local_eager_scope=True,production_compilation_unchanged=True,
        no_extra_timing_grid_or_formal_training_repeated=True))
    print('B21_A_FLOPS_V3_COLLECTED', {k:dict(registered=v['registered_kernel_FLOPs'],estimated=v['estimated_scalar_FLOPs'],unknown=list(v['uncovered_operators'])) for k,v in rows.items()},flush=True)

if __name__=='__main__':main()
