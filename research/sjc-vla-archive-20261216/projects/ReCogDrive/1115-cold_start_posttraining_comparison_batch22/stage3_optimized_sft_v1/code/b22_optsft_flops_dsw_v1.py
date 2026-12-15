"""Actual complete local update graphs for native and mb1/2/4, timing separate."""
from b22_optsft_common_v1 import *
def main():
    setup('optsft_FLOPs_DSW')
    import torch
    from b22_optsft_model_v1 import Model,Reader,scalar_order_randoms
    from b22_model_v2 import Model as Native
    from b22_counter_v2 import CounterMode
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=read(PARENT/'configs/B22-SFT-NAT/FORMAL_V1.json');reader=Reader('B22-SFT-NAT');model=Model(cfg,reader)
    params=[p for p in model.parameters() if p.requires_grad]
    ids=read(ROOT/'engineering/DSW_PANEL_NAT_V1.json')['indices'][:4]
    items=[reader.batch([i],GT=True) for i in ids]
    batch={k:torch.cat([item[k] for item in items]).cuda(non_blocking=True) for k in ['z','aux','GT']}
    optimizer=torch.optim.AdamW(params,lr=cfg['initial_lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
    rows={}
    for mb in [0,1,2,4]:
        optimizer.zero_grad(set_to_none=True)
        # Initialize steady optimizer tensors outside arithmetic measurements.
        loss=Native.forward(model,items[0]);loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        noise,t=scalar_order_randoms(model.head,batch['GT']);batch.update(noise=noise,timesteps=t)
        with torch._dynamo.config.patch(disable=True):
            with CounterMode() as forward_backward:
                if mb==0:
                    for item in items:(Native.forward(model,item)*.25).backward()
                else:
                    for start in range(0,4,mb):
                        losses=model({k:v[start:start+mb] for k,v in batch.items()});(losses.sum()*.25).backward()
            with CounterMode() as clip:torch.nn.utils.clip_grad_norm_(params,1.)
            with CounterMode() as adam:optimizer.step()
        entries=dict(local_four_scenes_forward_backward=forward_backward.result(),gradient_clip=clip.result(),optimizer=adam.result())
        assert all(not e['formula_errors'] for e in entries.values())
        rows[str(mb)]=dict(microbatch=mb,entries=entries,local_executed_scenes=4,trainable_parameters=33739011,
            extra_AMP_unscale_and_comparisons_estimated_per_attempt=2*33739011+4,
            RNG_and_communication_hardware_instructions_excluded=True)
        print('B22_OPTSFT_UPDATE_FLOPS',mb,{k:(v['registered_kernel_FLOPs'],v['estimated_scalar_FLOPs']) for k,v in entries.items()},flush=True)
    save(ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json',dict(status='PASS_OPTSFT_ACTUAL_LOCAL_UPDATE_GRAPH_CALIBRATION',
        time=stamp(),rows=rows,per_rank_local_scenes=4,MAC_equals_two_FLOPs=True,not_hardware_measured_FLOPs=True,
        warm_optimizer_initialization_not_formal_training=True,profiling_separate_from_throughput=True,
        fixed_four_executed_including_padding=True))
if __name__=='__main__':main()
