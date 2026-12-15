"""Actual main A kernel: DSW gradient smoke, short FLOPs, low-cost counter gate."""
from b21_native_setup_v1 import *
import copy, math, argparse, resource

def criterion(model,e):
    output=model(e)
    return (16*(output['endpoints'][:,:,-1]-e['target']).square().mean((1,2,3))).mean()

def main(a):
    native_setup('A_DSW_probe')
    import torch,numpy as np
    from b13_v1_core import Data,make_model
    from b21_flop_counter_v1 import CounterMode
    torch.set_num_threads(1);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=core_config('B21_A_DSW_PROBE');data=Data(cfg)
    ids=list(map(int,data.ids[:2]));e={k:v.cuda() for k,v in data.batch(ids).items()}
    model=make_model(cfg).cuda();params=[p for p in model.bridge.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==33742467
    optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=.0001)
    def step(counter=None):
        optimizer.zero_grad(set_to_none=True);loss=criterion(model,e);loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
        if counter is not None:
            counter['updates']+=1;counter['scene_exposures']+=2
            counter['candidate_exposures']+=66;counter['denoising_candidate_calls']+=198
        return loss
    for _ in range(4):step()
    torch.cuda.synchronize()
    weights={k:v.detach().cpu().clone() for k,v in model.bridge.state_dict().items()}
    opt=copy.deepcopy(optimizer.state_dict());rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
    timings=[];outputs=[]
    for repeat in range(3):
        for enabled in ([False,True] if repeat%2==0 else [True,False]):
            model.bridge.load_state_dict(weights);optimizer.load_state_dict(copy.deepcopy(opt))
            torch.set_rng_state(rng);torch.cuda.set_rng_state(cuda_rng)
            counter=dict(updates=0,scene_exposures=0,candidate_exposures=0,denoising_candidate_calls=0) if enabled else None
            torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(a.block_updates):last=step(counter)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            digest=hashlib.sha256()
            for name,value in sorted(model.bridge.state_dict().items()):digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
            timings.append(dict(repeat=repeat,statistics_enabled=enabled,seconds=seconds,
                                updates=a.block_updates,counter=counter,final_weight_digest=digest.hexdigest(),loss=float(last)))
            outputs.append(float(last))
            print('B21_A_COUNTER_TIMING',repeat,enabled,seconds,flush=True)
    ratios=[];parity=[]
    for repeat in range(3):
        no=next(x for x in timings if x['repeat']==repeat and not x['statistics_enabled'])
        yes=next(x for x in timings if x['repeat']==repeat and x['statistics_enabled'])
        ratios.append(yes['seconds']/no['seconds']-1.)
        parity.append(dict(repeat=repeat,weight_digest_equal=no['final_weight_digest']==yes['final_weight_digest'],loss_difference=abs(no['loss']-yes['loss'])))
    # PPU numerical nondeterminism must be disclosed, not hidden by loose timings.
    overhead=float(np.median(ratios));assert overhead<=.02,(overhead,ratios)
    optimizer.zero_grad(set_to_none=True)
    with CounterMode() as forward:loss=criterion(model,e)
    with CounterMode() as backward:loss.backward()
    with CounterMode() as update:
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    value=dict(status='PASS_B21_A_DSW_NATIVE_GRADIENT_AND_COUNTER_OVERHEAD',time=stamp(),
        config=cfg,ids=ids,shapes={k:list(v.shape) for k,v in e.items()},
        actual_updated_parameters=sum(p.numel() for p in params),
        actual_native_initialization=True,no_historical_A_weight_loaded=True,
        timing_protocol='4 warm updates, three interleaved off/on pairs, same full state+RNG, no per-step timing sync',
        block_updates=a.block_updates,timings=timings,paired_overhead_ratios=ratios,
        median_extra_fraction=overhead,paired_numerical_parity=parity,
        rounding_not_claimed_bitwise_reproducible=True,
        peak_GPU_GiB=torch.cuda.max_memory_allocated()/2**30,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        forward=forward.result(),backward=backward.result(),optimizer=update.result(),
        short_flops_probe_only_not_full_training_instrumentation=True,
        only_A_gate_F_GT_raw_front_and_true16_still_required=True)
    save(ROOT/'engineering/A_DSW_PROFILE_V1.json',value)
    print('B21_A_DSW_PROFILE_COUNTER_PASS',overhead,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--block-updates',type=int,default=32);main(p.parse_args())
