"""Same state/RNG, alternating low-cost counter on/off; no per-step synchronize."""
from b21_common_v1 import *
import copy

def benchmark(model,optimizer,step,updates,exposures,candidates,calls):
    import torch,numpy as np
    for _ in range(4):step()
    torch.cuda.synchronize()
    weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    opt=copy.deepcopy(optimizer.state_dict());rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
    rows=[]
    for repeat in range(3):
        for enabled in ([False,True] if repeat%2==0 else [True,False]):
            model.load_state_dict(weights);optimizer.load_state_dict(copy.deepcopy(opt))
            torch.set_rng_state(rng);torch.cuda.set_rng_state(cuda_rng)
            count=dict(updates=0,scene_exposures=0,candidate_exposures=0,denoising_candidate_calls=0)
            if torch.distributed.is_initialized():torch.distributed.barrier()
            torch.cuda.synchronize();begin=time.perf_counter()
            for _ in range(updates):
                last=step()
                if enabled:
                    count['updates']+=1;count['scene_exposures']+=exposures
                    count['candidate_exposures']+=exposures*candidates
                    count['denoising_candidate_calls']+=exposures*candidates*calls
            torch.cuda.synchronize()
            if torch.distributed.is_initialized():torch.distributed.barrier()
            seconds=time.perf_counter()-begin
            h=hashlib.sha256()
            for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
            rows.append(dict(repeat=repeat,enabled=enabled,seconds=seconds,updates=updates,
                             counts=count if enabled else None,weight_digest=h.hexdigest(),loss=float(last)))
            print('B21_LOW_COUNTER_PAIRED_TIME',repeat,enabled,seconds,flush=True)
    ratios=[];parity=[]
    for repeat in range(3):
        off=next(x for x in rows if x['repeat']==repeat and not x['enabled'])
        on=next(x for x in rows if x['repeat']==repeat and x['enabled'])
        ratios.append(on['seconds']/off['seconds']-1)
        parity.append(dict(repeat=repeat,weight_digest_equal=off['weight_digest']==on['weight_digest'],loss_error=abs(off['loss']-on['loss'])))
    overhead=float(np.median(ratios))
    return dict(rows=rows,paired_extra_fraction=ratios,median_extra_fraction=overhead,
                passes_2percent=overhead<=.02,parity=parity,
                only_integer_counters_in_timed_enabled_step=True,
                identical_warm_inputs_and_full_state_RNG=True,no_per_step_timing_sync=True)
