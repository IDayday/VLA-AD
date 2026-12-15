"""Complete raw-prefix and native G5 arithmetic coverage without production profiling."""
from b22_common_v1 import *
import fcntl,resource

def main():
    begin=time.monotonic();cpu=time.process_time()
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('raw_eval_FLOPs')
        import torch,numpy as np
        import b21_flop_counter_v4
        from b22_counter_v2 import CounterMode
        b21_flop_counter_v4.CounterMode=CounterMode  # Private probe process only; shared source untouched.
        from b22_original_v3 import OriginalData,Extractor
        torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        source=OriginalData();i=source.meta['indices']['TRAIN'][0];_,case,_=source.one(i,GT=False);model=Extractor()
        plain,trajectory,_=model.one(case,base=True)
        counted,counted_trajectory,cost=model.one(case,base=True,profile=True)
        assert all(np.array_equal(plain[k],counted[k]) for k in plain)
        error=float(np.max(np.abs(trajectory-counted_trajectory)));assert error<2e-4
        for key in ['frozen_prefix_FLOPs_probe','Base_G5_FLOPs_probe']:
            assert not cost[key]['uncovered_operators'],cost[key]['uncovered_operators']
        save(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json',dict(status='PASS_B22_RAW_PREFIX_AND_G5_ARITHMETIC_COVERAGE',time=stamp(),
            original_raw_TRAIN_index=i,pixel_shape=cost['pixel_shape'],token_length=cost['token_length'],
            frozen_prefix=cost['frozen_prefix_FLOPs_probe'],one_native_G5_trajectory=cost['Base_G5_FLOPs_probe'],
            normal_vs_profile_prefix_exact=True,normal_vs_profile_trajectory_max=error,
            scalar_estimates_and_exclusions_explicit=True,CPU_io_and_communication_not_FLOPs=True,
            probe_wall_seconds=time.monotonic()-begin,probe_CPU_seconds=time.process_time()-cpu,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            arithmetic_probe_not_steady_throughput_or_deployment_latency=True,no_shared_source_modified=True))
        print('B22_RAW_PREFIX_AND_G5_FLOPS_COMPLETE',flush=True)

if __name__=='__main__':main()
