"""Run an unchanged accepted kernel with process-local time and memory accounting."""
from b19_common import *
import argparse,runpy,resource

def main():
    p=argparse.ArgumentParser();p.add_argument('--kernel',required=True);a,remaining=p.parse_known_args()
    kernel=Path(a.kernel).resolve();assert kernel.parent==ROOT/'frozen/workflow_v1'
    assert kernel.name in ['b13_v1_train.py','b13_il_score.py']
    def arg(k,default=None):return remaining[remaining.index(k)+1] if k in remaining else default
    config=read(arg('--config'));branch=config['posttrained_base_branch'];assert branch in BRANCHES
    rank=int(arg('--rank','0'));scope=arg('--scope','formal');started=stamp();wall=time.monotonic();cpu=time.process_time();passed=False
    sys.argv=[str(kernel),*remaining]
    try:
        runpy.run_path(str(kernel),run_name='__main__');passed=True
    finally:
        torch=sys.modules.get('torch');accelerator={}
        if torch is not None and torch.cuda.is_initialized():
            accelerator=dict(device_name=torch.cuda.get_device_name(0),peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        usage=resource.getrusage(resource.RUSAGE_SELF)
        destination=branch_root(branch)/'workflow/cost_reports'/f'{kernel.stem}_{scope}_rank{rank:02d}_pid{os.getpid()}.json'
        save(destination,dict(status='PASS_MEASURED_UNMODIFIED_KERNEL' if passed else 'FAILED_MEASURED_UNMODIFIED_KERNEL',
            branch=branch,kernel=ref(kernel),configuration=ref(arg('--config')),rank=rank,scope=scope,
            world=int(arg('--world','1')),started=started,finished=stamp(),wall_seconds=time.monotonic()-wall,
            process_CPU_seconds=time.process_time()-cpu,process_peak_RSS_GiB=usage.ru_maxrss/1024**2,
            RSS_may_include_shared_pages_not_unique_host_memory=True,accelerator=accelerator,
            actual_kernel_arguments=remaining,no_loss_data_rng_or_optimizer_changes=True))

if __name__=='__main__':main()
