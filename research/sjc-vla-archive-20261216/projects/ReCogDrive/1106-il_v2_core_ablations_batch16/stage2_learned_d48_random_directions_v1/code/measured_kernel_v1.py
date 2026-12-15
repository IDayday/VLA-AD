"""Unchanged frozen training kernels with rank-local cost and peak-memory records."""
from pathlib import Path
import os,sys,json,time,datetime,resource,runpy,argparse,hashlib
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(B16/'frozen/train_v1'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--kernel',required=True);a,args=p.parse_known_args()
    kernel=Path(a.kernel).resolve();assert kernel in [B16/'frozen/train_v1/b13_v1_train.py',B16/'code/score_ddp.py']
    def arg(key,default=None):return args[args.index(key)+1] if key in args else default
    cp=Path(arg('--config'));cfg=json.loads(cp.read_text());assert cfg['ablation']=='S255_LEARNED_D48_RANDOM'
    rank=int(arg('--rank','0'));scope=arg('--scope','formal');start=time.monotonic();cpu=time.process_time();begin=datetime.datetime.now(datetime.timezone.utc).isoformat();passed=False
    sys.argv=[str(kernel),*args]
    try:runpy.run_path(str(kernel),run_name='__main__');passed=True
    finally:
        torch=sys.modules.get('torch');gpu={}
        if torch is not None and torch.cuda.is_initialized():gpu=dict(device_name=torch.cuda.get_device_name(0),peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        d=dict(status='PASS_MEASURED_UNMODIFIED_KERNEL' if passed else 'FAILED_MEASURED_UNMODIFIED_KERNEL',configuration=str(cp),kernel=str(kernel),kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
            rank=rank,scope=scope,world=int(arg('--world','1')),started=begin,finished=datetime.datetime.now(datetime.timezone.utc).isoformat(),wall_seconds=time.monotonic()-start,
            process_CPU_seconds=time.process_time()-cpu,process_peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,accelerator=gpu,
            includes_inline_evaluation_if_present=True,no_loss_rng_data_optimizer_or_weight_changes=True)
        p=ROOT/'workflow/cost_reports'/cfg['name']/f'{kernel.stem}_{scope}_rank{rank:02d}_pid{os.getpid()}.json';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
if __name__=='__main__':main()
