"""Warm and time the actual candidate-feedback chain; same accepted model and labels."""
from b21_common_v1 import *
import argparse,resource

def main(a):
    import b21_feedback_worker_v1 as accepted
    import torch,numpy as np
    import b13_il_library as module
    from b10_driver_teacher import sample_chain
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats()
    original_head=module.head;original_reader=module.Inputs;model={};ready=False;steady=None
    beginning=time.perf_counter();reads=dict(wall=0.,CPU=0.,count=0)
    cases=read(accepted.PHYSICAL['cases']['path'])['cases']
    destination=accepted.root(a.K,a.scope);unit=np.load(accepted.LIBRARY['artifact']['path'])['delta']
    def head():
        h=original_head();model['head']=h;return h
    class Inputs(original_reader):
        def one(self,index):
            nonlocal ready,steady
            if not ready:
                item=super().one(index)
                z=torch.tensor(item['z'],device='cuda')[None];mask=torch.tensor(item['mask'],device='cuda');aux=torch.tensor(item['aux'],device='cuda')[None]
                with torch.no_grad():
                    sample_chain(model['head'],z,aux,cases[index]['token'],noise=0)
                    sample_chain(model['head'],z+mask[None,:,None].float()*torch.tensor(unit[1],device='cuda')[None,None],aux,cases[index]['token'],noise=0)
                torch.cuda.synchronize()
                save(destination/'parallel_ready'/f'rank{a.rank:04d}.json',dict(status='READY_REAL_G_AND_CONDITION_WARMUP',rank=a.rank,initialization_seconds=time.perf_counter()-beginning))
                while not Path(a.go).exists():time.sleep(.05)
                steady=time.perf_counter();ready=True
            wall=time.perf_counter();cpu=time.process_time();result=super().one(index)
            reads['wall']+=time.perf_counter()-wall;reads['CPU']+=time.process_time()-cpu;reads['count']+=1
            return result
    module.head=head;module.Inputs=Inputs;a.fast=True
    accepted.worker(a)
    torch.cuda.synchronize()
    save(destination/'parallel_stats'/f'rank{a.rank:04d}.json',dict(status='COMPLETE_B21_REAL_FEEDBACK_ENGINEERING_WORKER',rank=a.rank,world=a.world,
        steady_wall_seconds=time.perf_counter()-steady,full_worker_wall_seconds=time.perf_counter()-beginning,
        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
        process_CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        CPU_children_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
        input_read_wall_seconds=reads['wall'],input_read_CPU_seconds=reads['CPU'],input_reads=reads['count'],
        extra_warmup_G5_calls=2,not_raw_image_latency=True,official_scoring_included=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--rank',type=int,required=True);p.add_argument('--world',type=int,required=True);p.add_argument('--go',required=True);p.add_argument('--panel-scenes',type=int,default=6);a=p.parse_args();a.K=32;main(a)
