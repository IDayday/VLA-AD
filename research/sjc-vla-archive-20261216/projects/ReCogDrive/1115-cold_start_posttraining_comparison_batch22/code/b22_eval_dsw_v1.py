"""DSW actual native G5 2/3/4-process throughput and scalar trajectory parity."""
from b22_common_v1 import *
import fcntl,resource,subprocess

def main():
    import numpy as np
    group='B22-SFT-NAT';cold=read(ROOT/'cold_start'/group/'real16/COMPLETE.json')
    ids=sorted(i for p in cold['rank_receipts'] for i in read(p)['indices'])
    specpath=ROOT/'configs/EVAL_ENGINEERING_E0_V1.json'
    if not specpath.exists():save(specpath,dict(population='ENGINEERING128',indices=ids,weights=None,original_public_IL=True))
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[];reference=None
    for world in [2,3,4]:
        name=f'DSW_E0_P{world}';logs=[];children=[];begin=time.monotonic();cpu0=resource.getrusage(resource.RUSAGE_CHILDREN)
        folder=ROOT/'resources/eval_DSW_v1'/name;folder.mkdir(parents=True,exist_ok=False)
        for rank in range(world):
            log=(folder/f'rank{rank:02d}.log').open('x');logs.append(log)
            cmd=[sys.executable,'-u','-B',str(ROOT/'code/b22_evaluate_v1.py'),'worker','--group',group,'--name',name,
                 '--spec',str(specpath),'--rank',str(rank),'--world',str(world),'--cache-scope','real16']
            children.append(subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',B22_PHYSICAL_DEVICE='DSW0'),stdout=log,stderr=subprocess.STDOUT))
        try:
            for child in children:assert child.wait()==0,(world,child.returncode)
        finally:
            for child in children:
                if child.poll() is None:child.terminate();child.wait()
            for log in logs:log.close()
        seconds=time.monotonic()-begin;output=np.zeros((len(ids),5,8,3),np.float32);mapping={i:j for j,i in enumerate(ids)};peaks=[]
        for rank in range(world):
            r=read(ROOT/'evaluation'/group/name/f'rank{rank:03d}/COMPLETE.json');a=np.load(r['artifact']['path'])
            for i,traj in zip(a['indices'],a['trajectories']):output[mapping[int(i)]]=traj
            peaks.append(r['peak_reserved_GiB'])
        difference=float(np.max(np.abs(output-reference))) if reference is not None else 0.;assert difference<2e-4
        if reference is None:reference=output.copy()
        cpu1=resource.getrusage(resource.RUSAGE_CHILDREN)
        rows.append(dict(processes=world,scenes=len(ids),trajectories=len(ids)*5,wall_seconds=seconds,
            trajectories_per_second=len(ids)*5/seconds,actual_child_CPU_seconds=cpu1.ru_utime+cpu1.ru_stime-cpu0.ru_utime-cpu0.ru_stime,
            sum_process_peak_reserved_GiB=sum(peaks),not_simultaneous_device_peak=True,max_trajectory_error_vs_two=difference))
        print('B22_NATIVE_EVAL_CONCURRENCY',world,len(ids)*5/seconds,flush=True)
    selected=max(rows,key=lambda r:r['trajectories_per_second'])['processes']
    artifact=npz(ROOT/'engineering/EVAL_DSW_E0_REFERENCE_V1.npz',indices=np.asarray(ids,np.int64),trajectories=reference)
    save(ROOT/'acceptance/EVAL_CONCURRENCY_DSW_V1.json',dict(status='PASS_B22_NATIVE_EVAL_2_3_4_DSW',time=stamp(),rows=rows,
         selected_processes=selected,golden=artifact,spec=ref(specpath),actual_GPU_count=1,
         cached_native_head_benchmark_not_raw_end_to_end_latency=True,not_replacement_for_actual16=True))

if __name__=='__main__':main()
