"""Actual raw-input 2/3/4-process DSW test; no DLC device is requested."""
from b22_common_v1 import *
import fcntl,subprocess,resource

def main():
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    import numpy as np
    rows=[];reference={}
    for world in [2,3,4]:
        scope='DSW_C'+str(world);folder=ROOT/'engineering/concurrency_v1'/scope;folder.mkdir(parents=True,exist_ok=False);children=[];begin=time.monotonic();oldCPU=resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            for rank in range(world):
                log=(folder/f'rank{rank}.log').open('x');cmd=[sys.executable,'-u','-B',str(ROOT/'code/b22_cold_pool_v2.py'),'worker','--group','B22-SFT-BAL','--scope',scope,'--rank',str(rank),'--world',str(world),'--limit','12']
                children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',B22_PHYSICAL_DEVICE='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT),log,rank))
            while any(p.poll() is None for p,_,_ in children):
                failures=[(rank,p.returncode) for p,_,rank in children if p.poll() not in [None,0]]
                if failures:raise RuntimeError(failures)
                time.sleep(1)
            assert all(p.returncode==0 for p,_,_ in children)
            reports=[read(ROOT/'cold_start/B22-SFT-BAL'/scope/f'rank{rank:03d}/COMPLETE.json') for rank in range(world)]
            errors=[]
            for report in reports:
                arrays={k:np.load(p,mmap_mode='r') for k,p in report['arrays'].items()}
                for offset,i in enumerate(report['indices']):
                    values={k:np.array(v[offset]) for k,v in arrays.items()}
                    if world==2:reference[i]=values
                    else:
                        for key,value in values.items():
                            delta=float(np.max(np.abs(value.astype(np.float64)-reference[i][key].astype(np.float64))));assert delta<2e-4,(world,i,key,delta);errors.append(delta)
            duration=time.monotonic()-begin;CPU=resource.getrusage(resource.RUSAGE_CHILDREN)
            row=dict(processes=world,scenes=12,wall_seconds=duration,scenes_per_second=12/duration,
                child_CPU_seconds=CPU.ru_utime+CPU.ru_stime-oldCPU.ru_utime-oldCPU.ru_stime,
                sum_worker_peak_reserved_GiB=sum(r['peak_GPU_reserved_GiB'] for r in reports),memory_is_sum_of_per_process_peaks_not_simultaneous_device_counter=True,
                maximum_output_error_vs_two=max(errors,default=0.),fresh_raw_images=True,records=[str(ROOT/'cold_start/B22-SFT-BAL'/scope/f'rank{rank:03d}/COMPLETE.json') for rank in range(world)])
            rows.append(row);save(folder/'RESULT.json',row);print('B22_DSW_CONCURRENCY',world,row['scenes_per_second'],flush=True)
        finally:
            for child,_,_ in children:
                if child.poll() is None:child.terminate()
            for child,log,_ in children:
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                log.close()
    best=max(rows,key=lambda x:x['scenes_per_second'])
    save(ROOT/'acceptance/COLD_CONCURRENCY_DSW_V1.json',dict(status='PASS_B22_ACTUAL_RAW_2_3_4_SINGLE_CARD',time=stamp(),rows=rows,selected_processes=best['processes'],not_formal16_or_end_to_end_deployment_benchmark=True))
if __name__=='__main__':main()
