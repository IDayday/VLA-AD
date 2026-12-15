"""DSW-only exact-output1/2/4 inference-process throughput and memory probe."""
from b19_common import *
import argparse,fcntl,subprocess,concurrent.futures

def worker(a):
    setup('stage2/concurrency/'+a.branch+'/'+str(a.count)+'/'+str(a.rank))
    import torch,numpy as np
    from b19_source_actor_v1 import load_source
    from b19_fast_inputs_v1 import FastInputs
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    model,old,chosen=load_source(a.branch);reader=FastInputs.__new__(FastInputs);reader.cases=old.cases;del old
    manifest=read(ROOT/'engineering/concurrency_dsw_v1'/a.branch/'CASES.json');ids=manifest['indices'][a.rank::a.count]
    meta=read(NV/'resources/DATA.json');folder=ROOT/'engineering/concurrency_dsw_v1'/a.branch/f'N{a.count}';folder.mkdir(parents=True,exist_ok=True)
    def item(i):
        r=dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token']);return reader.one(r)
    with torch.inference_mode():
        warm=item(ids[0]);h,_=model.hidden(warm['features']);model.head.feature_encoder(h);torch.cuda.synchronize();del h,warm
        save(folder/f'rank{a.rank:02d}_READY.json',dict(status='READY_DSW_FROZEN_INFERENCE',pid=os.getpid()))
        while not (folder/'GO.json').exists():time.sleep(.05)
        started=time.monotonic();checks={};times=[]
        with concurrent.futures.ThreadPoolExecutor(1) as loader:
            future=loader.submit(item,ids[0])
            for j,i in enumerate(ids):
                before=time.monotonic();data=future.result()
                if j+1<len(ids):future=loader.submit(item,ids[j+1])
                h,_=model.hidden(data['features']);z=model.head.feature_encoder(h)[0].float().cpu().numpy()
                checks[str(i)]=hashlib.sha256(z.tobytes()).hexdigest();times.append(time.monotonic()-before)
        torch.cuda.synchronize()
    save(folder/f'rank{a.rank:02d}_COMPLETE.json',dict(status='PASS_DSW_FROZEN_INFERENCE_PROBE',world=a.count,rank=a.rank,
        indices=ids,hashes=checks,seconds=time.monotonic()-started,case_seconds=times,
        peak_GiB=torch.cuda.max_memory_allocated()/2**30,source=chosen['weights'],device=torch.cuda.get_device_name(0)))

def run(a):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=read(NV/'resources/DATA.json');hard=[x['global_index'] for x in read(branch_root(a.branch)/'pairs/CASES.json')['cases'][:8]]
        ids=list(dict.fromkeys(hard+data['indices']['TRAIN'][:40]))[:32];assert len(ids)==32
        root=ROOT/'engineering/concurrency_dsw_v1'/a.branch;root.mkdir(parents=True,exist_ok=False)
        save(root/'CASES.json',dict(indices=ids,population='TRAIN',not_a_deployment_raw_image_latency_test=True))
        summaries=[];reference=None
        for count in [1,2,4]:
            folder=root/f'N{count}';folder.mkdir();children=[];loadstart=time.monotonic()
            try:
                for rank in range(count):
                    log=(folder/f'rank{rank:02d}.log').open('x');argv=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--branch',a.branch,'--count',str(count),'--rank',str(rank)]
                    children.append((subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')),log))
                while not all((folder/f'rank{rank:02d}_READY.json').exists() for rank in range(count)):
                    assert all(p.poll() is None for p,_ in children)
                    assert time.monotonic()-loadstart<600
                    time.sleep(.1)
                began=time.monotonic();save(folder/'GO.json',dict(time=stamp()))
                while any(p.poll() is None for p,_ in children):
                    assert all(p.poll() in [None,0] for p,_ in children);assert time.monotonic()-began<600;time.sleep(.1)
                assert all(p.returncode==0 for p,_ in children)
                elapsed=time.monotonic()-began;records=[read(folder/f'rank{rank:02d}_COMPLETE.json') for rank in range(count)]
                hashes={k:v for d in records for k,v in d['hashes'].items()};assert len(hashes)==32
                if reference is None:reference=hashes
                else:assert hashes==reference
                summary=dict(processes_per_single_DSW_GPU=count,cases=32,steady_including_process_exit_seconds=elapsed,
                    cases_per_second=32/elapsed,max_worker_steady_seconds=max(d['seconds'] for d in records),
                    startup_seconds=began-loadstart,sum_recorded_worker_peak_GiB=sum(d['peak_GiB'] for d in records),
                    output_hashes_exact_to_serial=True,records=[ref(folder/f'rank{rank:02d}_COMPLETE.json') for rank in range(count)])
                summaries.append(summary);print('B19_DSW_CONCURRENCY_RESULT',json.dumps(summary),flush=True)
            finally:
                for p,_ in children:
                    if p.poll() is None:p.terminate()
                for p,log in children:
                    try:p.wait(timeout=30)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    log.close()
        save(ROOT/'acceptance/INFERENCE_CONCURRENCY_DSW_V1.json',dict(status='PASS_DSW_1_2_4_PROCESS_EXACT_FROZEN_CONDITIONING',branch=a.branch,
            actual_single_GPU=True,not_actual16_acceptance=True,source=ref(branch_root(a.branch)/'base/SOURCE_SELECTION_V1.json'),summaries=summaries,
            cold_start_and_steady_scopes_separate=True,not_raw_image_end_to_end_latency=True,
            summed_process_peak_not_direct_total_device_peak=True,no_parameter_updates=True,time=stamp()))
        print('B19_S2_DSW_CONCURRENCY_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['worker','run']);p.add_argument('--branch',required=True,choices=BRANCHES)
    p.add_argument('--count',type=int,default=1);p.add_argument('--rank',type=int,default=0);a=p.parse_args();globals()[a.mode](a)
