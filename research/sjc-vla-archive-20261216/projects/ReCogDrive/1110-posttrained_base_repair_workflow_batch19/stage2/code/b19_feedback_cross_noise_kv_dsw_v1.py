"""Bounded DSW-only resource probe for the unchanged full feedback kernel.

Eight TRAIN cases, scalar native G5 / exact KV reuse / actual six metrics.
Nine CPU cores approximate144/16 cores per GPU, inherited by scoring children.
All output arrays must match the serial hashes. No formal feedback is written.
"""
from b19_common import *
import argparse, subprocess, fcntl, importlib.util, resource

PROBE = ROOT / 'engineering/feedback_cross_noise_kv_dsw_v1'
CODE = ROOT / 'frozen/workflow_v1'


def worker(a):
    folder = PROBE/a.branch/f'N{a.count}'
    manifest = read(PROBE/a.branch/'CASES.json')
    os.sched_setaffinity(0, set(manifest['CPU_affinity']))
    os.environ['B19_BRANCH'] = a.branch
    os.environ['B19_FEEDBACK_SUBSET'] = 'all'
    os.environ['K32_PHYSICAL_DEVICE'] = 'DSW'
    sys.path.insert(0, str(CODE))
    import b13_common as workflow_common
    assert workflow_common.RUN == branch_root(a.branch)
    workflow_common.environment(f'feedback_profile/{a.branch}/{a.count}/{a.rank}')
    sys.path.insert(0, str(CODE))
    import torch, numpy as np
    torch.set_num_threads(1)
    from b19_model_v1 import load_head
    import b19_model_v1
    original_load = load_head
    original = importlib.util.spec_from_file_location('b19_frozen_feedback_profile', CODE/'b16_feedback_worker.py')
    kernel = importlib.util.module_from_spec(original)
    original.loader.exec_module(kernel)
    import b16_cross_kv
    from b19_cross_noise_kv_v1 import CrossNoiseKV
    b16_cross_kv.CrossKV = CrossNoiseKV
    kernel.BASE = folder
    kernel.PHYSICAL = dict(kernel.PHYSICAL, cases=ref(PROBE/a.branch/'INPUT_MANIFEST.json'))

    def warmed_head(branch):
        model = original_load(branch)
        assert not any(p.requires_grad for p in model.parameters())
        from b13_il_library import Inputs
        from b10_driver_teacher import sample_chain
        values = Inputs(kernel.PHYSICAL['driver_conditions']['path']).one(manifest['indices'][a.rank % 8])
        z = torch.tensor(values['z'], device='cuda')[None]
        aux = torch.tensor(values['aux'], device='cuda')[None]
        token = manifest['tokens'][a.rank % 8]
        with torch.no_grad():
            sample_chain(model, z, aux, token, noise=0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        save(folder/f'rank{a.rank:02d}_READY.json', dict(status='READY_FROZEN_G5_FEEDBACK_PROBE', pid=os.getpid()))
        while not (folder/'GO.json').exists():
            time.sleep(.05)
        return model

    b19_model_v1.load_head = warmed_head
    began, cpu = time.monotonic(), time.process_time()
    kernel.worker(argparse.Namespace(scope='real16', rank=a.rank, world=a.count, K=32, fast=True))
    torch.cuda.synchronize()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    save(folder/f'rank{a.rank:02d}_PROFILE.json', dict(status='PASS_DSW_FEEDBACK_WORKER', rank=a.rank, count=a.count,
        total_process_seconds_including_initialization=time.monotonic()-began,
        process_CPU_seconds=time.process_time()-cpu, joined_child_CPU_seconds=children.ru_utime+children.ru_stime,
        process_peak_RSS_GiB=usage.ru_maxrss/1024**2, peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        CPU_affinity=sorted(os.sched_getaffinity(0)), source=ref(branch_root(a.branch)/'base/SOURCE_SELECTION_V1.json')))


def run(a):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root = PROBE/a.branch
        root.mkdir(parents=True, exist_ok=False)
        original = read(branch_root(a.branch)/'resources/FEEDBACK_CASES.json')
        assert all(original['cases'][i]['population']=='TRAIN' for i in original['teacher32'][:8])
        indices = original['teacher32'][:8]
        original = dict(original, teacher32=indices)
        save(root/'INPUT_MANIFEST.json', original)
        affinity = sorted(os.sched_getaffinity(0))[:9]
        assert len(affinity)>=4
        save(root/'CASES.json', dict(indices=indices, tokens=[original['cases'][i]['token'] for i in indices],
            CPU_affinity=affinity, cases=8, independent_GPU_process_counts=[4],
            same_available_CPU_cores_all_counts=True, target_DLC_cores_per_GPU=9, actual_probe_cores=len(affinity), no_formal_outputs=True))
        reference, summaries = {}, []
        import numpy as np
        prior = ROOT/'engineering/feedback_concurrency_dsw_v2'/a.branch/'N4/K32/real16/cases'
        for index in indices:
            token=original['cases'][index]['token']
            d=read(prior/token/'COMPLETE.json')
            with np.load(d['arrays']['path']) as z:
                reference[token]={k:hashlib.sha256(z[k].tobytes()).hexdigest() for k in z.files}

        for count in (4,):
            folder = root/f'N{count}'
            folder.mkdir()
            start = time.monotonic()
            jobs = []
            try:
                for rank in range(count):
                    log = (folder/f'rank{rank:02d}.log').open('x')
                    argv = [sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--branch',a.branch,
                            '--count',str(count),'--rank',str(rank)]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1',
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', B19_BRANCH=a.branch)
                    jobs.append((subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT),log))
                while not all((folder/f'rank{r:02d}_READY.json').exists() for r in range(count)):
                    assert all(p.poll() is None for p,_ in jobs)
                    assert time.monotonic()-start < 900
                    time.sleep(.1)
                began = time.monotonic()
                save(folder/'GO.json', dict(time=stamp()))
                while any(p.poll() is None for p,_ in jobs):
                    assert all(p.poll() in (None,0) for p,_ in jobs)
                    assert time.monotonic()-began < 3600
                    time.sleep(.2)
                assert all(p.returncode==0 for p,_ in jobs)
                finish = time.monotonic()
                checks = {}
                import numpy as np
                for i in indices:
                    token = original['cases'][i]['token']
                    result = read(folder/f'K32/real16/cases/{token}/COMPLETE.json')
                    assert result['index']==i and result['K']==32
                    with np.load(result['arrays']['path']) as arrays:
                        checks[token]={key:hashlib.sha256(arrays[key].tobytes()).hexdigest() for key in arrays.files}
                if reference is None:
                    reference=checks
                else:
                    assert checks==reference, ('Numerical identity failed; do not change formal packing',count)
                profiles=[read(folder/f'rank{r:02d}_PROFILE.json') for r in range(count)]
                result=dict(processes_per_DSW_GPU=count, cases=8, candidates=33, noises=5,
                    steady_including_join_and_exit_seconds=finish-began, cases_per_second=8/(finish-began),
                    cold_start_to_all_READY_seconds=began-start,
                    sum_recorded_worker_peak_allocated_GiB=sum(d['peak_allocated_GiB'] for d in profiles),
                    summed_process_peak_not_direct_device_peak=True, all_arrays_exact_to_serial=True,
                    sum_joined_child_CPU_seconds=sum(d['joined_child_CPU_seconds'] for d in profiles),
                    CPU_affinity=affinity, records=[ref(folder/f'rank{r:02d}_PROFILE.json') for r in range(count)])
                summaries.append(result)
                print('B19_DSW_FEEDBACK_CROSS_NOISE_KV_RESULT',json.dumps(result),flush=True)
            finally:
                for p,_ in jobs:
                    if p.poll() is None:p.terminate()
                for p,log in jobs:
                    try:p.wait(timeout=30)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    log.close()
        save(ROOT/'acceptance/FEEDBACK_CROSS_NOISE_KV_DSW_V1.json',dict(status='PASS_DSW_CROSS_NOISE_KV_FULL_FEEDBACK_EXACT',
            branch=a.branch,summaries=summaries,actual_single_DSW_GPU=True,fixed_eight_TRAIN_cases=True,
            actual_CPU_affinity=affinity, actual_CPU_cores=len(affinity), target_DLC_cores_per_GPU=9, CPU_panel_is_approximate_not_actual16=True, no_formal_or_submitted_task_changes=True,
            no_actual16_or_full_population_throughput_claim=True,time=stamp()))
        print('B19_S2_FEEDBACK_CROSS_NOISE_KV_DSW_PASS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['worker','run'])
    parser.add_argument('--branch',required=True,choices=BRANCHES)
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--rank',type=int,default=0)
    args=parser.parse_args()
    globals()[args.mode](args)
