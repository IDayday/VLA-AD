"""DSW-only concurrency probe for independent latent GT optimizations.

This is not collocated distributed parameter training. All Base weights stay
frozen; each process owns its384-D request and scoring child. No formal GT
case is written. Future scheduling changes require exact numerical agreement
and a separate actual16 gate; current public tasks are untouched.
"""
from b19_common import *
import argparse, subprocess, fcntl, concurrent.futures, multiprocessing, resource

PROBE = ROOT / 'engineering/gt_concurrency_dsw_v1'


def worker(a):
    setup(f'gt_concurrency/{a.branch}/{a.count}/{a.rank}')
    import torch, numpy as np
    from b19_model_v1 import Model
    from b19_metric_v1 import initialize
    from b19_pairs_v2 import protocol
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    model = Model(a.branch)
    kernel = protocol(a.branch)
    manifest = read(PROBE / a.branch / 'CASES.json')
    jobs = list(enumerate(manifest['cases']))[a.rank::a.count]
    folder = PROBE / a.branch / f'N{a.count}'
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'),
                                               initializer=initialize, initargs=(a.branch,)) as scorer:
        # Same frozen operator and fixed S0; this warmup does not update weights.
        model.prepare(jobs[0][1])
        delta = torch.zeros(384, device='cuda', requires_grad=True)
        edited, _ = model.edit(delta, .02)
        plan = model.predict(edited, jobs[0][1]['token'])
        torch.autograd.grad(plan.square().mean(), delta)
        del edited, plan, delta
        torch.cuda.synchronize()
        save(folder / f'rank{a.rank:02d}_READY.json', dict(status='READY_FROZEN_BASE_LATENT_GT_PROBE', pid=os.getpid()))
        while not (folder / 'GO.json').exists():
            time.sleep(.05)
        began, cpu = time.monotonic(), time.process_time()
        checks = {}
        for index, case in jobs:
            out = folder / f'rank{a.rank:02d}' / f'job{index:02d}'
            result = kernel.optimize(model, case, scorer, out, steps=24, lr_factor=.25)
            kernel.transfer(case, scorer, out)
            caps = {}
            for cap in result['caps']:
                receipt = read(cap['path'])
                arrays = {}
                for key in ('artifact', 'selected_artifact'):
                    with np.load(receipt[key]['path']) as z:
                        arrays[key] = {k: hashlib.sha256(z[k].tobytes()).hexdigest() for k in z.files}
                assert receipt['steps'] == 24 and receipt['base_native_error'] < 2e-4
                assert len(receipt['gradients']) == 24 and np.isfinite(receipt['gradients']).all()
                caps[str(receipt['cap'])] = dict(arrays=arrays, selected_index=receipt['selected_index'],
                    selected_score=receipt['selected']['selection_objective'], gradients=receipt['gradients'])
            checks[str(index)] = dict(caps=caps, high_quality_S0=result['high_quality_S0'])
        torch.cuda.synchronize()
        model.verify()
        elapsed, CPU_seconds = time.monotonic() - began, time.process_time() - cpu
    usage = resource.getrusage(resource.RUSAGE_SELF)
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    save(folder / f'rank{a.rank:02d}_COMPLETE.json', dict(status='PASS_DSW_INDEPENDENT_LATENT_GT_WORKER',
        rank=a.rank, count=a.count, jobs=len(jobs), checks=checks, seconds=elapsed, process_CPU_seconds=CPU_seconds,
        joined_child_CPU_seconds=child_usage.ru_utime + child_usage.ru_stime,
        process_peak_RSS_GiB=usage.ru_maxrss / 1024**2, peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        no_Base_parameter_updates=True, source=ref(branch_root(a.branch) / 'base/SOURCE_SELECTION_V1.json')))


def run(a):
    with (B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root = PROBE / a.branch
        root.mkdir(parents=True, exist_ok=False)
        cases = read(branch_root(a.branch) / 'pairs/CASES.json')['cases'][:2]
        assert len(cases) == 2 and all(c['population'] == 'TRAIN' for c in cases)
        save(root / 'CASES.json', dict(cases=cases * 2, unique_TRAIN_cases=2, independent_optimization_jobs=4,
            no_formal_pair_outputs=True, full24_steps_per3_caps=True))
        reference, results = None, []
        for count in (1, 2, 4):
            folder = root / f'N{count}'
            folder.mkdir()
            children, start = [], time.monotonic()
            try:
                for rank in range(count):
                    log = (folder / f'rank{rank:02d}.log').open('x')
                    argv = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'worker', '--branch', a.branch,
                            '--count', str(count), '--rank', str(rank)]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1')
                    children.append((subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env), log))
                while not all((folder / f'rank{r:02d}_READY.json').exists() for r in range(count)):
                    assert all(p.poll() is None for p, _ in children)
                    assert time.monotonic() - start < 900
                    time.sleep(.1)
                began = time.monotonic()
                save(folder / 'GO.json', dict(time=stamp()))
                while any(p.poll() is None for p, _ in children):
                    assert all(p.poll() in (None, 0) for p, _ in children)
                    assert time.monotonic() - began < 1800
                    time.sleep(.2)
                assert all(p.returncode == 0 for p, _ in children)
                records = [read(folder / f'rank{r:02d}_COMPLETE.json') for r in range(count)]
                checks = {k: v for d in records for k, v in d['checks'].items()}
                assert set(checks) == {'0', '1', '2', '3'}
                if reference is None:
                    reference = checks
                else:
                    assert checks == reference, ('GT optimization outputs differ; no formal concurrency change allowed', count)
                result = dict(processes_per_DSW_GPU=count, jobs=4,
                    worker_steady_max_seconds=max(d['seconds'] for d in records),
                    elapsed_including_process_exit_seconds=time.monotonic() - began,
                    startup_to_READY_seconds=began - start,
                    sum_recorded_peak_allocated_GiB=sum(d['peak_allocated_GiB'] for d in records),
                    sum_process_CPU_seconds=sum(d['process_CPU_seconds'] for d in records),
                    exact_selected_and_full_candidate_array_hashes_and_gradients=True,
                    records=[ref(folder / f'rank{r:02d}_COMPLETE.json') for r in range(count)])
                results.append(result)
                print('B19_DSW_GT_CONCURRENCY_RESULT', json.dumps(result), flush=True)
            finally:
                for p, _ in children:
                    if p.poll() is None:
                        p.terminate()
                for p, log in children:
                    try:
                        p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                    log.close()
        save(ROOT / 'acceptance/GT_CONCURRENCY_DSW_V1.json', dict(status='PASS_DSW1_2_4_INDEPENDENT_LATENT_GT_EXACT',
            branch=a.branch, summaries=results, actual_single_card_DSW=True, no_Base_weight_updates=True,
            no_existing_public_task_changes=True, no_claim_of_actual16_acceptance=True,
            summed_process_peaks_not_direct_device_peak=True, fixed_small_TRAIN_panel_not_population_throughput=True, time=stamp()))
        print('B19_S2_GT_CONCURRENCY_DSW_PASS', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['worker', 'run'])
    p.add_argument('--branch', required=True, choices=BRANCHES)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--rank', type=int, default=0)
    a = p.parse_args()
    globals()[a.mode](a)
