"""Optional inference-only batching gate. Never change a submitted worker in place."""
from b13_common import *


def candidate_chains(head, z, aux, mask, delta, token):
    """Same candidate/noise streams as sample_chain, batch candidates within a noise."""
    import torch
    from b10_driver_teacher import conditions, random_stream
    count = len(delta)
    edited = z.expand(count, -1, -1) + mask[None, :, None].float()*delta[:, None]
    _, history, ego = conditions(head, edited, aux.expand(count, -1))
    plans = []; final_states = []
    with torch.no_grad():
        for noise in range(5):
            initial, increments = random_stream(token, noise=noise)
            x = initial.expand(count, -1, -1).clone()
            for step in range(5):
                t = head.make_timesteps(count, head.ddim_t[step], z.device)
                index = head.make_timesteps(count, step, z.device)
                mean, logvar, _ = head.p_mean_variance(x, t, index, edited, history, ego, False)
                std = torch.exp(.5*logvar).to(z.dtype).clamp_min(getattr(head, 'eval_min_sampling_denoising_std', .0001))
                x = mean + std*increments[step]
                if step == 4:
                    cap = getattr(head, 'final_action_clip_value', 1.)
                    x = x.clamp(-cap, cap)
            plans.append(head.denorm_odo(x))
            final_states.append(x)
    return torch.stack(final_states, dim=1), torch.stack(plans, dim=1)


def smoke():
    environment('IL_v1_feedback_batch_kernel/DSW'); check_code()
    import numpy as np, torch, concurrent.futures, multiprocessing
    from b13_il_library import Inputs, head
    from b13_mixed_feedback import score, score_init, FIELDS
    from b10_driver_teacher import sample_chain
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    free, total = torch.cuda.mem_get_info(); assert free > 32*(1 << 30)
    hardware = dict(device=torch.cuda.get_device_name(0), available_bytes=free, total_bytes=total, torch=torch.__version__)
    native = head(); reader = Inputs(RUN/'input_cache_post/v1/COMPLETE.json')
    meta = read(NV/'resources/DATA.json')
    baseline = np.load(read(ROOT/'stage4_il_v1_clean/base/COMPLETE.json')['components_path'], mmap_mode='r')
    train = np.array(meta['indices']['TRAIN'])
    quality = baseline[train, 0, 0]*100
    ids = []
    for selector, count in [(quality < 70, 4), ((quality >= 70)&(quality <= 90), 2), (quality > 90, 2)]:
        pool = train[selector].tolist()
        ids.extend(sorted(pool, key=lambda i:hashlib.sha256(('IL-batching-gate|'+meta['rows'][i]['token']).encode()).hexdigest())[:count])
    assert len(ids) == 8 and len(set(ids)) == 8
    checks = []; elapsed = []; jobs = []
    with concurrent.futures.ProcessPoolExecutor(8, mp_context=multiprocessing.get_context('spawn'), initializer=score_init) as scorer:
        for dose in [0, 2]:
            source = RUN/f'full_feedback/v1/K8/merged/v1/L{dose}/COMPLETE.json'
            pack = read(source); shifts = np.load(pack['arrays']['delta'], mmap_mode='r')
            reference = np.load(pack['arrays']['trajectories'], mmap_mode='r')
            for i in ids:
                data = reader.one(i); z = torch.tensor(data['z'], device='cuda')[None]
                aux = torch.tensor(data['aux'], device='cuda')[None]; mask = torch.tensor(data['mask'], device='cuda')
                delta = torch.tensor(np.array(shifts[i]), device='cuda')
                torch.cuda.synchronize(); begin = time.perf_counter()
                _, plans = candidate_chains(native, z, aux, mask, delta, meta['rows'][i]['token'])
                torch.cuda.synchronize(); elapsed.append(1000*(time.perf_counter()-begin)); plans = plans.cpu().numpy()
                expected = np.asarray(reference[i]); error = float(abs(plans-expected).max())
                assert plans.shape == (9, 5, 8, 3) and np.isfinite(plans).all() and error < 2e-4, (i, error)
                row = dict(meta['rows'][i], domain='REAL_REPLAY'); metric = row['metric_cache']; old = '/mnt/sjc_workspace/ReCogDrive/'
                if metric.startswith(old): metric = str(W/metric[len(old):]); row['metric_cache'] = metric
                records = [dict(arm=kind+'_'+str(k), seed_index=n, trajectory=values[k,n].tolist())
                           for kind, values in [('serial', expected), ('batch', plans)] for k in range(9) for n in range(5)]
                job = dict(row=row, token=row['token'], metric_cache=metric, metric_sha256=sha(metric),
                           scoring=read(B1/'configs/repair_final_baseline.json')['scoring'], records=records)
                jobs.append((i, dose, error, scorer.submit(score, job)))
        for i, dose, error, pending in jobs:
            feedback = pending.result(timeout=1800); assert len(feedback) == 90
            lookup = {(r['arm'], r['seed_index']):r['score'] for r in feedback}; maximum = 0.
            for k in range(9):
                for n in range(5):
                    left, right = lookup[('serial_'+str(k), n)], lookup[('batch_'+str(k), n)]
                    maximum = max(maximum, 100*abs(left['score']-right['score']))
                    assert left['no_at_fault_collisions'] == right['no_at_fault_collisions']
                    assert left['drivable_area_compliance'] == right['drivable_area_compliance']
            assert maximum <= .001, (i, dose, maximum)
            checks.append(dict(index=i, dose=dose, maximum_trajectory_error=error, maximum_PDMS_error=maximum))
    atomic(ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1/DSW_GATE.json', dict(
        status='PASS_B13_IL_CANDIDATE_BATCHING_DSW_TRAJECTORY_AND_REAL_PDMS', time=stamp(), hardware=hardware,
        checks=checks, scenes=8, doses=2, candidates=9, noises=5, ordinary_training_not_started=True,
        median_batched_case_ms=float(np.median(elapsed)), no_expert_or_noise_protocol_change=True,
        full_16_GPU_gate_still_required=True, no_existing_worker_modified=True), True)
    print('IL_FEEDBACK_BATCHING_DSW_PARITY_PASS', hardware, checks, flush=True)


def real16_worker(a):
    environment('IL_v1_feedback_batch_kernel/real16/'+str(a.rank)); check_code()
    import numpy as np, torch, concurrent.futures, multiprocessing
    from b13_il_library import Inputs, head
    from b13_mixed_feedback import score, score_init
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = RUN/'full_feedback/v1/K8/merged/v1/L2/COMPLETE.json'; pack = read(source)
    shifts = np.load(pack['arrays']['delta'], mmap_mode='r'); reference = np.load(pack['arrays']['trajectories'], mmap_mode='r')
    panel = read(ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1/REAL16_PANEL.json')
    ids = panel['indices'][a.rank::a.world]
    meta = read(NV/'resources/DATA.json'); native = head()
    reader = Inputs(RUN/'input_cache_post/v1/COMPLETE.json'); checks = []
    # Twenty-one upper-bounds the largest K10 OOF batch. Repeated candidates are
    # only an engineering stress test, never a research expert library.
    columns = np.arange(21) % 9
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'), initializer=score_init) as scorer:
        for i in ids:
            data = reader.one(i); z = torch.tensor(data['z'], device='cuda')[None]
            aux = torch.tensor(data['aux'], device='cuda')[None]; mask = torch.tensor(data['mask'], device='cuda')
            delta = torch.tensor(np.array(shifts[i, columns]), device='cuda')
            _, plans = candidate_chains(native, z, aux, mask, delta, meta['rows'][i]['token']); plans = plans.cpu().numpy()
            expected = np.asarray(reference[i, columns]); error = float(abs(plans-expected).max())
            assert plans.shape == (21,5,8,3) and np.isfinite(plans).all() and error < 2e-4, (i,error)
            row = dict(meta['rows'][i], domain='REAL_REPLAY'); metric = row['metric_cache']; old = '/mnt/sjc_workspace/ReCogDrive/'
            if metric.startswith(old): metric = str(W/metric[len(old):]); row['metric_cache'] = metric
            records = [dict(arm=kind+'_'+str(k),seed_index=n,trajectory=values[k,n].tolist())
                       for kind,values in [('serial',expected),('batch',plans)] for k in range(21) for n in range(5)]
            feedback = scorer.submit(score,dict(row=row,token=row['token'],metric_cache=metric,metric_sha256=sha(metric),
                scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=records)).result(timeout=1800)
            lookup = {(r['arm'],r['seed_index']):r['score'] for r in feedback}; maximum = 0.
            assert len(feedback) == 210
            for k in range(21):
                for n in range(5):
                    left,right = lookup[('serial_'+str(k),n)],lookup[('batch_'+str(k),n)]
                    maximum = max(maximum,100*abs(left['score']-right['score']))
                    assert left['no_at_fault_collisions'] == right['no_at_fault_collisions']
                    assert left['drivable_area_compliance'] == right['drivable_area_compliance']
            assert maximum <= .001,(i,maximum)
            checks.append(dict(index=i,maximum_trajectory_error=error,maximum_PDMS_error=maximum))
    atomic(ROOT/f'stage4_il_v1_clean/engineering_batch_feedback_v1/real16/rank{a.rank:03d}/COMPLETE.json',dict(
        status='PASS_B13_IL_FEEDBACK_BATCH_REAL16_RANK',time=stamp(),rank=a.rank,world=a.world,checks=checks,
        peak_GPU_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(0),
        physical_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']),True)


def real16_pool():
    check_code(); devices = os.environ['CUDA_VISIBLE_DEVICES'].split(','); assert len(devices) == 16
    base = ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1'; meta = read(NV/'resources/DATA.json')
    import numpy as np
    baseline = np.load(read(ROOT/'stage4_il_v1_clean/base/COMPLETE.json')['components_path'],mmap_mode='r')
    train = np.array(meta['indices']['TRAIN']); quality = baseline[train,0,0]*100; ids = []
    for selector,count in [(quality<70,32),((quality>=70)&(quality<=90),32),(quality>90,64)]:
        ids.extend(sorted(train[selector].tolist(),key=lambda i:hashlib.sha256(('IL-batching-real16|'+meta['rows'][i]['token']).encode()).hexdigest())[:count])
    assert len(ids) == len(set(ids)) == 128
    atomic(base/'REAL16_PANEL.json',dict(status='FROZEN_B13_BATCH_REAL16_ENGINEERING_ONLY_PANEL',time=stamp(),indices=ids,
        only_TRAIN=True,not_a_research_candidate_library=True),True)
    folder=base/'real16/launch';folder.mkdir(parents=True,exist_ok=False);children=[]
    for rank in range(64):
        log=(folder/f'rank{rank:03d}.log').open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'real16_worker','--rank',str(rank),'--world','64'],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
    failures=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:failures.append(dict(rank=rank,returncode=rc))
    assert not failures,failures
    proofs=[read(base/f'real16/rank{r:03d}/COMPLETE.json') for r in range(64)]
    actual=[r['index'] for proof in proofs for r in proof['checks']]
    assert sorted(actual)==sorted(ids)
    atomic(base/'REAL16_GATE.json',dict(status='PASS_B13_IL_CANDIDATE_BATCHING_TRUE16_AND_REAL_PDMS',time=stamp(),
        ranks=64,GPUs=16,concurrent_inference_processes_per_GPU=4,scenes=len(ids),candidates=21,noises=5,
        maximum_trajectory_error=max(r['maximum_trajectory_error'] for proof in proofs for r in proof['checks']),
        maximum_PDMS_error=max(r['maximum_PDMS_error'] for proof in proofs for r in proof['checks']),
        per_process_peak_GPU_bytes=max(p['peak_GPU_bytes'] for p in proofs),source=ref(base/'REAL16_PANEL.json'),
        formal_training_not_run=True,root_semantic_review_required=True),True)
    print('IL_FEEDBACK_BATCHING_TRUE16_PARITY_PASS',flush=True)


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',nargs='?',default='smoke',choices=['smoke','real16_worker','real16_pool'])
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args()
    real16_worker(a) if a.action=='real16_worker' else real16_pool() if a.action=='real16_pool' else smoke()
