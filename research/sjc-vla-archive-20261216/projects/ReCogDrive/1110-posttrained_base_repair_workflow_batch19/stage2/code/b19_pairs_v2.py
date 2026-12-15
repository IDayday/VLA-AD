"""Original 24/A64 GT optimization, task-private new-Base adapter and shared queue."""
from b19_common import *
import argparse, importlib.util, types, concurrent.futures, multiprocessing, subprocess

def manifest(branch, phase):
    root = branch_root(branch)
    return read(root / ('pairs/CASES.json' if phase == 'initial' else 'pairs/A64/CASES.json'))

def protocol(branch):
    import b19_metric_v1
    proxy = types.ModuleType('b13_v2_metric'); proxy.score = b19_metric_v1.score
    sys.modules['b13_v2_metric'] = proxy
    source = ROOT / 'frozen/protocol_v1/b13_pair_worker.py'
    spec = importlib.util.spec_from_file_location('b19_unchanged_pair_protocol', source)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.RUN = branch_root(branch)
    module.IL = branch_root(branch) / 'baseline_context'
    return module

def destination(a, case):
    root = branch_root(a.branch) / 'pairs'
    if a.scope != 'formal': return root / 'engineering' / a.phase / a.scope / f'rank{a.rank:03d}' / case['token']
    return (root / 'cases' if a.phase == 'initial' else root / 'A64/cases') / case['token']

def worker(a):
    if a.scope.startswith('DSW'):
        import fcntl
        lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+')
        print('WAITING_SHARED_DSW_SINGLE_GPU_LOCK',a.branch,flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
    setup('pair_worker/' + a.branch + '/' + a.scope + '/' + str(a.rank))
    import torch, numpy as np
    from b19_model_v1 import Model
    from b19_metric_v1 import initialize
    torch.set_num_threads(1); assert torch.cuda.device_count() == 1
    model = Model(a.branch); kernel = protocol(a.branch)
    data = manifest(a.branch, a.phase); selected = data['cases']
    if a.scope.startswith('DSW'): selected = selected[:1]
    elif a.scope == 'real16': selected = (selected * 16)[:16] if len(selected) < 16 else selected[:16]
    cases = selected[a.rank::a.world]
    root = branch_root(a.branch) / 'pairs/workers' / a.phase / a.scope / f'rank{a.rank:03d}'
    steps = (24 if a.phase == 'initial' else 40) if a.scope == 'formal' else 4
    begin = time.monotonic(); rows = []
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize, initargs=(a.branch,)) as pool:
        for case in cases:
            initial = None
            if a.phase == 'A64':
                initial = {}
                for cap in [.005, .02, .1]:
                    previous = read(branch_root(a.branch) / 'pairs/cases' / case['token'] / f'cap{cap:g}/COMPLETE.json')
                    initial[cap] = np.load(previous['selected_artifact']['path'])['request_delta'].copy()
            out = destination(a, case)
            result = kernel.optimize(model, case, pool, out, steps=steps, initial_requests=initial,
                                     lr_factor=.25 if a.phase == 'initial' else .125)
            transfer = kernel.transfer(case, pool, out)
            if a.phase == 'A64':
                for cap in [.005, .02, .1]:
                    prior = read(branch_root(a.branch) / 'pairs/cases' / case['token'] / f'cap{cap:g}/COMPLETE.json')
                    now = read(out / f'cap{cap:g}/COMPLETE.json')
                    assert abs(now['scores'][0]['selection_objective'] - prior['selected']['selection_objective']) < 1e-8
                    assert now['selected']['selection_objective'] >= prior['selected']['selection_objective'] - 1e-8
            rows.append(dict(token=case['token'],index=case['global_index'],result=ref(out/'COMPLETE.json'),
                             transfer=ref(out/'TRANSFER.json'),qualified=result['high_quality_S0']))
            save(root/'LIVE.json',dict(time=stamp(),completed=len(rows),total=len(cases),seconds=time.monotonic()-begin),replace=True)
    save(root/'COMPLETE.json',dict(status='COMPLETE_B19_PAIR_WORKER',branch=a.branch,phase=a.phase,scope=a.scope,
         rank=a.rank,world=a.world,scenes=len(rows),rows=rows,steps=steps,
         physical_device=os.environ.get('CUDA_VISIBLE_DEVICES'),device_name=torch.cuda.get_device_name(0),
         model=model.identity,engineering_only=a.scope!='formal',frozen_parameters_verified=True))
    print('B19_PAIR_WORKER_COMPLETE', a.branch, a.phase, a.scope, a.rank, len(rows), flush=True)

def pool(a):
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(','); assert len(devices) == 16
    folder = branch_root(a.branch) / 'pairs/launches' / a.phase / a.scope / f'pool{a.pool:02d}'
    folder.mkdir(parents=True, exist_ok=False)
    children = []; world = a.world; selected = manifest(a.branch, a.phase)['cases']
    if a.scope == 'real16': world = 16; selected = (selected * 16)[:16] if len(selected)<16 else selected[:16]
    ranks = list(range(a.pool*16, a.pool*16+16))
    total = sum(len(selected[rank::world]) for rank in ranks)
    try:
        for rank, device in zip(ranks, devices):
            log = (folder / f'rank{rank:03d}.log').open('x')
            argv = [sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--branch',a.branch,
                    '--phase',a.phase,'--scope',a.scope,'--rank',str(rank),'--world',str(world)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
            children.append((subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT),log,rank))
        while any(p.poll() is None for p,_,_ in children):
            bad = [(rank,p.returncode) for p,_,rank in children if p.poll() not in [None,0]]
            assert not bad, bad
            done = 0
            for _,_,rank in children:
                path = branch_root(a.branch)/'pairs/workers'/a.phase/a.scope/f'rank{rank:03d}'
                if (path/'COMPLETE.json').exists(): done += read(path/'COMPLETE.json')['scenes']
                elif (path/'LIVE.json').exists(): done += read(path/'LIVE.json')['completed']
            progress(done,total,'b19_GT_'+a.branch+'_'+a.phase+'_'+a.scope)
            time.sleep(10)
        assert all(p.returncode==0 for p,_,_ in children)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_B19_PAIR_POOL',branch=a.branch,phase=a.phase,
             scope=a.scope,pool=a.pool,world=world,scenes=total,actual_gpus=16))
    finally:
        for p,_,_ in children:
            if p.poll() is None: p.terminate()
        for p,log,_ in children:
            try: p.wait(timeout=30)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            log.close()

def gate(a):
    root=branch_root(a.branch);rows=[]
    for rank in range(16):
        p=root/'pairs/workers'/a.phase/'real16'/f'rank{rank:03d}/COMPLETE.json'
        d=read(p);assert d['engineering_only'] and d['steps']==4 and d['scenes']==1
        assert d['frozen_parameters_verified'] and len(d['rows'])==1
        r=read(d['rows'][0]['result']['path']);assert r['base_native_error']<2e-4
        t=read(d['rows'][0]['transfer']['path']);assert t['S0_selection_unchanged']
        for cap in r['caps']:
            c=read(cap['path']);assert len(c['gradients'])==4 and all(__import__('math').isfinite(v) for v in c['gradients'])
        rows.append(ref(p))
    save(root/f'acceptance/REAL16_{a.phase}_V1.json',dict(status='PASS_B19_GT_REAL16_UPDATED_BASE',
         phase=a.phase,branch=a.branch,rows=rows,actual16=True,steps_per_cap=4,
         actual_original_G_and_v2_scores=True,own_neighbors=True,not_formal_pairing=True))
    print('B19_REAL16_GT_GATE_PASS',a.branch,a.phase,flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','gate'])
    p.add_argument('--branch',required=True,choices=BRANCHES);p.add_argument('--phase',default='initial',choices=['initial','A64'])
    p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=96);p.add_argument('--pool',type=int,default=0)
    a=p.parse_args();globals()[a.action](a)
