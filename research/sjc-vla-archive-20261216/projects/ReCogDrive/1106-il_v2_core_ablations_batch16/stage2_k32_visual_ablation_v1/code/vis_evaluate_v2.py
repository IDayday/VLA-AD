"""Ordinary F choices and exact cached original-G mixed-policy EC evaluation."""
from vis_common_v1 import *
import argparse
import math
import resource
import socket
import subprocess
import time


def epochs_for(a):
    if a.frozen:
        return [read(ROOT / a.mode / 'workflow_v1/F_FROZEN.json')['epoch']]
    return list(range(5)) if a.epochs == 'all' else [int(e) for e in a.epochs.split(',')]


def rank(a):
    setup('choices_' + a.mode + '_' + str(a.rank))
    import numpy as np
    import torch
    from b8s2_model_v1 import native_parts
    from vis_model_v1 import Joint
    from vis_data_v2 import Features
    cfg = read(ROOT / 'configs' / (a.mode + '.json'))
    sources = read(cfg['source_manifest']['path'])
    meta = read(NV / 'resources/DATA.json')
    torch.set_num_threads(1); torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter(); cpu = time.process_time(); torch.cuda.reset_peak_memory_stats()
    parts, _ = native_parts(); parts.cuda().eval().requires_grad_(False)
    model = Joint(parts, a.mode).cuda().eval().requires_grad_(False)
    cache = np.load(read(sources['behavior_prediction']['path'])['result']['path'])
    assert np.array_equal(cache['indices'], np.arange(115434))
    plans = cache['trajectories']; cache.close()
    # Preserve the formal baseline's 256-global-row position-encoding batches;
    # only the F evaluation itself uses 128-scene chunks. Rebatching even this
    # frozen MLP can alter floating-point ties between close candidates.
    with torch.no_grad():
        queries = torch.cat([parts['position'](torch.tensor(plans[j:j+256], device='cuda').flatten(2)).detach()
                             for j in range(0, len(plans), 256)])
    del plans
    ego = np.load(B8 / 'cache/native_scene_v1/ego.npy', mmap_mode='r')
    features = Features(raw_fallback=not (ROOT / 'cache/pooled_v1/COMPLETE.json').exists()) if a.mode == 'REUSE_RCD' else None
    ix = np.asarray(meta['indices'][a.population], np.int64)
    if a.limit:
        ix = ix[:a.limit]
    chunks = [ix[j:j+128] for j in range(0, len(ix), 128)]
    emitted = []
    raw_cache = {}
    emitted_scenes = 0
    for epoch in epochs_for(a):
        weight = Path(cfg['workflow_root']) / 'F' / a.weight_scope / f'epoch{epoch}/weights.pt'
        value = torch.load(weight, map_location='cpu', weights_only=False, mmap=True)
        model.attention.load_state_dict(value['attention']); model.heads.load_state_dict(value['heads'])
        if model.adapter is not None:
            model.adapter.load_state_dict(value['scene_adapter'])
        indices = []; scores = []; logits_all = []
        with torch.no_grad():
            for j in range(a.rank, len(chunks), a.world):
                ii = chunks[j]
                query = queries[ii]
                ee = torch.tensor(np.array(ego[ii]), device='cuda')
                if features:
                    for index in ii:
                        if int(index) not in raw_cache:
                            raw_cache[int(index)] = features.one(index)
                    scene = torch.stack([raw_cache[int(index)] for index in ii]).pin_memory().cuda(non_blocking=True)
                else:
                    scene = None
                logits, score = model(query, ee, scene)
                indices.append(ii); scores.append(score.cpu().numpy()); logits_all.append(logits.cpu().numpy())
                emitted_scenes += len(ii)
                save(Path(cfg['workflow_root']) / 'choices' / a.scope / a.population / 'launch' / f'rank{a.rank:02d}_PROGRESS.json',
                    dict(time=stamp(), cumulative_scene_epochs=emitted_scenes, epoch=epoch, rank=a.rank), replace=True)
                # A public task has one monotone progress stream. Only its
                # launcher emits it; sixteen unequal shards must not race.
                if os.environ.get('VIS_QUIET_RANK_PROGRESS') != '1':
                    progress(emitted_scenes, sum(len(c) for c in chunks[a.rank::a.world])*len(epochs_for(a)),
                        'VIS_' + a.population + '_' + a.scope)

        ids = np.concatenate(indices) if indices else np.empty(0, np.int64)
        ss = np.concatenate(scores) if scores else np.empty((0, 33), np.float32)
        ll = np.concatenate(logits_all) if logits_all else np.empty((0, 33, 6), np.float32)
        out = Path(cfg['workflow_root']) / 'choices' / a.scope / a.population / f'epoch{epoch}'
        out.mkdir(parents=True, exist_ok=True)
        path = out / f'rank{a.rank:02d}.npz'; assert not path.exists()
        np.savez(path, indices=ids, scores=ss, component_logits=ll, choice=ss.argmax(1))
        save(out / f'rank{a.rank:02d}.json', dict(status='PASS_VISUAL_F_CHOICE_RANK', time=stamp(),
            mode=a.mode, population=a.population, epoch=epoch, rank=a.rank, world=a.world,
            scenes=len(ids), result=ref(path), weight=ref(weight), no_labels_read_for_forward=True,
            CPU_seconds=time.process_time()-cpu, cumulative_wall_seconds=time.perf_counter()-start,
            peak_GPU_bytes=torch.cuda.max_memory_allocated(), engineering_only=bool(a.limit)))
        emitted.append(epoch)
    print('VISUAL_CHOICE_RANK_COMPLETE', a.mode, a.population, a.rank, emitted, flush=True)


def launch(a):
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    assert len(devices) == len(set(devices)) == 16
    cfg = read(ROOT / 'configs' / (a.mode + '.json'))
    folder = Path(cfg['workflow_root']) / 'choices' / a.scope / a.population / 'launch'
    folder.mkdir(parents=True, exist_ok=False)
    jobs = []
    try:
        for r, device in enumerate(devices):
            log = (folder / f'rank{r:02d}.log').open('x')
            cmd = [sys.executable, '-u', '-B', str(ROOT / 'code/vis_evaluate_v2.py'), 'rank', '--mode', a.mode,
                '--population', a.population, '--scope', a.scope, '--weight-scope', a.weight_scope,
                '--rank', str(r), '--world', '16', '--epochs', a.epochs]
            if a.frozen:
                cmd += ['--frozen']
            if a.limit:
                cmd += ['--limit', str(a.limit)]
            jobs.append((subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device, VIS_QUIET_RANK_PROGRESS='1'), stdout=log, stderr=subprocess.STDOUT), log, r))
        meta = read(NV / 'resources/DATA.json')
        population_scenes = min(len(meta['indices'][a.population]), a.limit) if a.limit else len(meta['indices'][a.population])
        total_scene_epochs = population_scenes * len(epochs_for(a))
        last_progress = -1
        while any(p.poll() is None for p, _, _ in jobs):
            completed_scene_epochs = sum(read(q)['cumulative_scene_epochs'] for q in folder.glob('rank??_PROGRESS.json'))
            if completed_scene_epochs != last_progress:
                progress(completed_scene_epochs, total_scene_epochs, 'VIS_choices_' + a.population + '_' + a.scope)
                last_progress = completed_scene_epochs
            failed = [(r, p.returncode) for p, _, r in jobs if p.poll() not in [None, 0]]
            assert not failed, failed
            time.sleep(10)
        assert all(p.returncode == 0 for p, _, _ in jobs)
        assert sum(read(q)['cumulative_scene_epochs'] for q in folder.glob('rank??_PROGRESS.json')) == total_scene_epochs
        progress(total_scene_epochs, total_scene_epochs, 'VIS_choices_' + a.population + '_' + a.scope)
        save(folder / 'COMPLETE.json', dict(status='PASS_VISUAL_F_CHOICES_ACTUAL16', time=stamp(),
            mode=a.mode, population=a.population, epochs=epochs_for(a), world=16, engineering_only=bool(a.limit)))
    finally:
        for p, _, _ in jobs:
            if p.poll() is None:
                p.terminate()
        for p, log, _ in jobs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
            log.close()


def merge(a):
    setup('policy_math')
    import numpy as np
    from b13_v2_policy_math import compose
    cfg = read(ROOT / 'configs' / (a.mode + '.json'))
    meta = read(NV / 'resources/DATA.json')
    source = read(read(cfg['source_manifest']['path'])['feedback']['path'])
    ix = np.asarray(meta['indices'][a.population], np.int64)
    lookup = {int(i): j for j, i in enumerate(ix)}
    previous = np.load(source['previous'])
    prev = np.asarray([lookup.get(int(previous[i]), -1) for i in ix])
    terms = np.array(np.load(source['arrays']['terms'], mmap_mode='r')[ix])
    edge = np.array(np.load(source['arrays']['edge'], mmap_mode='r')[ix])
    start = time.perf_counter(); cpu = time.process_time()
    for epoch in epochs_for(a):
        folder = Path(cfg['workflow_root']) / 'choices' / a.scope / a.population / f'epoch{epoch}'
        pieces = [np.load(read(folder / f'rank{r:02d}.json')['result']['path']) for r in range(16)]
        ids = np.concatenate([p['indices'] for p in pieces])
        ss = np.concatenate([p['scores'] for p in pieces]); ll = np.concatenate([p['component_logits'] for p in pieces])
        assert len(ids) == len(np.unique(ids)) == len(ix)
        order = np.argsort(ids); inverse = {int(i): j for j, i in enumerate(ids[order])}
        use = np.asarray([inverse[int(i)] for i in ix]); ss = ss[order][use]; ll = ll[order][use]
        assert np.isfinite(ss).all() and np.isfinite(ll).all()
        choice = ss.argmax(1)
        selected = compose(terms, edge, prev, choice)
        base = compose(terms, edge, prev, np.zeros(len(ix), np.int64))
        expected = dict(TRAIN=91.1200528928818, TUNE=90.68569827006704, TEST=86.30030967784087)[a.population]
        assert abs(float(base.mean())-expected) < 1e-9
        out = Path(cfg['workflow_root']) / 'evaluation' / a.population / f'epoch{epoch}'
        out.mkdir(parents=True, exist_ok=True)
        path = out / 'RESULTS.npz'; assert not path.exists()
        np.savez(path, indices=ix, scores=ss, component_logits=ll, choice=choice, selected_per_noise=selected, Base_per_noise=base)
        save(out / 'COMPLETE.json', dict(status='PASS_VISUAL_F_FULL_ORDINARY_ACTUAL_JOINT_EC', time=stamp(),
            mode=a.mode, population=a.population, epoch=epoch, scenes=len(ix), ePDMS=float(selected.mean()),
            Base_ePDMS=float(base.mean()), delta=float((selected-base).mean()), per_noise=selected.mean(0).tolist(),
            result=ref(path), single_front=True, fixed_choice_S0_S4=True, actual_joint_policy_EC=True,
            same_frozen_original_G_and_A_and_experts=True, CPU_seconds=time.process_time()-cpu,
            cumulative_wall_seconds=time.perf_counter()-start, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print('VISUAL_ORDINARY_FULL_RESULT', a.mode, a.population, epoch, float(selected.mean()), flush=True)


def freeze(a):
    cfg = read(ROOT / 'configs' / (a.mode + '.json'))
    root = Path(cfg['workflow_root'])
    rows = [read(root / f'evaluation/TUNE/epoch{e}/COMPLETE.json') for e in range(5)]
    assert all(r['scenes'] == 17475 and r['actual_joint_policy_EC'] for r in rows)
    chosen = max(rows, key=lambda r: (r['ePDMS'], -r['epoch']))
    epoch = chosen['epoch']
    save(root / 'F_FROZEN.json', dict(status='PASS_VISUAL_F_FROZEN_BY_FULL_TUNE', time=stamp(), mode=a.mode,
        epoch=epoch, TUNE_ePDMS=chosen['ePDMS'], uses_TEST=False,
        F=ref(root / f'F/formal/epoch{epoch}/weights.pt'),
        all_five_complete_TUNE=[ref(root / f'evaluation/TUNE/epoch{e}/COMPLETE.json') for e in range(5)],
        original_A_E4=cfg['original_A_E4'], no_original_G_A_or_library_update=True))
    print('VISUAL_F_FROZEN_BY_ALL_TUNE', a.mode, epoch, chosen['ePDMS'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['rank', 'launch', 'merge', 'freeze'])
    p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    p.add_argument('--population', choices=['TRAIN', 'TUNE', 'TEST'], default='TUNE')
    p.add_argument('--scope', default='formal'); p.add_argument('--weight-scope', default='formal')
    p.add_argument('--rank', type=int, default=0); p.add_argument('--world', type=int, default=16)
    p.add_argument('--epochs', default='all')
    p.add_argument('--frozen', action='store_true'); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); globals()[a.action](a)
