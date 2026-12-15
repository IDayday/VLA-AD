"""Read-only scientific content checks for long evaluation/cache tasks, no scheduling.

The administrative training checks already cover native updates. This foreground
waiter fills the evaluation-side gap using committed inputs/outputs, never GPU
utilization or process survival alone. Existing late checks are labelled late.
"""
from b22_common_v1 import *
import pickle, traceback

POOL = Path('/mnt/workspace/compute-pool/pools/main')
STATE = ROOT/'resources/evaluation_content_wait_v2'


def check(task, started, age):
    import numpy as np
    args = [str(v).replace('{workspace}',str(W.parent)) for v in task['argv']]
    if '--group' not in args:return None
    group = args[args.index('--group')+1]
    assert group in GROUPS
    if any(Path(str(v)).name in ['b22_score_v2.py','b22_score_v3.py'] for v in args):
        name = args[args.index('--name')+1]
        folder = ROOT/'evaluation'/group/name
        prediction = read(folder/'COMPLETE.json')
        spec = read(prediction['spec']['path'])
        assert prediction['weights'] == spec.get('weights')
        assert prediction['scenes'] == len(spec['indices']) and prediction['noises'] == 5
        chunks = sorted((folder/'official_v2').glob('chunk*.pkl'))
        assert chunks, 'no_committed_actual_score_chunk_after_five_minutes'
        from b22_v2_cpu_v1 import initialize, final
        initialize()
        path = chunks[0]
        with path.open('rb') as f:
            records = pickle.load(f)
        assert [v['index'] for v in records] == spec['indices'][:len(records)]
        assert len(records) == min(512,len(spec['indices']))
        for row in records[:2]:
            assert len(row['records']) == 5
            for value in row['records']:
                assert np.isfinite(value['ego_simulated_states']).all()
                score = final(value,float('nan'))
                assert np.isfinite(score) and -1e-8 <= score <= 100+1e-8
        return dict(kind='official_CPU_scoring',prediction_identity=True,
            committed_chunks=len(chunks),first_chunk_exact_indices=True,
            sampled_actual_scene_noise_records=10,simulated_states_finite=True,
            scalar_without_incoming_EC_range_check_not_final_policy_score=True,
            complete_current_policy_EC_reaggregation_still_required=True,
            source=ref(path))
    if any(Path(str(v)).name == 'b22_evaluate_v1.py' for v in args):
        spec_path = args[args.index('--spec')+1]
        spec = read(spec_path)
        name = args[args.index('--name')+1]
        folder = ROOT/'evaluation'/group/name
        workers = 16*int(args[args.index('--processes')+1])
        lives = [read(folder/f'rank{rank:03d}/LIVE.json') for rank in range(workers)]
        assert all(v['done'] > 0 and v['done'] <= v['total'] for v in lives)
        scope = args[args.index('--cache-scope')+1] if '--cache-scope' in args else 'formal'
        cache = ROOT/'cold_start'/group/scope
        mapping = np.load(cache/'mapping.npy')
        checked = []
        for i in spec['indices'][:3]:
            rank,offset = map(int,mapping[i])
            assert rank >= 0 and offset >= 0
            p = cache/f'rank{rank:03d}'
            z = np.load(p/'z.npy',mmap_mode='r')[offset]
            aux = np.load(p/'aux.npy',mmap_mode='r')[offset]
            assert z.shape == (2800,384) and aux.shape == (24,)
            assert np.isfinite(z).all() and np.isfinite(aux).all()
            checked.append(i)
        return dict(kind='native_G5_prediction',population=spec['population'],
            frozen_input_spec=ref(spec_path),logical_workers=workers,
            committed_progress_scenes=sum(v['done'] for v in lives),
            sampled_cached_input_indices=checked,input_shape_and_finiteness=True,
            intermediate_trajectory_array_not_published_by_frozen_evaluator=True,
            full_trajectory_finiteness_noise_identity_and_merge_checked_at_completion=True)
    if any(Path(str(v)).name in ['b22_test_cache_v2.py','b22_test_cache_v3.py'] for v in args):
        scope = args[args.index('--scope')+1]
        folder = ROOT/'cold_start'/group/scope
        ranks = sorted(folder.glob('rank*/COMMITTED.json'))
        assert len(ranks) == 32
        commits = [read(p) for p in ranks]
        assert all(v['rows'] > 0 for v in commits)
        for path in ranks[:3]:
            assert np.isfinite(np.load(path.parent/'z.npy',mmap_mode='r')[0]).all()
            assert np.isfinite(np.load(path.parent/'aux.npy',mmap_mode='r')[0]).all()
            assert not (path.parent/'GT.npy').exists() and not (path.parent/'Base_S0.npy').exists()
        return dict(kind='unlabelled_TEST_raw_prefix',committed_rows=sum(v['rows'] for v in commits),
            logical_workers=32,sampled_committed_inputs=3,no_GT_or_Base_mining_arrays=True,
            frozen_selection=ref(__import__('b22_test_cache_v3').frozen_selection(group)))
    return None


def main():
    STATE.mkdir(parents=True,exist_ok=True)
    while True:
        ignored = read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['mapping']
        for p in sorted((ROOT/'resources/submissions').glob('*.json')):
            ident = p.stem
            out = STATE/'checks'/(ident+'.json')
            attention = STATE/'attention'/(ident+'.json')
            if ident in ignored or out.exists() or attention.exists() or (POOL/'results'/p.name).exists():
                continue
            start = POOL/'claims'/ident/'STARTED.json'
            if not start.exists():
                continue
            started = read(start)
            age = time.time()-datetime.datetime.fromisoformat(started['time']).timestamp()
            if age < 300:
                continue
            task = read(POOL/'tasks'/p.name)
            try:
                result = check(task,started,age)
                if result:
                    save(out,dict(status='PASS_B22_EVALUATION_STAGE_COMMITTED_CONTENT',time=stamp(),
                        task=ident,elapsed_seconds=age,late_if_over_ten_minutes=age>600,
                        allocated_devices=len(started['allocation']['devices']),evidence=result,
                        no_scientific_task_or_public_scheduler_changed=True))
                    print(json.dumps(dict(event='B22_PASSIVE_CONTENT_CHECK_PASS',time=stamp(),task=ident,late=age>600)),flush=True)
            except Exception:
                save(attention,dict(status='B22_EVALUATION_CONTENT_NEEDS_REVIEW',time=stamp(),task=ident,traceback=traceback.format_exc()))
                print(json.dumps(dict(event='B22_EVALUATION_CONTENT_NEEDS_REVIEW',time=stamp(),task=ident,source=str(attention))),flush=True)
        save(STATE/'LIVE.json',dict(status='ACTIVE_READ_ONLY_EVALUATION_CONTENT_WAITER',time=stamp(),pid=os.getpid(),no_GPU_work=True),replace=True)
        time.sleep(60)


if __name__ == '__main__':
    main()
