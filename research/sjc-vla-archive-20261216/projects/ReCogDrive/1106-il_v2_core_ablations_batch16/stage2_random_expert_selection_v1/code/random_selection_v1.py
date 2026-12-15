"""Frozen learned bank, no routing: three independently seeded fixed-scene policies.

Only reads accepted original candidate trajectories and exact v2 EC edge tables.
No model training, new action-head inference, or privileged selection is used.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, os, resource, sys, time, uuid
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W = ROOT.parents[1]
B16 = ROOT.parent
NV = W / '1102-navsim_v2_epdms_evaluation'
SEEDS = (20261026, 20261027, 20261028)
POPS = ('TRAIN', 'TUNE', 'TEST')

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def ref(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))

def save(path, value):
    path = Path(path).resolve()
    assert path.is_relative_to(ROOT) and not path.exists(), path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.link(temp, path)
    temp.unlink()

def save_npz(path, **arrays):
    path = Path(path).resolve()
    assert path.is_relative_to(ROOT) and not path.exists(), path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('wb') as f:
        np.savez(f, **arrays)
    os.link(temp, path)
    temp.unlink()
    return ref(path)

def inputs():
    main = read(B16 / 'resources/NEW_BASELINE.json')
    assert main['K'] == 32 and main['dose'] == 1. and main['seed'] == 20261027
    assert main['epoch'] == 4 and main['no_CEM'] and main['no_synthetic']
    feedback = read(main['feedback']['path'])
    assert ref(main['feedback']['path']) == main['feedback']
    assert feedback['scenes'] == 115434 and feedback['K'] == 32 and feedback['dose'] == 1.
    assert read(feedback['official_mixed_policy_gate']['path'])['status'].startswith('PASS_')
    meta = read(NV / 'resources/DATA.json')
    return main, feedback, meta

def mixed(terms, edge, previous, indices, choice):
    """Exact existing compose() algebra, gathering only selected matrix entries."""
    indices = np.asarray(indices, np.int64)
    choice = np.asarray(choice, np.int64)
    where = np.full(len(previous), -1, np.int64)
    where[indices] = np.arange(len(indices))
    prior_global = previous[indices]
    valid = prior_global >= 0
    prior_local = np.full(len(indices), -1, np.int64)
    prior_local[valid] = where[prior_global[valid]]
    assert np.all(prior_local[valid] >= 0), 'No cross-population/missing adjacent scenes allowed'
    selected = np.asarray(terms[indices, choice], np.float64)
    result = selected[:, :, 2].copy()
    positions = np.flatnonzero(valid)
    ec = np.asarray(edge[indices[positions], :, choice[positions], choice[prior_local[positions]]], np.float64)
    assert ec.shape == (len(positions), 5) and np.isin(ec, [0., 1.]).all()
    result[positions] = selected[positions, :, 0] + ec * (selected[positions, :, 1] - selected[positions, :, 0])
    assert np.isfinite(result).all()
    return result, prior_local

def precommit():
    main, feedback, meta = inputs()
    n = feedback['scenes']
    assert len(meta['rows']) == n
    assert [len(meta['indices'][p]) for p in POPS] == [85813, 17475, 12146]
    policies = {}
    for seed in SEEDS:
        # Each seed draws all scenes once in the unchanged canonical row order.
        # Labels, previous choices, and other seeds do not affect any draw.
        choice = np.random.default_rng(seed).integers(0, 33, size=n, dtype=np.int64)
        policies[str(seed)] = save_npz(ROOT / f'manifests/choices_s{seed}.npz', indices=np.arange(n), choice=choice)
    save(ROOT / 'manifests/FROZEN_PROTOCOL_V1.json', dict(
        status='FROZEN_BEFORE_RANDOM_POLICY_EVALUATION', time=stamp(),
        baseline=ref(B16 / 'resources/NEW_BASELINE.json'), feedback=main['feedback'],
        populations={p: len(meta['indices'][p]) for p in POPS},
        seeds=list(SEEDS), seed_type='random selection seed, not training or library seed',
        choices=policies, candidates=33, distribution='uniform Base plus all 32 learned experts',
        selection='once per scene, same expert for S0-S4', no_routing=True,
        no_truth_or_prediction_used_for_choice=True, no_seed_search=True,
        primary='minimum TEST mean of exactly these three seeds; use that same seed for TRAIN/TUNE primary rows',
        report_all_seeds=True, report_mean_and_sample_std=True,
        warning='The worst of three is not the expected performance of a uniform random policy.',
        exact_mixed_policy_EC=True, cached_native_outputs_reused=True,
        no_new_GPU_inference=True, source_code=ref(__file__)))

def smoke():
    main, feedback, meta = inputs()
    terms = np.load(feedback['arrays']['terms'], mmap_mode='r')
    edge = np.load(feedback['arrays']['edge'], mmap_mode='r')
    previous = np.load(feedback['previous'], mmap_mode='r')
    # Small closed-under-predecessor subgraph; compare independent accepted scalar implementation.
    start = np.array(meta['indices']['TEST'][:256], np.int64)
    closed = set(map(int, start))
    for item in list(closed):
        j = int(previous[item])
        while j >= 0 and j not in closed:
            closed.add(j)
            j = int(previous[j])
    ids = np.array(sorted(closed), np.int64)
    sys.path.insert(0, str(B16 / 'frozen/train_v1'))
    from b13_v2_policy_math import compose
    errors = []
    for seed in SEEDS:
        choice = np.random.default_rng(seed).integers(0, 33, len(ids), dtype=np.int64)
        actual, prior = mixed(terms, edge, previous, ids, choice)
        expected = compose(np.asarray(terms[ids]), np.asarray(edge[ids]), prior, choice)
        error = float(np.max(np.abs(actual - expected)))
        assert error < 1e-10
        errors.append(error)
    save(ROOT / 'engineering/DSW_CPU_SMOKE_V1.json', dict(
        status='PASS_RANDOM_POLICY_CPU_MATH_AND_CACHE_SMOKE', time=stamp(),
        scenes=len(ids), seeds=list(SEEDS), noises=5, maximum_errors=errors,
        CPU_only=True, no_DLC_single_GPU_smoke=True,
        existing_official_mixed_policy_gate=feedback['official_mixed_policy_gate']))
    print('RANDOM_SELECTION_DSW_CPU_SMOKE_PASS', errors, flush=True)

def evaluate():
    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_SELF)
    frozen = read(ROOT / 'manifests/FROZEN_PROTOCOL_V1.json')
    assert frozen['seeds'] == list(SEEDS) and frozen['candidates'] == 33
    assert ref(__file__) == frozen['source_code']
    assert read(ROOT / 'engineering/DSW_CPU_SMOKE_V1.json')['status'].startswith('PASS_')
    main, feedback, meta = inputs()
    terms = np.load(feedback['arrays']['terms'], mmap_mode='r')
    edge = np.load(feedback['arrays']['edge'], mmap_mode='r')
    trajectories = np.load(feedback['arrays']['trajectories'], mmap_mode='r')
    previous = np.load(feedback['previous'], mmap_mode='r')
    assert terms.shape == (115434, 33, 5, 3)
    assert edge.shape == (115434, 5, 33, 33) and edge.dtype == np.uint8
    assert trajectories.shape == (115434, 33, 5, 8, 3)
    root = Path(main['scorer']['path']).parent / 'evaluation'
    rows = []
    parity = []
    selected_outputs = {}
    expected_base = {r['population']: r['Base_ePDMS'] for r in feedback['rows']}
    for pop in POPS:
        ids = np.array(meta['indices'][pop], np.int64)
        reference = read(root / pop / 'COMPLETE.json')
        z = np.load(reference['result']['path'])
        assert np.array_equal(z['indices'], ids)
        base, _ = mixed(terms, edge, previous, ids, np.zeros(len(ids), np.int64))
        replay, _ = mixed(terms, edge, previous, ids, z['choice'])
        error = float(np.max(np.abs(replay - z['selected_per_noise'])))
        base_error = float(np.max(np.abs(base - z['Base_per_noise'])))
        assert max(error, base_error) < 1e-8
        assert abs(base.mean() - expected_base[pop]) < 1e-8
        parity.append(dict(population=pop, scenes=len(ids), main_maximum_error=error,
                           Base_maximum_error=base_error, main_ePDMS=float(replay.mean()),
                           Base_ePDMS=float(base.mean()), reference=ref(root / pop / 'COMPLETE.json')))
        for seed in SEEDS:
            policy_path = frozen['choices'][str(seed)]
            assert ref(policy_path['path']) == policy_path
            policy = np.load(policy_path['path'])
            assert np.array_equal(policy['indices'], np.arange(115434))
            choice = policy['choice'][ids]
            score, _ = mixed(terms, edge, previous, ids, choice)
            # Check every reused selected trajectory is finite, without copying the full cache.
            digest = hashlib.sha256()
            for j in range(0, len(ids), 1024):
                chunk = np.asarray(trajectories[ids[j:j+1024], choice[j:j+1024]])
                assert np.isfinite(chunk).all()
                digest.update(chunk.tobytes())
            result = save_npz(ROOT / f'results/s{seed}/{pop}/RESULTS.npz', indices=ids,
                              choice=choice, selected_per_noise=score, Base_per_noise=base,
                              main_per_noise=replay)
            row = dict(population=pop, seed=seed, scenes=len(ids), ePDMS=float(score.mean()),
                       Base_ePDMS=float(base.mean()), delta_Base=float((score-base).mean()),
                       main_ePDMS=float(replay.mean()), delta_main=float((score-replay).mean()),
                       per_noise=score.mean(0).tolist(), choice_counts=np.bincount(choice, minlength=33).tolist(),
                       Base_choice_fraction=float((choice == 0).mean()),
                       selected_trajectory_sha256=digest.hexdigest(), result=result,
                       exact_selected_policy_EC=True, fixed_scene_choice_S0_S4=True)
            save(ROOT / f'results/s{seed}/{pop}/COMPLETE.json', dict(status='COMPLETE_RANDOM_POLICY_POPULATION', time=stamp(), **row))
            rows.append(row)
            selected_outputs[pop, seed] = score.mean(1)
            print(json.dumps(dict(event='RANDOM_POLICY_POPULATION_DONE', **{k: row[k] for k in ['population','seed','scenes','ePDMS','delta_Base','delta_main']})), flush=True)
    primary_seed = min((r for r in rows if r['population'] == 'TEST'), key=lambda r: (r['ePDMS'], r['seed']))['seed']
    summaries = []
    for pop in POPS:
        scores = np.array([r['ePDMS'] for r in rows if r['population'] == pop])
        summaries.append(dict(population=pop, mean=float(scores.mean()), sample_std=float(scores.std(ddof=1)),
                              minimum=float(scores.min()), maximum=float(scores.max())))
    after = resource.getrusage(resource.RUSAGE_SELF)
    costs = dict(wall_seconds=time.monotonic()-start,
                 measured_process_CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
                 peak_RSS_KiB=after.ru_maxrss, new_GPU_hours=0.,
                 allocated_CPU_cores=len(os.sched_getaffinity(0)),
                 inference='reused original frozen bank native-head outputs; no new inference',
                 historical_feedback_cost='reused original feedback; not claimed free at initial creation',
                 pool_task=os.environ.get('COMPUTE_POOL_TASK_ID'),
                 no_cached_input_deployment_latency_claim=True)
    save(ROOT / 'analysis/COST_V1.json', costs)
    save(ROOT / 'analysis/MAIN_BASE_REPLAY_GATE_V1.json', dict(status='PASS_FULL_THREE_POP_MAIN_BASE_REPLAY', time=stamp(), rows=parity))
    save(ROOT / 'analysis/RESULTS_V1.json', dict(status='COMPLETE_THREE_RANDOM_POLICIES_PENDING_INDEPENDENT_ACCEPTANCE', time=stamp(),
         protocol=ref(ROOT / 'manifests/FROZEN_PROTOCOL_V1.json'), rows=rows, summaries=summaries,
         primary_seed=primary_seed, primary_criterion='minimum TEST of all three declared seeds',
         primary_rows=[r for r in rows if r['seed'] == primary_seed],
         all_seeds_preserved=True, no_routing=True, uniform33_including_Base=True,
         warning='Worst-seed headline is requested; mean and all three are retained and must be reported.'))
    print('RANDOM_SELECTION_ALL_THREE_COMPLETE', primary_seed, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['precommit', 'smoke', 'evaluate'])
    args = parser.parse_args()
    {'precommit': precommit, 'smoke': smoke, 'evaluate': evaluate}[args.action]()
