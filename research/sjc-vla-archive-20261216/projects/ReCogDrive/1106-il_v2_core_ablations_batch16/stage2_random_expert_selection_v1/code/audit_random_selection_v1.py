"""Independent full-cohort audit; rederive mixed EC from immutable random choices."""
from pathlib import Path
import datetime, hashlib, json, os, time, uuid
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
W = B16.parent
SEEDS = (20261026, 20261027, 20261028)
TASK = 'b16_rselect_eval_three_s52_v1'

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()

def save(path, value):
    path = Path(path)
    assert path.resolve().is_relative_to(ROOT) and not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.link(temp, path)
    temp.unlink()

def main():
    start = time.monotonic()
    protocol = read(ROOT / 'manifests/FROZEN_PROTOCOL_V1.json')
    assert protocol['seeds'] == list(SEEDS)
    main = read(B16 / 'resources/NEW_BASELINE.json')
    feedback = read(main['feedback']['path'])
    metadata = read(W / '1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    completed = read(ROOT / 'analysis/RESULTS_V1.json')
    terms = np.load(feedback['arrays']['terms'], mmap_mode='r')
    edge = np.load(feedback['arrays']['edge'], mmap_mode='r')
    previous = np.load(feedback['previous'])
    populations = metadata['indices']
    all_ids = np.concatenate([populations[p] for p in ['TRAIN','TUNE','TEST']])
    assert np.array_equal(np.sort(all_ids), np.arange(115434))
    assert len(set(all_ids)) == len(all_ids)
    session_sets = [{metadata['rows'][i]['session'] for i in populations[p]} for p in ['TRAIN','TUNE','TEST']]
    assert not any(session_sets[i] & session_sets[j] for i in range(3) for j in range(i))
    proofs = []
    confidence = []
    for seed in SEEDS:
        draw = np.random.default_rng(seed).integers(0, 33, 115434, dtype=np.int64)
        declared = protocol['choices'][str(seed)]
        assert sha(declared['path']) == declared['sha256']
        assert np.array_equal(draw, np.load(declared['path'])['choice'])
        for pop in ['TRAIN','TUNE','TEST']:
            ids = np.array(populations[pop], np.int64)
            z = np.load(ROOT / f'results/s{seed}/{pop}/RESULTS.npz')
            row = next(r for r in completed['rows'] if r['seed'] == seed and r['population'] == pop)
            assert sha(row['result']['path']) == row['result']['sha256']
            assert np.array_equal(z['indices'], ids) and np.array_equal(z['choice'], draw[ids])
            pred = previous[ids]
            live = pred >= 0
            assert np.isin(pred[live], ids).all()
            # Independent chunked reconstruction, with globally keyed predecessor draws.
            score = np.empty((len(ids), 5), np.float64)
            for begin in range(0, len(ids), 4096):
                ii = ids[begin:begin+4096]
                cc = draw[ii]
                pp = previous[ii]
                tt = terms[ii, cc]
                value = tt[:, :, 2].copy()
                valid = pp >= 0
                ec = edge[ii[valid], :, cc[valid], draw[pp[valid]]]
                value[valid] = tt[valid, :, 0] * (1. - ec) + tt[valid, :, 1] * ec
                score[begin:begin+len(ii)] = value
            err = float(np.abs(score - z['selected_per_noise']).max())
            assert err < 1e-8 and abs(score.mean() - row['ePDMS']) < 1e-10
            assert np.array_equal(np.bincount(draw[ids], minlength=33), row['choice_counts'])
            assert abs((score-z['main_per_noise']).mean()-row['delta_main']) < 1e-10
            proofs.append(dict(population=pop, seed=seed, scenes=len(ids), maximum_error=err))
            if pop == 'TEST':
                labels = np.array([metadata['rows'][i]['session'] for i in ids])
                sessions, inverse = np.unique(labels, return_inverse=True)
                counts = np.bincount(inverse)
                sums = np.stack([np.bincount(inverse, weights=(score-z[key]).mean(1))
                                 for key in ['Base_per_noise','main_per_noise']], axis=1)
                rng = np.random.default_rng(20261113)
                batches = []
                for _ in range(40):
                    ix = rng.integers(0, len(sessions), (250,len(sessions)))
                    batches.append(sums[ix].sum(1) / counts[ix].sum(1)[:,None])
                bootstrap = np.concatenate(batches)
                confidence.append(dict(seed=seed, sessions=len(sessions), replicates=10000,
                    delta_Base_95CI=np.quantile(bootstrap[:,0],[.025,.975]).tolist(),
                    delta_main_95CI=np.quantile(bootstrap[:,1],[.025,.975]).tolist(),
                    interpretation='conditional on fixed seed; descriptive, no correction for worst TEST seed selection'))
    expected_seed = min([r for r in completed['rows'] if r['population']=='TEST'], key=lambda r:(r['ePDMS'],r['seed']))['seed']
    assert completed['primary_seed'] == expected_seed
    assert {r['seed'] for r in completed['primary_rows']} == {expected_seed}
    pool = Path('/mnt/workspace/compute-pool/pools/main')
    outcome = read(pool/'results'/(TASK+'.json'))
    started = read(pool/'claims'/TASK/'STARTED.json')
    assert outcome['status']=='COMPLETE' and outcome['returncode']==0
    assert outcome['allocation']['devices']==[] and outcome['allocation']['memory_gb']==8.
    save(ROOT/'acceptance/SCIENCE_V1.json',dict(status='PASS_THREE_RANDOM_POLICIES_INDEPENDENT_FULL_COHORT_AUDIT',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), protocol_sha256=sha(ROOT/'manifests/FROZEN_PROTOCOL_V1.json'),
        proofs=proofs, primary_seed=expected_seed, all_three_seeds_retained=True,
        confidence=confidence, zero_session_overlap=True, all_115434_indices_exactly_once_per_seed=True,
        main_Base_full_replay=read(ROOT/'analysis/MAIN_BASE_REPLAY_GATE_V1.json'),
        formal_task=outcome, actual_start=started['time'], no_new_GPU_computation=True,
        original_cost=read(ROOT/'analysis/COST_V1.json'), audit_wall_seconds=time.monotonic()-start))
    print('RANDOM_SELECTION_INDEPENDENT_AUDIT_PASS', expected_seed, flush=True)

if __name__=='__main__':
    main()
