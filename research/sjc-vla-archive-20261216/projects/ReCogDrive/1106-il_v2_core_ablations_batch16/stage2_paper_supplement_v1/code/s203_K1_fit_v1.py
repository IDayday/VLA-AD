"""IL-only session-held-out strong K1 fitting; no RL lists or TEST selection."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import math
import multiprocessing
import os
import pickle
import sys
import time
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, str(B16 / 'frozen/train_v1'))
import b13_common
from k1_math_v1 import Training


def pkl(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        pickle.dump(data, handle, protocol=5)
    return ref(path)


def prepare():
    b13_common.TASKROOT = ROOT; b13_common.environment('S203_prepare', 'v2')
    import torch
    from threadpoolctl import threadpool_limits
    from b13_expert_fit import modules
    torch.set_num_threads(1)
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    pair = read(baseline['pairs']['path']); z = np.load(pair['artifact']['path'])
    f, s = z['base'].astype(float), z['teacher'].astype(float)
    pair_sessions = np.asarray([row['session'] for row in pair['rows']])
    sessions = np.unique(pair_sessions)
    shuffled = sessions[np.random.default_rng(2026110883).permutation(len(sessions))]
    held_sessions = set(shuffled[:math.ceil(.2 * len(shuffled))])
    held = np.flatnonzero(np.isin(pair_sessions, list(held_sessions)))
    inner = np.flatnonzero(~np.isin(pair_sessions, list(held_sessions)))
    assert len(inner) + len(held) == 2386 and len(inner) > 100 and len(held) > 100
    geo, _ = modules(); folder = ROOT / 'S203_K1'
    states = {}
    with threadpool_limits(limits=1):
        for name, indices in [('INNER', inner), ('ALLTRAIN', np.arange(2386))]:
            delta = s[indices] - f[indices]; rms = np.sqrt(np.square(delta).mean(1))
            space = geo.fit_space(f[indices], s[indices], rms, 'D', 'valid_shared384', 48)
            assert space['status'] == 'VALID_SPACE'
            D0 = float(np.median(rms))
            if name == 'ALLTRAIN':
                original = pickle.loads(Path(read(baseline['fit']['path'])['artifact']['path']).read_bytes())
                assert np.max(abs(space['basis'] @ space['basis'].T - original['basis'] @ original['basis'].T)) < 1e-8
                assert abs(D0 - baseline['D0']) < 1e-10
                D0 = baseline['D0']
            states[name] = dict(basis=space['basis'], center=space['center'], D0=D0,
                                pair_indices=indices, f=f[indices], s=s[indices],
                                source_pair_indices=np.asarray([pair['rows'][i]['global_index'] for i in indices]))
    manifest = read(read(B16 / 'resources/PHYSICAL_INPUTS.json')['cases']['path'])
    train = [row for row in manifest['cases'] if row['population'] == 'TRAIN' and row['session'] in held_sessions]
    classes = [[row for row in train if (row['base_own'][0] < 70 if c == 0 else
               70 <= row['base_own'][0] <= 90 if c == 1 else row['base_own'][0] > 90)] for c in range(3)]
    desired = np.minimum([512, 768, 768], [len(values) for values in classes]).astype(int)
    while int(desired.sum()) < 2048:
        remaining = np.asarray([len(values) for values in classes]) - desired
        k = int(remaining.argmax()); assert remaining[k] > 0
        desired[k] += 1
    rng = np.random.default_rng(2026110884); cal = []
    for c, values in enumerate(classes):
        indices = rng.permutation(len(values))[:desired[c]]
        for index in indices:
            case = values[index]
            cal.append(dict(case, stratum=c, natural_weight=len(values) / len(train) / desired[c]))
    assert len(cal) == 2048 and len({row['global_index'] for row in cal}) == 2048
    assert abs(sum(row['natural_weight'] for row in cal) - 1) < 1e-12
    assert set(row['session'] for row in cal) <= held_sessions
    assert not set(pair_sessions[inner]) & held_sessions
    artifact = pkl(folder / 'FITTING_SOURCES.pkl', states)
    save(folder / 'SOURCE_MANIFEST.json', dict(
        status='FROZEN_B16_S203_IL_ONLY_INNER_CAL_AND_ALLTRAIN', source_pairs=baseline['pairs'],
        artifact=artifact, split_seed=2026110883, CAL_seed=2026110884,
        INNER_pairs=len(inner), held_pairs=len(held), ALLTRAIN_pairs=2386,
        held_sessions=sorted(held_sessions), CAL_cases=cal,
        CAL_natural_population=len(train), CAL_stratum_population=[len(values) for values in classes],
        CAL_stratum_sample=desired.tolist(), fit_initializations=[2026110801, 2026110802],
        widths=[256, 512], checkpoints=[2000, 8000, 16000],
        CAL_rule='Highest natural-weighted mean actual own repair population marginal over five noise draws at lambda1; ties lower steps then lower fitting seed.',
        INNER_basis_and_D0_and_standardization_only_from_INNER=True,
        held_endpoint_MSE_diagnostic_not_used_in_gradient=True, no_RL_lists_or_TEST_used=True))
    print('S203_IL_INNER_CAL_READY', len(inner), len(held), desired.tolist(), flush=True)


def fit(width, seed, stage='INNER', updates=16000):
    b13_common.TASKROOT = ROOT; b13_common.environment(f'S203_fit/{stage}/{width}/{seed}', 'v2')
    import torch
    from threadpoolctl import threadpool_limits
    from b13_expert_fit import modules
    torch.set_num_threads(1); _, ops = modules()
    manifest = read(ROOT / 'S203_K1/SOURCE_MANIFEST.json')
    states = pickle.loads(Path(manifest['artifact']['path']).read_bytes())
    source = states[stage]; B = source['basis']; center = source['center']
    F = (source['f'] - center) @ B; S = (source['s'] - center) @ B
    dataset = ops.paired_rows(F, S)
    folder = ROOT / f'S203_K1/fit/{stage}/MLP_W{width}_S{seed}'
    if (folder / 'COMPLETE.json').exists(): return
    targets = [2000, 8000, 16000] if stage == 'INNER' else [updates]
    training = Training(dataset, source['D0'], width, seed)
    expected = {256: 90672, 512: 312368}[width]
    assert training.parameters == expected
    existing = [step for step in targets if (folder / f'U{step:05d}/COMPLETE.json').exists()]
    if existing:
        receipt = read(folder / f'U{max(existing):05d}/COMPLETE.json')
        training.restore(pickle.loads(Path(receipt['artifact']['path']).read_bytes()))
    curve = []; started = time.monotonic()
    with threadpool_limits(limits=1):
        while training.completed < max(targets):
            row = training.step()
            if training.completed % 500 == 0:
                row.update(seconds=time.monotonic() - started, training_MSE=training.error())
                curve.append(row)
                live = folder / 'LIVE.json'; live.parent.mkdir(parents=True, exist_ok=True)
                temp = live.with_suffix('.tmp'); temp.write_text(__import__('json').dumps(row) + '\n'); os.replace(temp, live)
            if training.completed in targets:
                step = training.completed; snapshot = training.snapshot(); snapshot['curve'] = curve.copy()
                artifact = pkl(folder / f'U{step:05d}/STATE.pkl', snapshot)
                save(folder / f'U{step:05d}/COMPLETE.json', dict(
                    status='FITTED_B16_S203_GLOBAL_K1_MLP_CHECKPOINT', width=width, parameters=expected,
                    seed=seed, updates=step, stage=stage, pairs=len(F), artifact=artifact,
                    training_normalized_MSE=training.error(), basis_from=stage,
                    no_CAL_endpoint_in_fit=True, optimizer_and_generator_saved=True))
    save(folder / 'COMPLETE.json', dict(status='FITTED_B16_S203_GLOBAL_K1_MLP_PATH',
                                       width=width, seed=seed, stage=stage, endpoints=targets,
                                       parameters=expected, no_TUNE_or_TEST_fit=True))
    return str(folder / 'COMPLETE.json')


def pack():
    jobs = [(width, seed) for width in [256, 512] for seed in [2026110801, 2026110802]]
    with concurrent.futures.ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn')) as executor:
        futures = [executor.submit(fit, width, seed) for width, seed in jobs]
        results = [future.result() for future in futures]
    save(ROOT / 'resources/S203_INNER_FIT_COMPLETE_V1.json', dict(
        status='COMPLETE_B16_S203_FOUR_INNER_FIT_PATHS', paths=results,
        no_CAL_quality_selection_yet=True, no_full_A_F_training_yet=True))
    print('S203_INNER_FIT_PACK_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'pack'])
    args = parser.parse_args(); prepare() if args.action == 'prepare' else pack()
