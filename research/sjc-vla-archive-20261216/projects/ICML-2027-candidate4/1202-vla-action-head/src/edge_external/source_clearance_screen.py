"""Test learnability of continuous clearance within high-scoring actions on held recordings."""

from itertools import combinations

import numpy as np
import torch
from torch import nn

from gtrs_teacher_source import digest, read, utc, verify, write
from source_clearance_labels import OUT


def recording_bootstrap(values, recordings):
    groups, indexes = np.unique(recordings, return_inverse=True)
    counts = np.bincount(indexes)
    sums = np.bincount(indexes, weights=values)
    if len(groups) < 2:
        raise ValueError('Require independent held source recordings')
    trials = np.random.default_rng(271228).multinomial(len(groups), np.ones(len(groups))/len(groups), size=5000)
    return {'recordings': len(groups), 'ci95': np.quantile((trials@sums)/(trials@counts), [.025, .975]).tolist()}


def centered(x, mask):
    alt = torch.where(mask, x, 0)
    return x - alt.sum(1, keepdim=True)/mask.sum(1, keepdim=True)


def fit(features, targets, mask, train, dataseed=271229):
    torch.manual_seed(dataseed)
    torch.set_num_threads(3)
    x, y, m = (torch.from_numpy(np.array(v, copy=True)) for v in (features, targets, mask))
    stats = x[train][m[train]]
    average = stats.mean(0)
    scale = stats.std(0).clamp_min(.01)
    x = (x-average)/scale
    model = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.GELU(), nn.Linear(32, 1))
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    for epoch in range(48):
        ids = np.random.default_rng(np.random.SeedSequence([dataseed,epoch])).permutation(train)
        for offset in range(0, len(ids), 32):
            j = ids[offset:offset+32]
            pred = model(x[j]).squeeze(-1)
            measured, kept = y[j], m[j]
            center_loss = nn.functional.smooth_l1_loss(centered(pred, kept)[kept], centered(measured, kept)[kept], beta=.15)
            level_loss = nn.functional.smooth_l1_loss(pred[kept], measured[kept], beta=.15)
            optim.zero_grad(set_to_none=True)
            (.8*center_loss + .2*level_loss).backward()
            optim.step()
    with torch.inference_mode():
        prediction = model(x).squeeze(-1).numpy()
    return model, average, scale, prediction


def compare(rows, commands, truth, ready):
    tracks = np.array([r['recording'] for r in rows])
    mask = commands['candidate_id'] >= 0
    train = np.flatnonzero([r['split'] == 'fit-recordings' for r in rows])
    held = np.flatnonzero([r['split'] == 'held-recordings' for r in rows])
    if set(tracks[train]) & set(tracks[held]) or len(ready) != len(rows) or not len(train) or not len(held):
        raise ValueError('Train and independent held recordings must match the frozen results')
    cached_dac = commands['native_dac']
    model, avg, norm, learned = fit(commands['latent'], np.nan_to_num(truth.clip(-3., 3.)).astype(np.float32), mask, train)
    _, _, _, dac_student = fit(commands['latent'], np.nan_to_num(cached_dac).astype(np.float32), mask, train)
    _, _, _, teacher_student = fit(commands['latent'], np.nan_to_num(commands['soft'][..., 1]).astype(np.float32), mask, train)
    poses = commands['poses']
    shift = poses-commands['logged'][:, None]
    geometry = -(np.linalg.norm(shift[..., :2], axis=-1).mean(-1) + 1.5*np.abs(np.arctan2(np.sin(shift[..., 2]), np.cos(shift[..., 2]))).mean(-1))
    displays = {'learned_clearance': learned, 'binary_native_dac': cached_dac, 'learned_native_dac': dac_student,
                'teacher_soft_v2': commands['soft'][..., 1], 'teacher_soft_joint': commands['soft'].mean(-1),
                'learned_teacher_soft_v2': teacher_student, 'distance_to_logged_path': geometry}
    for name, values in displays.items():
        if not np.isfinite(values[mask]).all():
            raise ValueError(f'Nonfinite source rank baseline {name}')
    pairs = []
    for i in held:
        for a, b in combinations(np.flatnonzero(mask[i]), 2):
            gt = truth[i, a]-truth[i, b]
            exact = np.array_equal(commands['score'][i,a], commands['score'][i,b])
            raw = {key: float(x[i,a]-x[i,b]) for key,x in displays.items()}
            pairs.append({'scene': rows[i]['token'], 'recording': tracks[i].item(), 'a': int(a), 'b': int(b),
                          'exact_same_native_v1_v2': exact, 'same_real_binary_dac': bool(cached_dac[i,a] == cached_dac[i,b]),
                          'actual_gap_m': float(gt), 'differences': raw})
    tables = {}
    for scope, subset in (('all_high_pairs', pairs), ('same_binary_dac', [p for p in pairs if p['same_real_binary_dac']]),
                          ('exact_native_v1_v2_ties', [p for p in pairs if p['exact_same_native_v1_v2']]),
                          ('exact_both_and_same_dac', [p for p in pairs if p['exact_same_native_v1_v2'] and p['same_real_binary_dac']])):
        observed = [p for p in subset if abs(p['actual_gap_m']) >= .15]
        if not observed:
            raise ValueError(f'No independently useful action clearance differences in {scope}')
        refs = []
        for mechanism in displays:
            expected = np.sign([p['actual_gap_m'] for p in observed])
            value = np.array([p['differences'][mechanism] for p in observed])
            informative = np.abs(value) > 1e-8
            accuracy = np.where(informative, (np.sign(value) == expected).astype(float), .5)
            refs.append((mechanism, {'pair_order_accuracy_half_credit_for_ties': float(accuracy.mean()),
               'distinct_predictions': int(informative.sum()), **recording_bootstrap(accuracy, [p['recording'] for p in observed])}))
        tables[scope] = {'pairs': len(subset), 'pairs_at_least_15cm_apart': len(observed),
             'scenes_with_clearance_difference': len({p['scene'] for p in observed}),
             'median_absolute_gap_m': float(np.median([abs(p['actual_gap_m']) for p in subset])), 'benchmarks': dict(refs)}
    comparisons = OUT / 'held-scene-action-pairs.json'
    write(comparisons, pairs)
    trained = OUT / 'clearance-student.pt'
    tmp = trained.with_suffix('.pending')
    torch.save({'model': model.state_dict(), 'mean': avg, 'scale': norm}, tmp)
    tmp.replace(trained)
    native_corner = [(p, q) for row in ready for p, q in zip(row['raw_native_corner_dac'], row['union_corner_dac'])]
    cache_agree = [(p, bool(q)) for row in ready for p, q in zip(row['raw_native_corner_dac'], row['cache_dac'])]
    held_truth = truth[held][mask[held]]
    plain = learned[held][mask[held]]
    write(OUT / 'screen-complete.json', {'status': 'AUTHENTIC_SOURCE_RECORDING_HOLDOUT', 'created_utc': utc(),
        'source_labels_sha256': digest(OUT / 'labels.json'), 'held_pairs_sha256': digest(comparisons),
        'trained_weights_sha256': digest(trained), 'measurements': tables, 'scenes': len(rows),
        'fit': {'scenes': len(train), 'recordings': len(set(tracks[train]))},
        'held': {'scenes': len(held), 'recordings': len(set(tracks[held])), 'actions': len(held_truth),
                 'absolute_mae_m': float(np.mean(abs(held_truth-plain))), 'clipped_target_mae_m': float(np.mean(abs(held_truth.clip(-3.,3.)-plain)))},
        'sanity': {'native_raw_corner_versus_union_corner_equal': sum(a==b for a,b in native_corner),
                   'cached_dac_versus_unfiltered_native_corner_equal': sum(a==b for a,b in cache_agree),
                   'actions': len(cache_agree), 'distance_less_than_zero_actions': int((truth[mask]<0.).sum())},
        'training': 'same architecture for continuous clearance, binary DAC and v2 soft regressors, fixed seed, no external scenes',
        'comparison_scope': 'Within matched high-scoring source actions from held recordings; no closed-loop tuning or result.'})


def main():
    p = OUT / 'commands.npz'
    verify(p, read(OUT / 'commands.json')['commands'])
    roster = OUT / 'roster.json'
    panel = read(roster)['rows']
    proof = read(OUT / 'labels.json')
    if proof['source'] != digest(roster) or proof['commands'] != digest(p):
        raise ValueError('Labels differ from frozen source actions')
    measured = proof['rows']
    with np.load(p, allow_pickle=False) as dataset:
        if dataset['tokens'].tolist() != [r['token'] for r in panel] or [x['token'] for x in measured] != [r['token'] for r in panel]:
            raise ValueError('Source geometry rows differ from the commanded roster')
        output = np.full(dataset['native_dac'].shape, np.nan, dtype=np.float32)
        for i,row in enumerate(measured):
            if not np.array_equal(dataset['native_dac'][i, :len(row['cache_dac'])], row['cache_dac']):
                raise ValueError('Changed native DAC comparison inputs')
            output[i, :len(row['future_clearance_m'])] = row['future_clearance_m']
        compare(panel, dataset, output, measured)


if __name__ == '__main__':
    main()
