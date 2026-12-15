"""Use the unchanged native Waymo replay and official ratings for the fixed parameter lines."""

import argparse
from pathlib import Path

import numpy as np

from bc_g2_teacher_waymo import FREEZE, RUNTIME, bind, inputs, native, once, read, sha

TASK = Path(__file__).resolve().parents[2]
WOD = TASK/'runtime/edge-external/executed-readout-intensity/WOD'
LOCK = WOD.parent/'frozen-policy.json'
ENTRY = TASK/'src/edge_target_explore/anchor_actor.py'
PRIOR = TASK/'runtime/edge-external/executed-readout-training/WOD/complete.json'
LABELS = ('teacher', 'recorded')
ENDPOINTS = tuple(f'executed-loss-{label}-{mode}' for label in LABELS for mode in ('reference', 'executed'))


def signed(item):
    path = Path(item['path'])
    if sha(path) != item['sha256']:
        raise ValueError(f'Changed immutable Waymo evidence: {path}')
    return read(path)


def controls():
    formal = read(PRIOR)
    payload, manifest = inputs()
    if formal['causal_frames'] != bind(payload):
        raise ValueError('Reference endpoints used a different immutable causal roster')
    accepted = {n: formal['official'][n] for n in ENDPOINTS}
    return payload, manifest, accepted


def infer():
    import torch
    from executed_readout_intensity import CPUModels, NAMES

    native.ROOT = WOD
    payload, manifest, accepted = controls()
    engine = CPUModels((*ENDPOINTS, *NAMES))
    locked = read(LOCK)
    endpoints = {n: signed(signed(item)['predictions'])['trajectories'] for n, item in accepted.items()}
    frames = list(manifest['frames'])
    reported = {n: {} for n in NAMES}
    parity = {n: 0. for n in ENDPOINTS}
    deployment = {n: 0. for n in NAMES}
    probes = {frames[i] for i in (0, 17, 82, 142, 364, 478)}
    torch.set_num_threads(6)
    with torch.inference_mode():
        for key, item in manifest['frames'].items():
            feature = item['feature']
            if sha(feature['path']) != feature['sha256']:
                raise ValueError(f'Changed real Waymo camera features at {key}')
            with np.load(feature['path'], allow_pickle=False) as data:
                z, q = (torch.from_numpy(data[k]).view(torch.bfloat16)[None] for k in ('z', 'query'))
                aux = torch.from_numpy(data['aux'])[None]
            fresh = engine(z, q, aux)
            if key in probes:
                for name, previous in endpoints.items():
                    gap = float(np.max(np.abs(fresh[name][0][0] - np.asarray(previous[key]))))
                    parity[name] = max(parity[name], gap)
            for name in NAMES:
                value = fresh[name][0][0]
                if value.shape != (8, 3) or not np.isfinite(value).all():
                    raise ValueError(f'Invalid actual Waymo plan at {name}/{key}')
                if key in probes:
                    deployed = engine.actors[name](z, q, aux)[0].numpy()
                    deployment[name] = max(deployment[name], float(np.max(np.abs(deployed - value))))
                reported[name][key] = value.tolist()
    if max((*parity.values(), *deployment.values())) > 7e-5:
        raise ValueError(f'Original endpoint or deployed actor parity failed: {parity}, {deployment}')
    for name, poses in reported.items():
        model = locked['definitions'][name]
        native.freeze(name, TASK/model['path'], ENTRY, LOCK, model['sha256'])
        folder = WOD/'heads'/name
        once(folder/'dlc/predicted.json', {'arm': name, 'freeze': bind(folder/'freeze.json'),
             'paired_feature_manifest': bind(payload), 'trajectories': poses})
    once(WOD/'causal-replay.json', {'frames': len(frames), 'same_causal_frames': bind(payload),
         'readout_lock': bind(LOCK), 'accepted_original_endpoints': accepted, 'validated_inputs': sorted(probes),
         'true_endpoint_actor_m_or_rad': parity, 'true_interior_actor_m_or_rad': deployment})


def score():
    from score_validation import combine, paired_intervals

    native.ROOT = WOD
    payload, manifest, prior = controls()
    replay = read(WOD/'causal-replay.json')
    locked = read(LOCK)
    if replay['same_causal_frames'] != bind(payload) or replay['readout_lock'] != bind(LOCK):
        raise ValueError('Waymo changed roster or native actor')
    outcomes = {n: signed(signed(sig)['row_scores'])['rfs'] for n, sig in prior.items()}
    accepted = dict(prior)
    for name, sig in locked['definitions'].items():
        if name in prior:
            continue
        if sha(TASK/sig['path']) != sig['sha256']:
            raise ValueError(f'Changed registered weights for {name}')
        native.score(name, 'dlc')
        folder = WOD/'heads'/name/'dlc'
        cert = folder/'accepted.json'
        outcomes[name] = signed(read(cert)['row_scores'])['rfs']
        accepted[name] = bind(cert)
    if any(set(x) != set(manifest['frames']) for x in outcomes.values()):
        raise ValueError('Every policy must cover the same set of 479 actual Waymo frames')
    frozen = read(FREEZE)
    label_map = read(RUNTIME/'labels.json')
    results = {}
    for split in ('paired', 'complete_history_only'):
        stratified = {}
        for key in frozen['targets']:
            if split == 'paired' or key not in frozen['padding_targets']:
                stratified.setdefault(label_map[key]['category'], []).append(key)
        contrasts = {}
        for label in LABELS:
            ref = f'executed-loss-{label}-reference'
            for name, rfs in outcomes.items():
                if name != ref and name.startswith(f'executed-loss-{label}-'):
                    pair = paired_intervals({'native-soft-mix': rfs, 'original': outcomes[ref]}, stratified, True)['original']
                    contrasts[name] = {'control': ref, 'RFS_delta': pair['main_minus_comparator'], 'CI95': pair['ci95']}
        results[split] = {
            'frames': sum(map(len, stratified.values())),
            'RFS': {name: combine(rows, stratified)['rfs_overall'] for name, rows in outcomes.items()},
            'same_label_reference_comparisons': contrasts,
        }
    once(WOD/'complete.json', {'frozen_policy': bind(LOCK), 'official': accepted, 'causal_frames': bind(payload),
                              'actual_original_rfs': results})
    print(results, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('infer', 'score'))
    {'infer': infer, 'score': score}[cli.parse_args().action]()
