"""Test teacher scores on actual four-second source commands appended to the native menu."""

import argparse
import hashlib
import importlib.util
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from gtrs_teacher_source import TASK, OUT as TOP_ONE, OFFSETS, bind, digest, infer, load_teacher, read, utc, verify, write

OUT = TASK / 'runtime/edge-external/gtrs-appended-teacher'
ROAD = TASK / 'runtime/edge-external/source-road-clearance'
PREDICT = TASK / 'delivery/edge-g2-94-92/predict.py'
COMPONENTS = ('no_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance',
              'traffic_light_compliance', 'time_to_collision_within_bound', 'ego_progress', 'lane_keeping')
V = 16384


def order(value):
    return hashlib.sha256(f'gtrs-appended-actions-20261205:{value}'.encode()).digest()


def angle(value):
    return np.arctan2(np.sin(value), np.cos(value))


def actions_at_10hz(actions):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 3 or actions.shape[1:] != (8, 3) or not np.isfinite(actions).all():
        raise ValueError('Expected finite local poses at t=.5,...,4.0 s')
    native = np.arange(1, 41, dtype=np.int64) / 10
    input_t = np.arange(9, dtype=np.int64) / 2
    anchors = np.concatenate((np.zeros((len(actions), 1, 3), np.float32), actions), axis=1)
    result = np.empty((len(actions), 40, 3), np.float32)
    for idx, pose in enumerate(anchors):
        for axis in range(2):
            result[idx, :, axis] = np.interp(native, input_t, pose[:, axis])
        result[idx, :, 2] = angle(np.interp(native, input_t, np.unwrap(pose[:, 2].astype(np.float64))))
    samples = result[:, 4::5]
    if not np.array_equal(samples[..., :2], actions[..., :2]) or np.max(np.abs(angle(samples[..., 2] - actions[..., 2]))) > 1e-6:
        raise ValueError('Teacher temporal adapter changed a student command waypoint')
    return result


def eligible_indices(roster, commands, measurements):
    groups = defaultdict(list)
    for i, row in enumerate(roster):
        if row['token'] != str(commands['tokens'][i]) or row['token'] != measurements[i]['token']:
            raise ValueError('NAVTRAIN token identity changed')
        actual = measurements[i]['future_clearance_m']
        ids = np.flatnonzero(commands['candidate_id'][i] >= 0)
        if any(np.array_equal(commands['score'][i, a], commands['score'][i, b])
               and commands['native_dac'][i, a] == commands['native_dac'][i, b]
               and abs(actual[a]-actual[b]) >= .15 for a, b in combinations(ids, 2)):
            groups[row['split'], row['recording']].append(i)
    chosen = []
    for scope in ('fit-recordings', 'held-recordings'):
        recording_groups = sorted([items for (split, _), items in groups.items() if split == scope],
                                  key=lambda items: order(roster[items[0]]['recording']))
        recording_groups = [sorted(items, key=lambda i: order(roster[i]['token'])) for items in recording_groups]
        spread = [items[k] for k in range(max(map(len, recording_groups))) for items in recording_groups if len(items) > k]
        if len(spread) < 32:
            raise ValueError(f'Fewer than 32 supported real scenes for {scope}')
        chosen += spread[:32]
    return chosen


def raw_bindings(rows, wanted):
    sys.path.insert(0, str(TASK / 'src'))
    from public_planner_teacher_export import dataset, load_rows

    plan, membership = dataset()
    wanted_tokens = {rows[i]['token'] for i in wanted}
    result = {}
    for chunk in plan['chunks']:
        for raw in load_rows(chunk, membership):
            if raw['token'] in wanted_tokens:
                result[raw['token']] = bind(raw)
        if set(result) == wanted_tokens:
            break
    if set(result) != wanted_tokens:
        raise ValueError('Raw authentic source frames did not join')
    return result


def shifted_rows():
    import torch

    spec = importlib.util.spec_from_file_location('gtrs_appended_probe_g2', PREDICT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = module.load_policy()
    old_roster_path = TOP_ONE / 'source-roster.json'
    original = read(old_roster_path)['simscale_offset_pairs']
    chosen = [pair for quartile in range(4)
              for pair in sorted([p for p in original if p['offset_band'] == quartile], key=lambda p: order(p['child']))[:2]]
    capture = OFFSETS / 'captures/fit'
    receipt = read(capture / 'complete.json')
    if receipt['roster'] != read(old_roster_path)['offset_roster_sha256']:
        raise ValueError('Offset frame roster and causal feature captures differ')
    arrays = {key: np.load(capture / f'{key}.npy', mmap_mode='r', allow_pickle=False)
              for key in ('z', 'q', 'aux', 'expert')}
    if any(len(data) != receipt['rows'] for data in arrays.values()):
        raise ValueError('Offset capture size changed')
    source = []
    with torch.inference_mode():
        for pair in chosen:
            idx = pair['capture_index']
            observed = policy.observations(*[arrays[key][idx].copy() for key in ('z', 'q', 'aux')])
            proposal, logits = policy.proposals(*observed)
            proposal = proposal.numpy()
            scores = logits.sigmoid().numpy()
            modes = torch.stack([m(*observed) for m in policy.direct], dim=1)
            anchor = module.core.decode(module.core.encode(modes).mean(1)).numpy()
            selected = module.choose(proposal, scores, anchor)
            for k, name in enumerate(('clean', 'moved')):
                front = pair[name]['camera_sha256']['CAM_F0']
                if front != pair['front_sha'][k]:
                    raise ValueError('Offset camera digest changed')
                source.append({'group': 'simscale-fit', 'stream': name, 'capture_index': idx, 'child': pair['child'],
                               'recording': pair['recording'], 'offset_m': pair['offset_m'], 'raw': pair[name],
                               'roles': ['issued-composition', 'g2-original-winner', 'g2-direct-reference', 'recorded-source-expert'],
                               'poses': np.stack([selected['poses'][k], proposal[k, selected['winner_slot'][k]],
                                                  anchor[k], arrays['expert'][idx, k]]).tolist(),
                               'g2_deployed_winner_scores': scores[k, selected['winner_slot'][k]].tolist()})
    return source


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'roster.json'
    if path.exists():
        raise FileExistsError(path)
    roster_path, actions_path, measurement_path = [ROAD / name for name in ('roster.json', 'commands.npz', 'labels.json')]
    previous = read(measurement_path)
    for name, path_ in (('source', roster_path), ('commands', actions_path)):
        verify(path_, previous[name])
    roster = read(roster_path)['rows']
    with np.load(actions_path, allow_pickle=False) as inp:
        commands = {k: inp[k] for k in inp.files if k != 'latent'}
    measurements = previous['rows']
    indices = eligible_indices(roster, commands, measurements)
    raw = raw_bindings(roster, indices)
    real = []
    for idx in indices:
        row = roster[idx]
        raw_frame = raw[row['token']]
        if raw_frame['log_name'] != row['case']['log_name']:
            raise ValueError('NAVTRAIN native metric recording differs from source frame')
        keep = commands['candidate_id'][idx] >= 0
        real.append({'group': 'original-navtrain', 'recording': row['recording'], 'recording_split': row['split'],
                     'raw': raw_frame, 'native_row': idx, 'slots': commands['candidate_id'][idx, keep].tolist(),
                     'poses': commands['poses'][idx, keep].tolist()})
    sources = {'road-roster': roster_path, 'road-actions': actions_path, 'road-clearance-labels': measurement_path,
               'gtrs-top-one-roster': TOP_ONE / 'source-roster.json', 'g2-predict': PREDICT, 'g2-configuration': PREDICT.with_name('policy.json'),
               'g2-offset-capture': OFFSETS / 'captures/fit/complete.json', 'adapter': Path(__file__),
               'design': TASK / 'research/edge-external-gtrs-appended-actions.md'}
    offsets = shifted_rows()
    write(path, {'status': 'FROZEN_BEFORE_GTRS_APPEND_SCORING', 'registered_utc': utc(),
                 'files': {k: {'path': str(p), 'sha256': digest(p)} for k, p in sources.items()},
                 'rows': real + offsets, 'technical_scene_positions': [0, 32, 64, 65],
                 'sampling': '32 fit and 32 holdout real scenes with native tie and clearance differences; highest recording coverage, fixed hashes within groups. Two fixed offset pairs per existing quartile.'})


def arrays(raw):
    import torch

    scores = torch.stack([raw[name][0].sigmoid() for name in COMPONENTS], dim=-1).cpu().numpy()
    native = raw['scores'][0].cpu().numpy()
    if not np.isfinite(scores).all() or not np.isfinite(native).all():
        raise ValueError('Nonfinite original teacher readout')
    return scores, native


def elapsed(call, device):
    import torch

    if device.startswith('cuda'):
        torch.cuda.synchronize()
    start = monotonic()
    result = call()
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    return result, monotonic() - start


def head_with_append(head, args, candidates, device):
    import torch

    previous = head.vocab
    try:
        head.vocab = torch.nn.Parameter(torch.cat((previous.detach(), torch.as_tensor(candidates, device=device))), requires_grad=False)
        return elapsed(lambda: head(*args), device)
    finally:
        head.vocab = previous


def context_reference(before, later):
    from scipy.stats import spearmanr

    before_prob, before_native = before
    later_prob, later_native = later
    delta = np.abs(later_prob[:V] - before_prob)
    native_delta = later_native[:V]-before_native
    old_top = int(before_native.argmax())
    top64 = set(np.argsort(before_native)[-64:].tolist())
    now64 = set(np.argsort(later_native[:V])[-64:].tolist())
    return {'first_menu_rank_spearman': float(spearmanr(before_native, later_native[:V]).statistic),
            'first_menu_top64_retention': len(top64 & now64) / 64,
            'old_top1': old_top, 'top1_inside_original_after_append': int(later_native[:V].argmax()),
            'top1_any_later': int(later_native.argmax()), 'original_top1_margin': float(np.sort(before_native)[-1]-np.sort(before_native)[-2]),
            'by_component_mean_abs_probability_delta': dict(zip(COMPONENTS, delta.mean(0).tolist(), strict=True)),
            'by_component_max_abs_probability_delta': dict(zip(COMPONENTS, delta.max(0).tolist(), strict=True)),
            'probability_p95_delta': float(np.quantile(delta, .95)),
            'centered_native_score_max_abs_delta': float(np.max(np.abs(native_delta-np.median(native_delta))))}


def scene_probe(row, model, vocabulary, device, technical):
    import torch

    head = model._trajectory_head
    captured = {}
    hook = head.register_forward_hook(lambda _head, args, output: captured.update(args=args, original=output))
    try:
        (old_trajectory, old_top), total_time = elapsed(lambda: infer(row['raw'], model, vocabulary, device), device)
    finally:
        hook.remove()
    args = captured['args']
    student = actions_at_10hz(np.asarray(row['poses'], dtype=np.float32))
    with torch.inference_mode():
        before = arrays(captured.pop('original'))
        later_raw, later_time = head_with_append(head, args, student, device)
        later = arrays(later_raw)
        del later_raw
        if int(before[1].argmax()) != old_top or not np.array_equal(old_trajectory, vocabulary[old_top]):
            raise ValueError('Captured scorer did not reproduce original model selection')
        result = {'token': row['raw']['token'], 'group': row['group'], 'recording': row['recording'], 'actual_actions': len(student),
                  'component_probabilities': later[0][V:].tolist(), 'native_log_score': later[1][V:].tolist(),
                  'original_top_one_student_10hz_mean_xy_distance': np.linalg.norm(student[..., :2]-old_trajectory[..., :2], axis=-1).mean(-1).tolist(),
                  'base_image_to_output_s': total_time, 'appended_head_s': later_time, 'context': context_reference(before, later)}
        if technical:
            baserun, timers = [], []
            for _ in range(4):
                raw, duration = elapsed(lambda: head(*args), device)
                baserun.append(duration)
                if not np.array_equal(before[1], arrays(raw)[1]):
                    raise ValueError('Native teacher repeats differ')
                raw, duration = head_with_append(head, args, student, device)
                timers.append(duration)
                if not np.array_equal(later[1], arrays(raw)[1]):
                    raise ValueError('Appended teacher repeats differ')
            duplicates = np.unique([0, V//2, V-1, old_top])
            appended = np.concatenate((student, vocabulary[duplicates]), axis=0)
            raw, _ = head_with_append(head, args, appended, device)
            duplicate_menu = arrays(raw)
            raw, _ = head_with_append(head, args, appended[::-1].copy(), device)
            reversed_menu = arrays(raw)
            raw, _ = head_with_append(head, args, student[:1], device)
            alone = arrays(raw)
            start = V+len(student)
            result['engineering'] = {
                'native_duplicates_ids': duplicates.tolist(),
                'duplicate_probability_max_abs_delta': float(np.max(abs(duplicate_menu[0][duplicates]-duplicate_menu[0][start:]))),
                'duplicate_native_score_max_abs_delta': float(np.max(abs(duplicate_menu[1][duplicates]-duplicate_menu[1][start:]))),
                'reverse_appended_probability_max_abs_delta': float(np.max(abs(duplicate_menu[0][V:]-reversed_menu[0][V:][::-1]))),
                'reverse_original_probability_max_abs_delta': float(np.max(abs(duplicate_menu[0][:V]-reversed_menu[0][:V]))),
                'first_student_alone_vs_all_delta': dict(zip(COMPONENTS, abs(alone[0][V]-later[0][V]).tolist(), strict=True)),
                'heavy_native_head_s': baserun, 'appended_student_head_s': timers,
            }
        if not np.array_equal(head.vocab.detach().cpu().numpy(), vocabulary):
            raise ValueError('Private vocabulary restoration failed')
    return result


def run(device, scope):
    import torch

    torch.set_num_threads(4)
    plan_path = OUT / 'roster.json'
    plan = read(plan_path)
    if scope == 'source':
        certified = read(OUT / 'engineering.json')
        if certified['status'] != 'TRUE_CAMERA_APPEND_SEMANTICS_PASSED' or certified['roster'] != digest(plan_path):
            raise ValueError('Teacher append semantics were not accepted with the actual source')
    model, vocabulary, identity = load_teacher(device)
    results = {}
    scene_positions = plan['technical_scene_positions'] if scope == 'smoke' else list(range(len(plan['rows'])))
    for idx in scene_positions:
        result = scene_probe(plan['rows'][idx], model, vocabulary, device, scope == 'smoke')
        results[str(idx)] = result
        print(idx, result['token'], result['context']['first_menu_top64_retention'], result['context']['first_menu_rank_spearman'], flush=True)
    status = 'TRUE_CAMERA_APPEND_SOURCE_COMPLETE'
    if scope == 'smoke':
        passed = all(max(row['engineering']['duplicate_probability_max_abs_delta'],
                         row['engineering']['duplicate_native_score_max_abs_delta']) <= 2e-5
                     and max(row['engineering']['reverse_original_probability_max_abs_delta'],
                             row['engineering']['reverse_appended_probability_max_abs_delta']) <= 5e-5
                     and row['context']['first_menu_rank_spearman'] >= .999
                     and row['context']['first_menu_top64_retention'] >= .95 for row in results.values())
        status = 'TRUE_CAMERA_APPEND_SEMANTICS_PASSED' if passed else 'TRUE_CAMERA_APPEND_SEMANTICS_FAILED'
    write(OUT / ('engineering.json' if scope == 'smoke' else 'source-scored.json'),
          {'status': status, 'created_utc': utc(), 'roster': digest(plan_path), 'adapter': digest(Path(__file__)),
           'teacher_identity': identity, 'native_menu_trajectories': V, 'components': COMPONENTS, 'scenes': results})
    if status.endswith('FAILED'):
        raise ValueError('Teacher append semantics did not meet the frozen technology gate')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'smoke', 'source'))
    parser.add_argument('--device', default='cuda')
    flags = parser.parse_args()
    if flags.stage == 'freeze':
        freeze()
    else:
        run(flags.device, flags.stage)
