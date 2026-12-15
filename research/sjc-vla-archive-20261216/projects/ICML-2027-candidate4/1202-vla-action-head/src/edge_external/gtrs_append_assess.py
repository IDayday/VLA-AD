"""Compare append-teacher preferences against source geometry and World4Scorer."""

import argparse
import importlib.util
from itertools import combinations
from pathlib import Path
from statistics import median
import sys

import numpy as np

from gtrs_append_teacher import COMPONENTS, OUT, PREDICT, ROAD
from gtrs_teacher_source import CAMS, OFFSETS, TASK, digest, frames, image_paths, read, utc, verify, write
from source_clearance_screen import fit, recording_bootstrap


def moved_world_observation(raw, scorer):
    from public_planner_teacher import STATE

    agent = scorer.agent
    sensor = agent.get_sensor_config()
    anchor = raw['frame_index']
    source = frames(raw['raw_path'])
    if anchor != 3 or source[anchor]['token'] != raw['token']:
        raise ValueError('Unexpected authenticated SimScale recovery frame')
    root = Path(raw['sensor_root'])
    if not root.is_relative_to('/mnt/data/simscale/dataset/sensor_blobs') or not Path(raw['raw_path']).is_relative_to('/mnt/data/simscale/dataset/navsim_logs'):
        raise ValueError('SimScale recovery observation has unexpected roots')
    if [set(sensor.get_sensors_at_iteration(i)) for i in range(4)] != [set(), set(), set(), set(k.lower() for k in CAMS)]:
        raise ValueError('Native World4Scorer camera schedule changed')
    anchor_paths = image_paths(raw)
    for name, path in anchor_paths.items():
        verify(path, raw['camera_sha256'][name])
    properties = ('data_path', 'sensor2lidar_rotation', 'sensor2lidar_translation', 'cam_intrinsic', 'distortion')
    past = []
    for step, frame in enumerate(source[anchor-3:anchor+1]):
        cameras = {key: {p: spec[p] for p in properties} if step==3 and key in CAMS else {}
                   for key, spec in frame['cams'].items()}
        past.append({**{key: frame[key] for key in STATE}, 'cams': cameras, 'lidar_path': ''})
    observation = scorer.input_type.from_scene_dict_list(past, root, 4, sensor)
    features = {}
    for builder in agent.get_feature_builders():
        features.update(builder.compute_features(observation))
    if features['image'].shape[:2] != (4, 3) or features['ego_status'].shape != (4, 11):
        raise ValueError('Shifted World4Scorer input does not match the original modality and state tensor')
    return {key: value[None].to(scorer.device) for key,value in features.items()}


def exact_real_menu(token):
    scale = TASK / 'runtime/edge-scale-support'
    binding = read(scale / 'actions-complete.json')['receipts_sha256']
    for name, expected in binding.items():
        part = scale / name
        actions = part / 'actions.npz'
        with np.load(actions, allow_pickle=False) as archive:
            tokens = archive['tokens'].tolist()
            if token in tokens:
                verify(part / 'complete.json', expected)
                verify(actions, read(part / 'complete.json')['actions_sha256'])
                return archive['poses'][tokens.index(token)]
    raise ValueError(f'Whole original 64 candidate context is missing for {token}')


def clean_and_moved_menus(scenes, contract):
    import torch

    spec = importlib.util.spec_from_file_location('gtrs_append_assess_g2', PREDICT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    verify(PREDICT, contract['files']['g2-predict']['sha256'])
    verify(PREDICT.with_name('policy.json'), contract['files']['g2-configuration']['sha256'])
    policy = module.load_policy()
    capture = OFFSETS / 'captures/fit'
    verify(capture / 'complete.json', contract['files']['g2-offset-capture']['sha256'])
    arrays = {k: np.load(capture / f'{k}.npy', mmap_mode='r', allow_pickle=False) for k in ('z', 'q','aux')}
    menus = {}
    torch.set_num_threads(4)
    with torch.inference_mode():
        for i, case in enumerate(scenes):
            if case['group'] != 'simscale-fit':
                continue
            branch = 0 if case['stream'] == 'clean' else 1
            features = [array[case['capture_index']].copy() for array in arrays.values()]
            menu, logits = policy.proposals(*policy.observations(*features))
            winner = int(logits.sigmoid().mean(-1).argmax(-1)[branch])
            menu = menu[branch].numpy()
            commands = np.asarray(case['poses'], dtype=np.float32)
            np.testing.assert_array_equal(menu[winner], commands[1])
            candidates = np.concatenate((menu, commands[[0,2,3]]), axis=0)
            indexes = [64, winner, 65, 66]
            np.testing.assert_array_equal(candidates[indexes], commands)
            menus[i] = candidates, indexes
    torch.set_num_threads(1)
    return menus


def w4s_score():
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(TASK / 'src/edge_world'))
    from external_scorer import ExternalScorer, FORMULA, values
    from export import teacher

    directory = OUT / 'w4s-runtime'
    directory.mkdir(exist_ok=True)
    upstream = teacher.ROOT
    source_record = upstream / 'source.json'
    gate_path = TASK / 'runtime/edge-own-support/teacher-on-student/gate/DSW/complete.json'
    gate = read(gate_path)
    if gate['status'] != 'accepted' or gate['adapter'] != FORMULA or gate['native_scoring_horizon'] != 8:
        raise ValueError('The World4Scorer external 8-point bank action proof is unavailable')
    for name in ('source.json', 'w4s_navsim_ep23.ckpt'):
        path = directory / name
        if not path.exists():
            path.symlink_to(upstream / name)
        if path.resolve() != (upstream / name).resolve():
            raise ValueError('Changed private World4Scorer binding')
    teacher.ROOT = directory
    scorer = ExternalScorer('cuda')
    if scorer.model.poses_num != 8:
        raise ValueError('Expected agreed 8-pose actual World4Scorer direct conditioning')
    path = OUT / 'roster.json'
    plan = read(path)
    tolerance = 2e-5
    shown = {}
    check = {}
    menu = clean_and_moved_menus(plan['rows'], plan)
    for idx, scene in enumerate(plan['rows']):
        if idx not in menu and idx not in (0, 32):
            continue
        raw = scene['raw']
        if scene.get('stream') == 'moved':
            context = scorer.context(moved_world_observation(raw, scorer))
        else:
            for name, camera_path in image_paths(raw).items():
                verify(camera_path, raw['camera_sha256'][name])
            context = scorer.context(scorer.sensors(raw))
        if idx in menu:
            candidates, indexes = menu[idx]
        else:
            candidates, indexes = exact_real_menu(raw['token']), scene['slots']
            np.testing.assert_array_equal(candidates[indexes], np.asarray(scene['poses'], dtype=np.float32))
        logits = scorer.scores(candidates[None], context).cpu().numpy()
        soft = values(logits)[0]
        if not np.isfinite(soft).all():
            raise ValueError('Nonfinite World4Scorer appended-action control')
        if idx < 64:
            with np.load(ROAD / 'commands.npz', allow_pickle=False) as commands:
                row = scene['native_row']
                original = commands['soft'][row, commands['candidate_id'][row] >= 0]
            check[str(idx)] = float(np.max(abs(original-soft[indexes])))
            if check[str(idx)] > tolerance:
                raise ValueError(f'Archived real World4Scorer scores were not faithfully reproduced: {check}')
        shown[str(idx)] = {'token': raw['token'], 'component_logits': logits[0][indexes].tolist(),
                           'v1_v2': soft[indexes].tolist(), 'full_context_actions': len(candidates), 'slots': indexes}
        print(idx, raw['token'], len(candidates), 'replayed', flush=True)
    write(OUT / 'world4scorer-source.json', {'status': 'REAL_ORIGINAL_AND_SIMULATED_SOURCE_WORLD4SCORER',
          'world4scorer_weight': read(source_record)['weight_sha'], 'external_adapter': FORMULA,
          'verified_original_max_abs_diff': check, 'original_validation_tolerance': tolerance,
          'offset_context': '64 authentic frozen G2 proposals in fixed original order plus three distinct external readout roles; original winner remains in its own slot',
          'scenes': shown, 'roster': digest(path), 'source_adapter': digest(Path(__file__)), 'closed_loop_metrics': False})


def pair_accuracy(target, value, tolerance=1e-8):
    return np.where(np.abs(value) > tolerance, (np.sign(target) == np.sign(value)).astype(float), .5)


def grouped_stats(accuracy, recordings):
    return {'accuracy': float(np.mean(accuracy)), **recording_bootstrap(accuracy, recordings)}


def analyze():
    plan_path = OUT / 'roster.json'
    scenes = read(plan_path)['rows']
    scores_path = OUT / 'source-scored.json'
    probe = read(scores_path)
    smoke = read(OUT / 'engineering.json')
    if probe['roster'] != digest(plan_path) or smoke['roster'] != digest(plan_path) or len(probe['scenes']) != len(scenes):
        raise ValueError('GTRS append runs do not match the frozen source scenes')
    order = list(range(len(scenes)))
    sims = {int(k): v for k,v in probe['scenes'].items()}
    if any(sims[i]['token'] != scenes[i]['raw']['token'] for i in order):
        raise ValueError('GTRS teacher result order changed')
    with np.load(ROAD / 'commands.npz', allow_pickle=False) as packed:
        batch = {k: packed[k] for k in packed.files}
    real = [x for x in order if scenes[x]['group'] == 'original-navtrain']
    ids = np.array([scenes[i]['native_row'] for i in real])
    allowed = batch['candidate_id'][ids] >= 0
    measurements = read(ROAD / 'labels.json')['rows']
    features = batch['latent'][ids]
    tracks = np.asarray([scenes[i]['recording'] for i in real])
    train = np.flatnonzero([scenes[i]['recording_split'] == 'fit-recordings' for i in real])
    held = np.flatnonzero([scenes[i]['recording_split'] == 'held-recordings' for i in real])
    if np.intersect1d(tracks[train], tracks[held]).size:
        raise ValueError('Held source recordings overlap fit')
    teacher_names = ('gtrs-log-score', *COMPONENTS, 'gtrs-top-one-10hz-proximity')
    teacher_values = dict((name, np.zeros(allowed.shape, dtype=np.float32)) for name in teacher_names)
    geometry = np.zeros(allowed.shape)
    for i, j in enumerate(real):
        result = sims[j]
        slot = allowed[i]
        teacher_values['gtrs-log-score'][i, slot] = result['native_log_score']
        teacher_values['gtrs-top-one-10hz-proximity'][i, slot] = -np.asarray(result['original_top_one_student_10hz_mean_xy_distance'])
        for k, name in enumerate(COMPONENTS):
            teacher_values[name][i, slot] = np.asarray(result['component_probabilities'])[:,k]
        geometry[i, slot] = measurements[ids[i]]['future_clearance_m']
    soft = batch['soft'][ids]
    scorer = {**teacher_values, 'w4s-v2': soft[..., 1], 'w4s-joint': soft.mean(-1),
              'distance-to-logged-path': -np.linalg.norm((batch['poses'][ids]-batch['logged'][ids, None])[..., :2],axis=-1).mean(-1)}
    student_targets = ('gtrs-log-score', 'drivable_area_compliance', 'gtrs-top-one-10hz-proximity', 'w4s-joint')
    for name in student_targets:
        y = scorer[name].copy()
        scalar = y[train][allowed[train]].std()
        if scalar <= 0:
            raise ValueError(f'Constant proposed score {name}')
        y = np.where(allowed, (y-y[train][allowed[train]].mean())/scalar, 0.).astype(np.float32)
        _, _, _, scorer['held-probe-' + name] = fit(features, y, allowed, train)
    records = []
    for i in range(len(real)):
        for a,b in combinations(np.flatnonzero(allowed[i]), 2):
            native = batch['score'][ids[i]]
            dac = batch['native_dac'][ids[i]]
            if np.array_equal(native[a],native[b]) and dac[a]==dac[b]:
                records.append({'scene': scenes[real[i]]['raw']['token'], 'recording': tracks[i], 'held': bool(i in held),
                    'g2_original_slots': batch['candidate_id'][ids[i], [a,b]].tolist(),
                    'true_future_clearance_difference_m': float(geometry[i,a]-geometry[i,b]),
                    'differences': {name: float(value[i,a]-value[i,b]) for name,value in scorer.items()}})
    tables = {}
    for scope, selected in [('fit_and_held', records), ('held_only', [r for r in records if r['held']])]:
        flagged = [r for r in selected if abs(r['true_future_clearance_difference_m']) >= .15]
        truth = np.asarray([r['true_future_clearance_difference_m'] for r in flagged])
        logs = [r['recording'] for r in flagged]
        delta = {name: np.array([r['differences'][name] for r in flagged]) for name in scorer}
        acc = {name: pair_accuracy(truth, score) for name, score in delta.items()}
        measures = {name: {**grouped_stats(a,logs), 'different_action_probabilities': int((abs(delta[name])>1e-8).sum()),
                    'paired_accuracy_delta_ci95_vs_w4s_joint': recording_bootstrap(a-acc['w4s-joint'],logs)['ci95']}
                    for name,a in acc.items() if scope=='held_only' or not name.startswith('held-probe-')}
        selected_w4s_ties = abs(delta['w4s-joint']) <= .005
        w4s_tie_stats = None
        if len(set(np.asarray(logs)[selected_w4s_ties])) > 1:
            w4s_tie_stats = {name: grouped_stats(a[selected_w4s_ties], np.asarray(logs)[selected_w4s_ties])
                             for name,a in acc.items() if scope=='held_only' or not name.startswith('held-probe-')}
        both = selected_w4s_ties.sum()
        nontrivial_cases = {}
        if scope == 'held_only':
            for name in student_targets:
                informative = abs(delta[name]) > 1e-8
                if len(set(np.asarray(logs)[informative])) > 1:
                    correct = pair_accuracy(delta[name][informative], delta['held-probe-'+name][informative])
                    nontrivial_cases[name] = {**grouped_stats(correct, np.asarray(logs)[informative]),
                                              'strict_informative_teacher_pairs': int(informative.sum())}
        tables[scope] = {'source_native_tied_pairs': len(selected), 'scenes': len({r['scene'] for r in selected}),
                         'clearance_15cm_pairs': len(flagged), 'w4s_joint_near_ties_with_clearance_gap': int(both),
                         'geometry_order_accuracy': measures, 'accuracy_with_w4s_joint_near_ties': w4s_tie_stats,
                         'independent_student_pair_agreement_with_teacher': nontrivial_cases}
    offset = {}
    w4s_path = OUT / 'world4scorer-source.json'
    world = read(w4s_path) if w4s_path.is_file() else None
    if world is not None and world['roster'] != digest(plan_path):
        raise ValueError('Source shifted World4Scorer control is mismatched')
    for i,r in enumerate(scenes):
        if r['group'] != 'simscale-fit':
            continue
        child = offset.setdefault(r['child'], {'offset_m': r['offset_m'], 'role_order': r['roles'], 'recording': r['recording']})
        w4s = world['scenes'][str(i)]['v1_v2'] if world else None
        if world and world['scenes'][str(i)]['token'] != sims[i]['token']:
            raise ValueError('Wrong World4Scorer paired input')
        child[r['stream']] = {'token': sims[i]['token'], 'seven_probabilities': sims[i]['component_probabilities'],
                              'gtrs_log_score': sims[i]['native_log_score'], 'w4s_v1_v2': w4s,
                              'gtrs_top_one_proximity': sims[i]['original_top_one_student_10hz_mean_xy_distance'],
                              'g2_own_winner_soft_score': r['g2_deployed_winner_scores']}
    for row in offset.values():
        clean, moved = row['clean'], row['moved']
        row['own_observation_and_actions_moved_minus_clean'] = (np.asarray(moved['seven_probabilities'])-np.asarray(clean['seven_probabilities'])).tolist()
        row['gtrs_best_of_four_clean_moved'] = [int(np.argmax(o['gtrs_log_score'])) for o in (clean, moved)]
        if world:
            row['w4s_joint_best_of_four_clean_moved'] = [int(np.asarray(o['w4s_v1_v2']).mean(-1).argmax()) for o in (clean, moved)]
    engineering = [r['engineering'] for r in smoke['scenes'].values()]
    base_s = median(t for r in engineering for t in r['heavy_native_head_s'])
    append_s = median(t for r in engineering for t in r['appended_student_head_s'])
    contexts = [r['context'] for r in sims.values()]
    physics_path = OUT / 'native-tied-action-pairs.json'
    write(physics_path, records)
    write(OUT / 'comparison.json',
          {'status': 'SOURCE_ONLY_APPEND_TEACHER_PREFERENCE_CHECK', 'utc': utc(), 'source_roster': digest(plan_path),
           'native_rows_sha256': digest(physics_path), 'appended_teacher_scores_sha256': digest(scores_path),
           'world4scorer_probe_sha256': digest(w4s_path) if world else None,
           'fit_and_held_probe_training': {'fit_scenes': len(train), 'fit_recordings': len(set(tracks[train])),
                                           'held_scenes': len(held), 'held_recordings': len(set(tracks[held])),
                                           'architecture': 'existing 224 to 32 to 1 within-scene comparison probe, same seed and budget',
                                           'feature': 'frozen released G2 candidate representation; no map or teacher feature input'},
           'all_source_stability': {'min_spearman': min(r['first_menu_rank_spearman'] for r in contexts),
                'min_top64_retention': min(r['first_menu_top64_retention'] for r in contexts),
                'original_top1_retained_inside_16k': sum(r['old_top1']==r['top1_inside_original_after_append'] for r in contexts),
                'top1_retained_with_appended_candidates': sum(r['old_top1']==r['top1_any_later'] for r in contexts),
                'appended_action_becomes_top1': sum(r['top1_any_later']>=16384 for r in contexts),
                'original_probability_p95_of_scene_p95_change': float(np.quantile([r['probability_p95_delta'] for r in contexts],.95)),
                'original_probability_max_change': max(max(r['by_component_max_abs_probability_delta'].values()) for r in contexts),
                'same_action_first_alone_vs_menu_worst_component': max(max(r['first_student_alone_vs_all_delta'].values()) for r in engineering),
                'duplicate_same_action_max_probability_difference': max(r['duplicate_probability_max_abs_delta'] for r in engineering),
                'student_reversal_max_probability_difference': max(max(r['reverse_original_probability_max_abs_delta'], r['reverse_appended_probability_max_abs_delta']) for r in engineering),
                'baseline_repeat_head_median_ms': 1000*base_s, 'appended_repeat_head_median_ms': 1000*append_s,
                'head_relative_time': append_s/base_s, 'timing_scope': 'Synchronised PPU teacher head only, identical cached causal image encodings and base vocabulary, excludes full camera pass'},
           'exact_ties_from_real_source_geometry': tables, 'simscale_observation_and_action_pairs': offset,
           'shifted_limit': 'Observations and submitted actions both can differ with the source perturbation. Real causal W4S and GTRS preferences only; edited state has no matched original native score or footprint truth.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('w4s', 'compare'))
    mode = parser.parse_args().stage
    if mode == 'w4s':
        w4s_score()
    else:
        analyze()
