"""Summarize fixed one-replan intervention traces using native controls and metrics."""

import json
from pathlib import Path
from statistics import mean
import zipfile

import numpy as np

from navsafe_intervention import FOLDER, FRAME, TREATMENTS
from navsafe_runner import actions, read, sha, write
from policy import fingerprint


def table(text, key):
    rows = [json.loads(line) for line in text.splitlines()]
    result = {row[key]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f'Duplicate native diagnostic rows keyed by {key}')
    return result


def raw_episode(scene, treatment):
    out = FOLDER/'episodes'/scene/treatment
    witness = read(out/'native-witness.json')
    if (witness['scene'], witness['readout']) != (scene, treatment):
        raise ValueError('The native diagnostic pair identity changed')
    if any(sha(row['path']) != row['sha256'] for row in witness['native_outputs'].values()):
        raise ValueError(f'Native diagnostic files changed at {out}')
    with zipfile.ZipFile(out/'reactivity_trace.zip') as traces:
        manifest = json.loads(traces.read('manifest.json'))
        ego = table(traces.read('ego_states.jsonl').decode(), 'frame')
        controller = table(traces.read('controls.jsonl').decode(), 'frame')
        event = [json.loads(line) for line in traces.read('safety_events.jsonl').splitlines()]
        actors = [json.loads(line) for line in traces.read('actor_states.jsonl').splitlines()]
    if any(manifest['simulation'].get(k) != v for k,v in {'execution_mode': 'controller', 'controller_type': 'lqr',
           'ego_replay_frames': FRAME, 'sim_dt_s': .1, 'replan_rate_frames': 5, 'eval_frames': 1200}.items()):
        raise ValueError(f'Intervention changed a native physics setting at {out}')
    metrics = read(out/'navsafe_metrics.json')
    action_rows = table((out/'policy.jsonl').read_text(), 'frame')
    decision = table((out/'branch-readout.jsonl').read_text(), 'time_us')
    steps = table((out/'native-step-info.jsonl').read_text(), 'frame')
    if metrics['status'] != 'scored' or set(ego) != set(controller) or set(ego) != set(steps):
        raise ValueError('Need native-per-step telemetry and the official full-rollout score')
    for frame, row in action_rows.items():
        expected = treatment if frame == FRAME else TREATMENTS[0]
        policy = decision[frame * 100_000]
        plan = np.asarray(row['trajectory'], dtype=np.float32)[None]
        if policy['readout'] != expected or policy['output_plan_sha256'] != fingerprint(plan):
            raise ValueError(f'Unplanned readout at {scene}/{treatment}/{frame}')
    return {'source': str(out), 'manifest': manifest, 'native': metrics, 'ego': ego, 'controls': controller, 'events': event,
            'actors': actors, 'native_steps': steps, 'handoff': decision[FRAME*100_000],
            'actual_policy': action_rows, 'source_sha256': sha(out/'native-witness.json'), 'observed': actions(out, False)}


def remove_timing(row):
    return {k:v for k,v in row.items() if k != 'elapsed_s'}


def original_reproduction(original, replay):
    before = read(original['path'])
    run, after = Path(before['run']), Path(replay['source'])
    expected = read(run/'navsafe_metrics.json')
    policy = table((run/'policy.jsonl').read_text(), 'frame')
    first_matches = before['observed']['first'] == replay['observed']['first']
    return {'same_full_native_score': {k:v for k,v in expected.items() if k!='source'} == {k:v for k,v in replay['native'].items() if k!='source'},
            'same_full_policy': ({frame: remove_timing(r) for frame,r in policy.items()} ==
                                 {frame: remove_timing(r) for frame,r in replay['actual_policy'].items()}),
            'same_full_physics': all(sha(run/file) == sha(after/file) for file in ('trajectory.npy','vehicle_states.npy')),
            'same_exact_original_first_input': first_matches, 'reference': original}


def native_summary(run, frames):
    velocities, traveled, steering = [], [], []
    for frame in frames:
        pose, command = run['ego'][frame], run['controls'][frame]
        traveled.append(pose['position'][:2])
        target = command.get('target_speed_mps')
        if target is not None:
            velocities.append(abs(target - pose['speed_mps']))
        steering.append(abs(command['action'][0]))
    samples = {'off_drivable': [], 'wrong_direction': [], 'traffic_light': []}
    for frame, info in run['native_steps'].items():
        data = info['native_epdms_observation']
        if not data or frame < FRAME:
            continue
        for label, name, limit in (('off_drivable','drivable_area_compliance',0), ('wrong_direction','driving_direction_compliance',0),
                                   ('traffic_light','traffic_light_compliance',.999999)):
            value = data.get(name)
            if value is not None and value <= limit:
                samples[label].append(frame)
    for label, frames_found in samples.items():
        samples[label] = {'first_frame': min(frames_found) if frames_found else None, 'logged_frames': len(frames_found)}
    contacts = [entry for entry in run['events'] if entry['kind'] == 'contact_begin' and entry['frame'] >= FRAME]
    native = run['native']
    summary = {'native_score': native['metrics'], 'native_termination': native['termination'], 'native_route_scoring_breakdown': native['driving_score_breakdown'],
               'first_logged_native_contact': contacts[0] if contacts else None, 'native_rule_observations': samples,
               'common_window_traveled_m': float(np.linalg.norm(np.diff(traveled, axis=0), axis=1).sum()) if len(traveled)>=2 else 0.,
               'common_window_speed_target_absolute_error_mps': mean(velocities) if velocities else None,
               'common_window_mean_abs_steering': mean(steering) if steering else None,
               'common_window_maximum_route_deviation_m': max((abs(run['ego'][f]['route_deviation_m']) for f in frames
                                                                 if run['ego'][f]['route_deviation_m'] is not None), default=None),
               'native_source_sha256': run['source_sha256']}
    return summary


def intervals(times):
    if not times:
        return []
    output, first, previous = [], times[0], times[0]
    for frame in times[1:]:
        if frame != previous + 1:
            output.append({'first_frame': first, 'last_frame': previous, 'duration_s': (previous-first+1)/10})
            first = frame
        previous = frame
    return [*output, {'first_frame': first, 'last_frame': previous, 'duration_s': (previous-first+1)/10}]


def contrast(before, after, thresholds):
    shared = sorted(before['ego'].keys() & after['ego'].keys())
    common = [frame for frame in shared if frame >= FRAME]
    if not common:
        raise ValueError('The two natural runs have no common physical closed-loop step')
    differences = {name: [] for name in ('xy_m', 'speed_mps', 'steer_command', 'accel_command')}
    exact = None
    for frame in common:
        a, b = [row['ego'][frame] for row in (before,after)]
        x, y = [row['controls'][frame]['action'] for row in (before,after)]
        values = {'xy_m': float(np.linalg.norm(np.asarray(a['position'][:2])-np.asarray(b['position'][:2]))),
                  'speed_mps': abs(a['speed_mps']-b['speed_mps']),
                  'steer_command': abs(x[0]-y[0]), 'accel_command': abs(x[1]-y[1])}
        for name, value in values.items():
            if value >= thresholds[name]:
                differences[name].append(frame)
        if exact is None and x != y:
            exact = {'frame': frame, 'baseline': x, 'treatment': y, 'native_absolute_change': values}
    native = [native_summary(row, common) for row in (before,after)]
    return {'after_frame': FRAME, 'common_last_frame': common[-1], 'common_post_handoff_frames': len(common),
            'first_exact_native_controller_command_difference': exact,
            'material_difference_intervals_within_common_support': {metric: intervals(frames) for metric, frames in differences.items()},
            'original_native_scene_score_delta': native[1]['native_score']['driving_score']-native[0]['native_score']['driving_score'],
            'original_route_completion_pct_delta': native[1]['native_route_scoring_breakdown']['route_completion_pct'] -
                                                   native[0]['native_route_scoring_breakdown']['route_completion_pct'],
            'baseline': native[0], 'treatment': native[1]}


def case_report(case, thresholds):
    scene = case['scene']
    runs = {method: raw_episode(scene, method) for method in TREATMENTS}
    reference, hard, pull = (runs[method] for method in TREATMENTS)
    source = original_reproduction(case['existing_native_pair']['hard-behavior'], reference)
    before = range(FRAME)
    common = all((row['observed']['first'] == reference['observed']['first']
                  and [row['ego'][f] for f in before] == [reference['ego'][f] for f in before]
                  and [row['controls'][f] for f in before] == [reference['controls'][f] for f in before]
                  and [actor for actor in row['actors'] if actor['frame'] < FRAME] ==
                      [actor for actor in reference['actors'] if actor['frame'] < FRAME]
                  and row['handoff']['candidate_plan_sha256'] == reference['handoff']['candidate_plan_sha256']) for row in runs.values())
    verified = common and all(v for k,v in source.items() if k.startswith('same_'))
    return {'scene': scene, 'edited': case['edited'], 'scope': 'verified_one_replan_intervention' if verified else 'observational_reconstruction_only',
            'exact_controller_handoff_prefix': common, 'original_hard_reproduction': source,
            'handoff_branch_and_options': {method: data['handoff'] for method,data in runs.items()},
            'source_method_record': {method: row['source'] for method,row in runs.items()},
            'pairs': {'wider_epsilon_no_interpolation_vs_narrow_hard': contrast(reference, hard, thresholds),
                      'interpolation_vs_same_epsilon_hard': contrast(hard, pull, thresholds),
                      'combined_nomination_vs_narrow_hard': contrast(reference, pull, thresholds)}}


def main():
    plan_path = FOLDER/'plan.json'
    plan = read(plan_path)
    cases = [case_report(case, plan['diagnostic_thresholds']) for case in plan['cases'] if all(
             (FOLDER/'episodes'/case['scene']/method/'native-witness.json').is_file() for method in TREATMENTS)]
    target = FOLDER/'comparison.json'
    write(target, {'status': 'TWO_COMPLETE_REGISTERED_SCENES' if len(cases)==2 else 'PARTIAL_REGISTERED_DIAGNOSTIC', 'cases': cases,
          'complete_matched_case_groups': len(cases), 'registered_scene_groups': 2, 'plan_sha256': sha(plan_path),
          'treatment': 'Only first post-replay plan. Shared frozen hard policy after the next configured replan.',
          'thresholds': plan['diagnostic_thresholds']})
    print(target)


if __name__ == '__main__':
    main()
