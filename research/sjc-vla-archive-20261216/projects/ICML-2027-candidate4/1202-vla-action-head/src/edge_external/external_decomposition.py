"""Explain score and action differences using complete, native-verified paired scene groups."""

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import aclosing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np

from alpa_runner import prior_stack
from external_progress import ALPA, ALPA_GATE, NAV, NAV_GATE, SIGNATURE, collect_alpasim, collect_navsafe, digest, pair
from policy import RUNTIME, read, sha
from submit_campaign import BASELINE

from alpasim_contract import write
from alpasim_paired import metrics


CONTROLS = re.compile(r'^\[EVAL\] frame (\d+): mode=controller .*?steer=([-+.\d]+), accel=([-+.\d]+),')
MAIN, CONTROL = BASELINE


def first_changed(left, right):
    common = sorted(left.keys() & right.keys())
    return next((frame for frame in common if left[frame] != right[frame]), None)


def trace_map(path, field):
    with path.open() as source:
        rows = [json.loads(line) for line in source]
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Repeated native policy query: {path}')
    return result


def motion_difference(m, c, comparison_arms=BASELINE):
    candidate, reference = comparison_arms
    delta = np.asarray(m['plan'] if 'plan' in m else m['trajectory']) - np.asarray(c['plan'] if 'plan' in c else c['trajectory'])
    wrapped = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
    return {'max_waypoint_xy_m': float(np.max(np.linalg.norm(delta[:, :2], axis=1))),
            'max_waypoint_yaw_rad': float(np.max(np.abs(wrapped))), 'terminal_xy_m': float(np.linalg.norm(delta[-1, :2])),
            'selected_slots': {candidate: m['selected_slot'], reference: c['selected_slot']},
            'actual_policy_plan_sha256': {candidate: m['plan_sha256'], reference: c['plan_sha256']}}


def nav_control_log(path):
    with path.open() as source:
        output = {}
        for number, line in enumerate(source, start=1):
            match = CONTROLS.search(line)
            if match:
                frame, steer, accel = match.groups()
                output[int(frame)] = {'steering': float(steer), 'acceleration': float(accel), 'log_line': number}
    return output


def nav_episode(match):
    path = Path(match['receipt'])
    event = read(path)
    run = Path(event['run'])
    native = run / 'navsafe_metrics.json'
    data = read(native) if event['state'] == 'SCORED' else read(run / 'event_outcome.json')
    breakdown = data.get('driving_score_breakdown', {})
    channels = {row['channel']: {name: row[name] for name in ('factor', 'count', 'pct') if name in row}
                for row in breakdown.get('channels', [])}
    stop = data['termination']
    if isinstance(stop, str):
        stop = {'reason': stop}
    return {'receipt': str(path), 'native_scores_sha256': event['metric_sha256'], 'score': event['score'], 'success': event['success'],
            'state': event['state'], 'termination': stop, 'route_completion_pct': breakdown.get('route_completion_pct'),
            'penalty_multiplier': breakdown.get('penalty'), 'penalty_channels': channels,
            'termination_infractions': breakdown.get('not_in_penalty'), 'native_run': str(run),
            'scored_seconds': data.get('frames', {}).get('scored_window_s')}


def nav_difference(arms, comparison_arms=BASELINE):
    candidate, reference = comparison_arms
    roots = {arm: Path(row['native_run']) for arm, row in arms.items()}
    steps = {arm: trace_map(root / 'policy.jsonl', 'frame') for arm, root in roots.items()}
    histories = {arm: read(root / 'plan_records.json') for arm, root in roots.items()}
    if {row['handoff_frame'] for row in histories.values()} != {8}:
        raise ValueError('Unexpected NavSafe replay-to-controller handoff')
    activated = {arm: {row['frame'] for row in history['predictions'] if not row['is_warmup']}
                 for arm, history in histories.items()}
    action_hashes = {arm: {frame: row['plan_sha256'] for frame, row in trace.items() if frame in activated[arm]}
                     for arm, trace in steps.items()}
    frame = first_changed(action_hashes[candidate], action_hashes[reference])
    controls = {arm: nav_control_log(root / 'run.log') for arm, root in roots.items()}
    control_values = {arm: {frame: (line['steering'], line['acceleration']) for frame, line in trace.items()}
                      for arm, trace in controls.items()}
    commanded = first_changed(control_values[candidate], control_values[reference])
    poses = {arm: {line['frame']: (line['position'], line['heading'], line['speed_mps']) for line in history['executed']}
             for arm, history in histories.items()}
    physical = first_changed(poses[candidate], poses[reference])
    required = set(range(8))
    replay_equal = (required.issubset(poses[candidate]) and required.issubset(poses[reference])
                    and all(poses[candidate][k] == poses[reference][k] for k in required))
    early = commanded == 8 and replay_equal
    return {'common_replayed_prefix_exact': replay_equal, 'first_active_plan_difference': None if frame is None else
            {'frame': frame, **motion_difference(steps[candidate][frame], steps[reference][frame], comparison_arms)},
            'first_logged_applied_controller_difference': None if commanded is None else {'frame': commanded,
             'log_precision_decimal_places': 3, **{arm: controls[arm][commanded] for arm in comparison_arms}},
            'first_logged_applied_controller_difference_on_matched_handoff': early,
            'first_post_step_physical_state_difference': None if physical is None else
            {'frame': physical, **{arm: {'position_xyz': poses[arm][physical][0], 'heading': poses[arm][physical][1],
                                        'speed_mps': poses[arm][physical][2]} for arm in comparison_arms}},
            'records': {arm: {file: {'path': str(root / file), 'sha256': sha(root / file)}
                             for file in ('run.log', 'plan_records.json', 'policy.jsonl')} for arm, root in roots.items()}}


def summarize(rows, *, nav, comparison_arms=BASELINE):
    candidate, reference = comparison_arms
    applied = [row for row in rows if row['delta'] is not None]
    event = defaultdict(list)
    for row in rows:
        a, b = [row['arms'][arm]['termination']['reason'] for arm in comparison_arms]
        event[a, b].append(row['delta'])
    values = [row['delta'] for row in applied]
    score_pairs = {arm: mean(row['arms'][arm]['score'] for row in applied) if applied else None for arm in comparison_arms}
    report = {'scenes': len(rows), 'paired_numeric_scores': len(applied), 'scores_on_paired_numeric_scenes': score_pairs,
              'mean_native_delta': mean(values) if values else None, 'improved': sum(x > 0 for x in values),
              'regressed': sum(x < 0 for x in values), 'tied': sum(x == 0 for x in values),
              'termination_pairs': [{candidate: k[0], reference: k[1], 'cases': len(delta),
                                     'mean_delta_on_scorable': mean(x for x in delta if x is not None) if any(x is not None for x in delta) else None}
                                    for k, delta in sorted(event.items(), key=lambda value: (-len(value[1]), value[0]))]}
    if nav:
        report['progress_penalty_decomposition'] = {name: mean(row['progress_penalty_decomposition'][name] for row in applied) if applied else None
                for name in ('progress_contribution', 'penalty_contribution', 'native_rounded_fields_residual')}
        report['common_prefix_controller_changes'] = sum(row['action']['first_logged_applied_controller_difference_on_matched_handoff'] for row in rows)
        report['common_prefix_witness_tokens'] = [row['scene'] for row in rows if row['action']['first_logged_applied_controller_difference_on_matched_handoff']][:10]
    return report


def roots_for_nav(campaign):
    frozen = read(NAV / 'freeze.json')
    schedule = read(NAV / 'balanced-schedule.json')
    roots = [NAV / f'paired-interleave-{i:02}-v3' for i in range(4)]
    return [(NAV_GATE, set(frozen['gate_tokens'])), *((root, set(tokens)) for root, tokens in zip(roots, schedule['layouts']['4']['shards'], strict=True))]


def roots_for_alpa(campaign):
    pulse = read(ALPA_GATE / 'plan.json')
    roots = [ALPA / f'two-lane-shard-interleave-{i:02}-v3' for i in range(16)]
    return [(ALPA_GATE, {case['clip_id'] for case in pulse['cases']}),
            *((root, set(tokens)) for root, tokens in zip(roots, campaign['alpa_full_cases'], strict=True))]


def complete_groups(roots, rows):
    groups = []
    for root, scenes in roots:
        proof = root / 'accepted.json'
        if not proof.is_file():
            continue
        data = read(proof)
        report, ready = pair(rows, scenes)
        if (report['paired_verified'] != len(scenes) or tuple(data['arms']) != BASELINE
                or data['status'] not in ('VERIFIED_REAL_NAVSAFE_ROLLOUTS', 'VERIFIED_REAL_ALPASIM_ROLLOUTS')):
            raise ValueError(f'Accepted batch does not provide the entire paired scene group: {root}')
        groups.append((root.name, ready, sha(proof)))
    return groups


def nav_snapshot(groups, root, comparison_arms=BASELINE):
    manifest = {row['token']: row for row in read(NAV / 'freeze.json')['rows']}
    results = {}
    for group, rows, signature in groups:
        output = []
        for case, pair_rows in rows.items():
            source = manifest[case]
            arms = {arm: nav_episode(row) for arm, row in pair_rows.items()}
            scores = [arms[arm]['score'] for arm in comparison_arms]
            decomposition, delta = None, None
            if None not in scores:
                r1, r0 = [arms[arm]['route_completion_pct'] for arm in comparison_arms]
                p1, p0 = [arms[arm]['penalty_multiplier'] for arm in comparison_arms]
                progress, penalty = (r1-r0) * (p1+p0)/2, (p1-p0) * (r1+r0)/2
                delta = scores[0] - scores[1]
                decomposition = {'progress_contribution': progress, 'penalty_contribution': penalty,
                                 'native_rounded_fields_residual': delta - progress - penalty}
            output.append({'scene': case, 'source_recording': source['source_recording'], 'event_type': source['event_type'],
                           'edited': source['edited'], 'first_observation_sha256': digest(pair_rows[comparison_arms[0]]['first']),
                           'delta': delta, 'arms': arms, 'action': nav_difference(arms, comparison_arms),
                           'progress_penalty_decomposition': decomposition})
        file = root / 'navsafe' / group / 'paired-scenes.json'
        write(file, output)
        results[group] = {**summarize(output, nav=True, comparison_arms=comparison_arms), 'rows': str(file),
                          'native_group_sha256': signature, 'rows_sha256': sha(file)}
    return results


def alpa_category(data):
    collision, offroad = data.get('collision_at_fault', 0) > 0, data.get('offroad', 0) > 0
    if collision and offroad:
        return 'at_fault_collision_and_offroad'
    if collision:
        return 'at_fault_collision'
    if offroad:
        return 'offroad'
    if data.get('collision_any', 0) > 0:
        return 'other_contact'
    return 'no_offroad_or_contact_detected'


async def native_alpa_action(path, decision):
    from alpasim_utils.geometry import pose_from_grpc
    from alpasim_utils.logs import async_read_pb_log

    now, step = decision['t0_us'], decision['decision']
    timestamp, seed = None, None
    async with aclosing(async_read_pb_log(path, raise_on_malformed=True)) as stream:
        async for event in stream:
            name = event.WhichOneof('log_entry')
            if name == 'driver_session_request':
                seed = event.driver_session_request.random_seed
            elif name == 'driver_request':
                timestamp = event.driver_request.time_now_us
            elif name == 'driver_return' and timestamp == now and event.driver_return.trajectory.poses:
                response = event.driver_return
                poses = response.trajectory.poses
                if (seed != decision['seed'] - step or [pose.timestamp_us for pose in poses] != [now + k * 500_000 for k in range(9)]):
                    raise ValueError(f'The differing planner action did not reach the expected native controller: {path}')
                inverse = pose_from_grpc(poses[0].pose).inverse()
                real = []
                for pose in poses[1:]:
                    local = inverse @ pose_from_grpc(pose.pose)
                    xyz, _ = local.to_proto()
                    real.append([xyz[0], xyz[1], local.yaw()])
                residual = np.asarray(real) - np.asarray(decision['plan'], dtype=np.float32)
                residual[:, 2] = np.arctan2(np.sin(residual[:, 2]), np.cos(residual[:, 2]))
                error = float(np.max(np.abs(residual)))
                if error > .00012:
                    raise ValueError(f'Native driver output and policy differ by {error}: {path}')
                return {'max_absolute_pose_error': error,
                        'native_driver_response_sha256': sha256(response.SerializeToString(deterministic=True)).hexdigest(),
                        'submitted_poses': 8}
    raise ValueError(f'No log of the differing planner action traversing the native AlpaSim driver: {path}')


async def native_alpa_pair(episodes, traces, when):
    receipts = await asyncio.gather(*(native_alpa_action(episodes[arm]['rollout_asl'], traces[arm][when]) for arm in BASELINE))
    return dict(zip(BASELINE, receipts, strict=True))


def alpa_snapshot(groups, root, config):
    prior_stack()
    from aggregate_campaign import aggregate

    output = {}
    for group, rows, signature in groups:
        destination = root / 'alpasim' / group
        native = {}
        for arm in BASELINE:
            official = destination / 'native' / arm
            aggregate([row[arm]['native_row'] for row in rows.values()], official, config)
            native[arm], _ = metrics(official / 'results-summary.json')
            if set(native[arm]) != set(rows):
                raise ValueError('The official native evaluator must preserve the complete scene subset')
        episodes = []
        for case, arms in rows.items():
            traces, episode = {}, {}
            for arm in BASELINE:
                receipt = arms[arm]['native_row']
                row = native[arm][case]
                rollout = Path(receipt['rollout_directory'])
                trace = rollout.parents[2] / 'input_trace' / (receipt['rollout_uuid'] + '.jsonl')
                if row['rollout_id'] != f"{receipt['seed']}__{receipt['rollout_uuid']}" or not trace.is_file():
                    raise ValueError('Official scored rollout and actual action call do not match')
                traces[arm] = trace_map(trace, 't0_us')
                native_row = row['metrics']
                episode[arm] = {'score': row['score'], 'termination': {'reason': alpa_category(native_row)},
                                'native_metrics': native_row, 'action_trace': str(trace), 'action_trace_sha256': sha(trace),
                                'raw_native_metrics_sha256': arms[arm]['metrics_sha256'], 'rollout_asl': str(rollout / 'rollout.asl')}
            when = first_changed(*({stamp: row['plan_sha256'] for stamp, row in traces[arm].items()} for arm in BASELINE))
            first = None if when is None else {'t0_us': when, 'time_since_first_control_s': (when - min(traces[MAIN])) / 1_000_000,
                       **motion_difference(traces[MAIN][when], traces[CONTROL][when]),
                       'verified_native_driver_responses': asyncio.run(native_alpa_pair(episode, traces, when))}
            episodes.append({'scene': case, 'arms': episode, 'delta': episode[MAIN]['score'] - episode[CONTROL]['score'],
                             'first_observation_sha256': digest(arms[MAIN]['first']), 'first_logged_planner_action_difference': first})
        file = destination / 'paired-scenes.json'
        write(file, episodes)
        output[group] = {**summarize(episodes, nav=False), 'rows': str(file), 'rows_sha256': sha(file), 'native_group_sha256': signature}
    return output


def local_witness():
    from local_c4_entry import ARMS
    from navsafe_runner import actions
    from stage_navsafe_expert import PROOF, TOKEN

    preferred, hard = ARMS
    receipts = {arm: NAV / 'local-consensus/dsw-v2/episodes' / TOKEN / arm / 'accepted.json' for arm in ARMS}
    receipts['expert'] = NAV / 'dsw-expert-matched-v1/episodes' / TOKEN / 'expert/accepted.json'
    samples = {arm: read(path) for arm, path in receipts.items()}
    first = samples[preferred]['observed']['first']
    for arm, row in samples.items():
        if (row['observed']['first'] != first or row['observed'] != actions(Path(row['run']), True)
                or Path(row['run']).parent != receipts[arm].parent):
            raise ValueError(f'The native common-prefix witness changed: {arm}')
    comparisons = {}
    for comparator in (hard, 'expert'):
        paired = preferred, comparator
        comparisons[comparator] = nav_difference({arm: {'native_run': samples[arm]['run']} for arm in paired}, paired)
    target = NAV / 'local-common-prefix-dsw.json'
    write(target, {'scene': TOKEN, 'status': 'MATCHED_LIVE_NAVSAFE_HANDOFF_FIXED_POLICIES', 'observations_sha256': digest(first),
                   'physics_control_handoff_frame': 8, 'engineering_scope': True,
                   'expert_preflight_sha256': sha(PROOF), 'comparisons': comparisons,
                   'signed_episode_receipts': {arm: {'path': str(path), 'sha256': sha(path)} for arm, path in receipts.items()}})
    print(target)


def local_closed():
    from navsafe_expert_comparison import ARMS, LOCAL, LOCAL_NAMES, verify

    groups = []
    for name in LOCAL_NAMES:
        root = LOCAL / name
        proof = root / 'accepted.json'
        if not proof.is_file():
            continue
        scenes = verify(LOCAL, [name], ARMS)
        evaluated = {token: {arm: {'first': item['observed']['first'],
                                   'receipt': str(root/'episodes'/token/arm/'accepted.json')} for arm,item in rows.items()}
                     for token,rows in scenes.items()}
        if any(len(rows)!=2 or rows[ARMS[0]]['first'] != rows[ARMS[1]]['first'] for rows in evaluated.values()):
            raise ValueError('Changed local NavSafe pre-control match')
        groups.append((name, evaluated, sha(proof)))
    now = datetime.now(timezone.utc)
    output = NAV/'local-diagnostics'/now.strftime('%Y%m%dT%H%M%SZ')
    summary = nav_snapshot(groups, output, ARMS)
    target = NAV/'local-native-decomposition.json'
    write(target, {'snapshot_utc': now.isoformat(), 'same_frozen_menu_readouts': ARMS, 'scenes': sum(row['scenes'] for row in summary.values()),
                   'completed_groups': summary, 'separate_from_full_280_until_all_groups_complete': True})
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-witness', action='store_true')
    parser.add_argument('--local-closed', action='store_true')
    args = parser.parse_args()
    if args.local_witness:
        local_witness()
        return
    if args.local_closed:
        local_closed()
        return
    signed = read(SIGNATURE)
    nr, _, _, issues = collect_navsafe(signed)
    ar, _, _, other_issues, cfg = asyncio.run(collect_alpasim(signed))
    stamp = datetime.now(timezone.utc)
    folder = RUNTIME / 'decomposition' / stamp.strftime('%Y%m%dT%H%M%SZ')
    folder.mkdir(parents=True)
    report = {'snapshot_utc': stamp.isoformat(), 'comparison_arms': BASELINE,
              'scope': 'Completed signed groups only, one observation per matched scenario, no retuning',
              'navsafe': nav_snapshot(complete_groups(roots_for_nav(signed), nr), folder),
              'alpasim': alpa_snapshot(complete_groups(roots_for_alpa(signed), ar), folder, cfg),
              'unaccepted_episode_errors': {'navsafe': issues, 'alpasim': other_issues},
              'interpretation': {'navsafe': 'Progress and violation contributions are arithmetic from native rounded fields. The first logged LQR command may have 0.001 rounding. Frame 8 is the first closed-loop action after exactly matched replay.',
                                 'alpasim': 'Paired native evaluation event families and actual traced planner action. Native execution ASL paths are retained for independent controller and driver replay.'}}
    write(folder / 'complete-groups.json', report)
    write(RUNTIME / 'paired-decomposition.json', report)
    print(folder / 'complete-groups.json')


if __name__ == '__main__':
    main()
