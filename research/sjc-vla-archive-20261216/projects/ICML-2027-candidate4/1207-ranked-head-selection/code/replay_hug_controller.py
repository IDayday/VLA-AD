"""Match divergent recorded controls to the frozen iLQR solver's fixed iterates."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'results/hugsim/concurrency'


def read(path):
    return json.loads(path.read_text())


def replay(plan, aux, solver):
    states = np.zeros((len(plan) + 1, 5))
    states[1:, :2] = plan[:, [1, 0]]
    right, forward = np.diff(np.vstack((np.zeros(2), plan)), axis=0).T
    angle = np.arctan2(right, forward)
    angle = np.where(angle > np.pi / 2, angle - np.pi, angle)
    states[1:, 2] = np.where(angle < -np.pi / 2, angle + np.pi, angle)
    speed, lateral_acceleration = aux[16], aux[19]
    if speed == 0:
        return None
    steer = np.arctan(-2.7 * lateral_acceleration / speed**2)
    initial = np.array([0., 0., 0., speed, steer])
    return np.array([iterate.input_trajectory[0] for iterate in solver.solve(initial, states)])


def main():
    protocol = read(ROOT / '1/protocol.json')
    source = Path(next(row['path'] for row in protocol['sources'] if row['path'].endswith('/hg_controller_diagnosis.py')))
    upstream = source.parents[2] / 'vendor/HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e'
    sys.path.insert(0, str(upstream))
    from sim.ilqr.lqr import ILQRSolver, solver_params, warm_start_params

    solver = ILQRSolver(replace(solver_params, max_solve_time=None), warm_start_params)
    arm, = protocol['models']
    results = {}
    for case in protocol['concurrency_cases']:
        runs = [read(ROOT / str(lane) / 'episodes' / arm / case / 'EDGE_TRACE.json') for lane in (1, 4)]
        actions = [np.array([[frame['acc'], frame['steer_rate']] for frame in run['applied']]) for run in runs]
        size = min(map(len, actions))
        divergence = np.flatnonzero(np.any(actions[0][:size] != actions[1][:size], axis=1))
        if not len(divergence):
            continue
        at = int(divergence[0])
        before = [run['steps'][at] for run in runs]
        plan, aux = before[0]['control_waypoints'], before[0]['aux']
        same = all([plan == before[1]['control_waypoints'], aux == before[1]['aux']])
        candidates = replay(np.array(plan), aux, solver) if same else None
        row = {'frame': at + 1, 'same_policy_waypoints_and_aux': same,
               'recorded_control': [act[at].tolist() for act in actions]}
        if candidates is not None:
            errors = np.max(np.abs(candidates[:, None, :] - np.array(row['recorded_control'])[None, :, :]), axis=2)
            best = np.argmin(errors, axis=0)
            row['matching_iteration'] = best.tolist()
            row['maximum_control_errors'] = errors[best, np.arange(2)].tolist()
        results[case] = row
    receipt = {'official_wall_clock_limit_seconds': solver_params.max_solve_time,
               'replay_steer_recovered_from_float32_aux': True, 'cases': results,
               'controller_source': str(upstream / 'sim/ilqr/lqr.py')}
    (ROOT / 'controller-replay.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
