"""Observe the existing source guard on the fixed native HUGSIM initial observations only."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from bc_guard import ACTOR, NAME, POLICY, ROOT, TASK, digest, read, unchanged
from hug_panel import CONTROLLER, HOME, hug
from hug_search import RUNTIME
from anchor_hug import roster


MIX = 'anchor-bc-mean-joint-a33'
DIRECT = 'anchor-bc-mean-pure-control'
BASE = ROOT / 'HUGSIM-first'
PROGRAM = Path(__file__)
CAPTURE = PROGRAM.with_name('guard_capture_agent')


class FirstDecisionObserved(Exception):
    pass


def prepare():
    sealed = read(ROOT / 'freeze.json')
    if sealed['actor']['sha256'] != digest(ACTOR) or sealed['policy']['sha256'] != digest(POLICY):
        raise ValueError('Changed observed gate since full NAVTEST declaration')
    arm = {'kind': 'custom', 'method': NAME, 'weights': str(POLICY), 'weights_sha256': digest(POLICY),
           'plugin': str(ACTOR), 'plugin_sha256': digest(ACTOR)}
    unchanged(HOME / NAME / 'hug-entry.json', arm)
    original = RUNTIME / MIX / 'gate/protocol.json'
    p = read(original)
    if p['controller'] != CONTROLLER or p['gate_cases'] != [r['scenario_id'] for r in roster()]:
        raise ValueError('The fixed real panel differs from the earlier mixed and pure operating regime')
    sources = p['sources'] + [hug.file_ref(ACTOR), hug.file_ref(POLICY), hug.file_ref(PROGRAM), hug.file_ref(CAPTURE / 'actor.py')]
    unchanged(BASE / 'protocol.json', {**p, 'models': {NAME: arm}, 'sources': sources})


def probe(rank, world, smoke=False):
    native = hug.simulator_run
    cfg = read(BASE / 'protocol.json')
    stage = BASE / ('smoke' if smoke else 'production')
    results = stage / 'observations'
    stage.mkdir(exist_ok=True, parents=True)
    rows = hug.cases(cfg)
    if len(rows) != 32:
        raise ValueError('Incomplete fixed HUGSIM panel')
    mine = rows[:1] if smoke else rows[rank::world]
    native.simulator_environment(stage, rank, any(row['load_HD_map'] for row in mine))
    sys.path.append(str(hug.ALPA_SIM_CODE))
    from nav_endpoint import install
    import simulator
    sys.path.append(str(native.EARLY))
    from hugsim_idm_limit import install as install_idm_limit

    install()
    recovery = install_idm_limit()
    with patch.object(native, 'HERE', CAPTURE):
        actor = native.create_actor(simulator.Actor, BASE / 'protocol.json', NAME, stage / f'worker-{rank:03}' / 'actor.log')
    try:
        unchanged(stage / f'worker-{rank:03}' / 'device.json', actor.device)
        original_request = actor.request

        def stop_after_observation(action, *args):
            result = original_request(action, *args)
            if action == 'STEP':
                raise FirstDecisionObserved
            return result

        actor.request = stop_after_observation
        for row in mine:
            token = row['scenario_id']
            actor.scenario = token
            recovery.clear()
            with native.trace_simulator(simulator, actor), TemporaryDirectory(dir=stage) as tmp:
                try:
                    simulator.run_episode(actor, row, Path(tmp))
                except FirstDecisionObserved:
                    pass
                else:
                    raise ValueError('Initial observation capture ran beyond its first actual decision')
            if len(actor.steps) != 1 or actor.applied:
                raise ValueError('The first-observation run executed a controller action')
            step = actor.steps[0]
            control_path = RUNTIME / MIX / 'gate/episodes' / MIX / token
            baseline = read(control_path / 'accepted.json')
            original = read(control_path / 'EDGE_TRACE.json')['steps'][0]
            if ({k: step[k] for k in baseline['first']} != baseline['first']
                    or step['first_features_sha256'] != original['first_features_sha256']):
                raise ValueError(f'Observed HUGSIM camera/state or model query differs from the actual frozen first input in {token}')
            d = step['source_support_distance']
            if not np.isfinite(d):
                raise ValueError('Unsupported or incomplete first state')
            threshold = read(POLICY)['threshold']
            chosen = DIRECT if d > threshold else MIX
            if chosen == MIX or (RUNTIME / DIRECT / 'gate/complete.json').is_file():
                phase = RUNTIME / chosen / 'gate/episodes' / chosen / token / 'EDGE_TRACE.json'
                expected = np.asarray(read(phase)['steps'][0]['native_plan'], dtype=np.float32)
                error = float(np.max(np.abs(np.asarray(step['native_plan'], dtype=np.float32) - expected)))
                if error > 1.e-5:
                    raise ValueError('The guard changed the branch trajectory at the exact accepted real observation')
            else:
                error = None
            unchanged(results / token / 'observed.json', {'scenario': token, 'policy': digest(POLICY), 'cadence_us': 250000,
                      'identical_initial_input': True, 'first_query_sha256': step['first_features_sha256']['query'],
                      'parent_trace': baseline['trace_sha256'], 'distance': d, 'outside': d > threshold,
                      'chosen': chosen, 'max_xyh_branch_error': error})
            print(token, d, d > threshold, flush=True)
    finally:
        actor.close()


def launch(smoke=False):
    prepare()
    count = 1 if smoke else 16
    import torch

    local = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')
    if len(local) != count or len(set(local)) != count or torch.cuda.device_count() != count:
        raise ValueError('Expected the approved physical card placement for the first-frame capture')
    root = BASE / ('smoke' if smoke else 'production')
    root.mkdir(exist_ok=True, parents=True)
    processes = []
    env = {**os.environ, 'LD_LIBRARY_PATH': str(hug.GL) + ':' + os.getenv('LD_LIBRARY_PATH', ''),
           'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    try:
        for rank, device in enumerate(local):
            argv = [sys.executable, '-Bu', str(PROGRAM), 'probe', '--rank', str(rank), '--world', str(count)]
            if smoke:
                argv.append('--smoke')
            with (root / f'rank-{rank:02}.log').open('a') as log:
                processes.append(subprocess.Popen(argv, env={**env, 'CUDA_VISIBLE_DEVICES': device}, stdout=log, stderr=subprocess.STDOUT))
        if any(p.wait() for p in processes):
            raise RuntimeError(f'Initial state capture failed. Inspect {root}')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
            process.wait()
    expected = hug.cases(read(BASE / 'protocol.json'))[:1] if smoke else roster()
    ids = {read(root / f'worker-{r:03}' / 'device.json')['uuid'] for r in range(count)}
    if len(ids) != count:
        raise ValueError('Different physical cards produced the conditional routing profile')
    groups = defaultdict(list)
    for row in expected:
        r = read(root / 'observations' / row['scenario_id'] / 'observed.json')
        groups[row['dataset']].append(r)
    source = {k: {'n': len(v), 'outside': sum(r['outside'] for r in v), 'initial': v} for k, v in groups.items()}
    proof = {'scope': 'first causal observations with no action executed', 'scenes': len(expected),
             'devices': count, 'sources': source, 'protocol': digest(BASE / 'protocol.json'),
             'outside': sum(v['outside'] for v in source.values()), 'threshold': read(POLICY)['threshold']}
    unchanged(root / 'accepted.json', proof)
    print(len(expected), proof['outside'], {k: v['outside'] for k, v in source.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('op', choices=('launch', 'probe'))
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world', type=int, default=1)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.op == 'launch':
        launch(args.smoke)
    else:
        probe(args.rank, args.world, args.smoke)
