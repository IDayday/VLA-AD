"""Execute the preregistered two-scene, one-replan NavSafe intervention."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import signal
import subprocess
from time import monotonic, sleep

from local_c4_entry import ARMS, LOCK, SOURCE
from navsafe_runner import HERE, ROOT, read, sha, write


FOLDER = ROOT / 'one-replan-intervention-v1'
FRAME = 8
TREATMENTS = ('hard-behavior', 'same-epsilon-hard', 'behavior-pull-e80-r400')
ACTION_AT_HANDOFF = re.compile(r'^\[EVAL\] frame 8: mode=controller .*steer=([^,]+), accel=([^,]+),')


def reference(path):
    return {'path': str(path), 'sha256': sha(path)}


def parse_command(run):
    with (run / 'run.log').open() as stream:
        for line in stream:
            match = ACTION_AT_HANDOFF.match(line)
            if match:
                return [float(value) for value in match.groups()]
    return None


def prepare():
    from policy import DELIVERY, TASK

    source_root = ROOT / 'local-consensus/paired-gate-v1'
    acceptance = read(source_root / 'accepted.json')
    scope = read(ROOT / 'freeze.json')
    if (acceptance['status'] != 'VERIFIED_REAL_NAVSAFE_ROLLOUTS' or set(acceptance['scenes']) != set(scope['gate_tokens'])
            or acceptance['arms'] != list(ARMS)):
        raise ValueError('Need the separately accepted complete frozen 16-scene physical gate')
    selected = {True: [], False: []}
    case_meta = {row['token']: row for row in scope['rows']}
    for token in acceptance['scenes']:
        paths = {arm: source_root/'episodes'/token/arm/'accepted.json' for arm in ARMS}
        receipts = {arm: read(path) for arm,path in paths.items()}
        if any(row['state'] != 'SCORED' for row in receipts.values()):
            continue
        roots = {key: Path(episode['run']) for key, episode in receipts.items()}
        commands = {arm: parse_command(root) for arm,root in roots.items()}
        if any(command is None for command in commands.values()) or commands[ARMS[0]] == commands[ARMS[1]]:
            continue
        frames = {arm: read(root/'navsafe_metrics.json')['frames']['total'] for arm,root in roots.items()}
        if any(sha(roots[arm]/'navsafe_metrics.json') != receipts[arm]['metric_sha256'] for arm in ARMS):
            raise ValueError('Unexpected changes in the witness-gate termination timing')
        entry = {'scene': token, 'edited': case_meta[token]['edited'], 'source_recording': case_meta[token]['source_recording'],
                 'earlier_frames': frames, 'already_observed_handoff_command_at_0p001': commands,
                 'existing_native_pair': {arm: reference(path) for arm, path in paths.items()}}
        selected[entry['edited']].append((max(frames.values()), token, entry))
    if any(not options for options in selected.values()):
        raise ValueError('One edited and one unedited scene must share an exact prefix and differ at the physical handoff')
    cases = [min(selected[key])[2] for key in (False, True)]
    controls = SOURCE / 'control-audit/frozen-policy.json'
    modules = [TASK / 'src/edge_evening/local_controls.py', TASK/'src/edge_evening/local_consensus.py',
               *(HERE / name for name in ('navsafe_intervention.py', 'navsafe_intervention.sh', 'navsafe_intervention_scene.py',
                                          'navsafe_intervention_readout.py'))]
    plan = {'cases': cases, 'selection': 'The shortest worst-arm full duration among fixed gate cases at first actual frame-8 command change; one edited and one unedited.',
            'trigger_frame': FRAME, 'only_treat_raw_plan_at_frame': FRAME, 'resume_baseline_on_frame': 13, 'readouts': list(TREATMENTS),
            'constant_continuation_readout': TREATMENTS[0], 'source_actor_lock_sha256': sha(LOCK), 'closed_gate_sha256': sha(source_root/'accepted.json'),
            'source_mechanism_controls_sha256': sha(controls), 'original_native_freeze_sha256': sha(ROOT/'freeze.json'),
            'diagnostic_thresholds': {'xy_m': .10, 'speed_mps': .10, 'steer_command': .01, 'accel_command': .02},
            'source_files': {str(path): sha(path) for path in modules}}
    primary = FOLDER / 'plan.json'
    if primary.is_file() and read(primary) != plan:
        raise ValueError('The intervention design cannot change after the source-scene selection')
    write(primary, plan)
    locked = read(LOCK)
    deps = locked['arms']['hard-behavior']['dependencies']
    actor = {'backbone_sha256': read(DELIVERY / 'manifest.json')['frozen_g2_checkpoint_sha256'],
             'arms': {'hard-behavior': {'plugin': reference(HERE/'navsafe_intervention_readout.py'), 'checkpoint': reference(primary),
                                      'dependencies': [reference(LOCK), reference(controls), reference(modules[0]), *deps]}}}
    write(FOLDER/'actor-lock.json', actor)
    print(primary, flush=True)


def memory():
    payload = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],
                                      text=True, timeout=10).splitlines()
    if len(payload) != 1:
        raise ValueError('This bounded engineering replay requires one DSW accelerator')
    return tuple(map(int, payload[0].split(',')))


def play(scene, treatment, seconds):
    out = FOLDER / 'episodes' / scene / treatment
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', EDGE_NAVSAFE_ENGINEERING='0', NAVSAFE_PPU_SCENE=scene,
               EDGE_NAVSAFE_CACHE=str(out/'cache'), EDGE_NAVSAFE_BRANCH_READOUT=treatment,
               EDGE_NAVSAFE_BRANCH_ACTOR_LOCK=str(FOLDER/'actor-lock.json'),
               EDGE_NAVSAFE_BRANCH_READOUT_AUDIT=str(out/'branch-readout.jsonl'),
               EDGE_NAVSAFE_BRANCH_NATIVE_STEPS=str(out/'native-step-info.jsonl'))
    with (out/'run.log').open('x') as log:
        child = subprocess.Popen([HERE/'navsafe_intervention.sh', scene, out, 'hard-behavior'], env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    peak = 0
    try:
        until = start + seconds
        while child.poll() is None:
            used, total = memory()
            peak = max(peak, used)
            if total - used < 10240:
                raise RuntimeError('Two independent native NavSafe lanes left less than 10 GiB on the supplemental DSW card')
            if monotonic() > until:
                raise TimeoutError(f'Bounded standard-protocol diagnostic expired for {scene}/{treatment}')
            sleep(4)
        if child.returncode or not (out/'reactivity_trace.zip').is_file() or not (out/'navsafe_metrics.json').is_file():
            raise RuntimeError(f'Native closed-loop intervention did not produce all accepted artifacts: {out}')
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    result = {'scene': scene, 'readout': treatment, 'elapsed_s': monotonic()-start, 'peak_memory_mib': peak,
              'native_outputs': {name: reference(out/name) for name in ('navsafe_metrics.json', 'policy.jsonl', 'reactivity_trace.zip',
                               'native-step-info.jsonl', 'branch-readout.jsonl', 'plan_records.json')}}
    write(out/'native-witness.json', result)
    print(scene, treatment, result['elapsed_s'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run'))
    opts = parser.parse_args()
    if opts.mode == 'prepare':
        prepare()
        return
    plan = read(FOLDER/'plan.json')
    if any(sha(path) != digest for path,digest in plan['source_files'].items()):
        raise ValueError('The declared physical intervention source changed')
    used, capacity = memory()
    if used > 2048 or capacity < 64000:
        raise ValueError('Do not interrupt another DSW workload')
    jobs = [(case['scene'], act) for act in TREATMENTS for case in plan['cases']]
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = [executor.submit(play, scene, act, 1800) for scene,act in jobs]
        for result in pending:
            result.result()


if __name__ == '__main__':
    main()
