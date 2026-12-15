"""Test both observation transports and, when requested, one real worker call."""
import argparse
from importlib import util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from navsafe_adapter import DirectActor, NativeIL, checked_input, observation_digest
from navsafe_worker import direct_case
from navsafe_zero import IL, TASK, UPSTREAM, VLM, store


def smoke(args):
    root = args.output.parent / args.output.stem
    root.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(root.resolve())
    import tempfile
    tempfile.tempdir = str(root.resolve())
    cam = np.indices((1120, 1920), dtype=np.uint16)
    front = np.stack((cam[1] % 251, cam[0] % 241, (cam[0] + cam[1]) % 239), axis=-1).astype(np.uint8)
    result = {'synthetic_camera_fixture': True, 'closed_loop_engine_run': False, 'scores_read': False}
    # Import the real constants without loading the evaluator's dependency graph.
    name = 'navsafe.evaluation.utils.constants'
    spec = util.spec_from_file_location(name, UPSTREAM / 'navsafe/evaluation/utils/constants.py')
    constants = util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    observations, plans = {}, {}
    sentinel = Path(root / 'no-external-fields')
    reference = np.array([[.75 * i, .01 * i * i, .021 * i] for i in range(1, 9)], dtype=np.float32)
    for adapter_class in (NativeIL, DirectActor):
        adapter = adapter_class(checkpoint_path=str(sentinel))
        raw = None
        for step in (0, 5, 10, 15):
            ego = {'position': [12 + step / 2, 4 + step / 3, 0.], 'heading': .4 + step / 100,
                   'velocity': [2.5, .2], 'acceleration': [1.1, .08], 'command': 1,
                   'future_expert': sentinel, 'agents': sentinel}
            with patch.dict(sys.modules, {name: constants}):
                raw = adapter.prepare_input({'CAM_F0': front, 'CAM_B0': sentinel}, ego, {'map': sentinel}, step)
        rgb, history, status = checked_input(raw)
        image_hash = observation_digest(rgb, history, status)
        observations[adapter.arm] = {'rgb_hwc': list(rgb.shape), 'sha256': image_hash, 'anchor': adapter.record_anchor,
                                     'past_pose_count': len(history), 'status_width': len(status)}
        adapter.record_observation = {'frame': adapter.record_frame, 'observation_sha256': image_hash,
                                      'ego_anchor_world': adapter.record_anchor}
        with patch.dict(os.environ, {'C4_NAVSAFE_ACTION_TRACE': str(root / f'{adapter.arm}.jsonl')}):
            output = adapter.parse_output({'trajectory': reference}, {})
        np.testing.assert_array_equal(output['trajectory'], reference[:, [1, 0]])
        np.testing.assert_array_equal(output['heading'], reference[:, 2])
        assert adapter.get_waypoint_dt() == .5
        if adapter.arm == 'direct':
            from features_online import prompt_and_aux

            case, aux = direct_case(rgb, history, status)
            _, computed = prompt_and_aux(case)
            np.testing.assert_allclose(computed, aux, rtol=0, atol=2e-6)
            result['direct_aux_max_abs_error'] = float(np.max(np.abs(computed - aux)))
        if adapter.arm not in args.real_arm:
            continue
        checkpoint = IL if adapter.arm == 'native-il' else args.checkpoint
        if checkpoint is None:
            raise ValueError('Give --checkpoint for the technical direct arm only')
        executable = args.il_python if adapter.arm == 'native-il' else args.direct_python
        command = [str(executable), '-B', str(TASK / 'src/navsafe_worker.py'), '--arm', adapter.arm,
                   '--checkpoint', str(checkpoint), '--upstream', str(UPSTREAM), '--vlm-path', str(VLM),
                   '--cache', str(root / f'{adapter.arm}-cache'), '--seed', '0', '--width', '1536',
                   '--policy-module', 'continuous_policy', '--device', 'cuda:0']
        start = perf_counter()
        with (root / f'{adapter.arm}-worker.log').open('w') as log:
            proc = subprocess.run(command, input=json.dumps(raw) + '\n', text=True, stdout=subprocess.PIPE,
                                  stderr=log, timeout=130)
        lines = proc.stdout.splitlines()
        if proc.returncode == 0 and len(lines) == 2 and lines[0] == 'READY':
            reply = json.loads(lines[1])
        else:
            reply = {'error': f'Worker exited {proc.returncode} before a valid response'}
        if 'trajectory' in reply:
            trajectory = np.asarray(reply['trajectory'], dtype=np.float32)
            assert trajectory.shape == (8, 3) and np.isfinite(trajectory).all()
        else:
            trajectory = None
        plans[adapter.arm] = {'valid_plan': trajectory is not None, 'shape': list(trajectory.shape) if trajectory is not None else None,
                              'error': reply.get('error'), 'wall_s_including_load': perf_counter() - start}
    assert observations['native-il'] == observations['direct']
    result.update(observations=observations, same_observations=True, coordinate_fixture_passed=True,
                  real_policy_workers=plans)
    store(args.output, result)
    if any(not row['valid_plan'] for row in plans.values()):
        raise SystemExit('One or more DSW worker probes failed. See receipt and worker logs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--real-arm', choices=('native-il', 'direct'), action='append', default=[])
    parser.add_argument('--il-python', default=sys.executable, type=Path)
    parser.add_argument('--direct-python', default=sys.executable, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    smoke(parser.parse_args())


if __name__ == '__main__':
    main()
