"""Actual 16-device F launcher; one training process per device, no stacking."""
from vis_common_v1 import *
import argparse
import socket
import subprocess
import time


def main(a):
    cfg = read(ROOT / 'configs' / (a.mode + '.json'))
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    assert len(devices) == len(set(devices)) == 16
    scope = a.scope
    folder = Path(cfg['workflow_root']) / 'F' / scope
    launch = folder / 'launch_v1'
    launch.mkdir(parents=True, exist_ok=False)
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    children = []
    start = time.perf_counter()
    try:
        for rank, device in enumerate(devices):
            log = (launch / f'rank{rank:02d}.log').open('x')
            cmd = [sys.executable, '-u', '-B', str(ROOT / 'code/vis_train_v2.py'),
                '--mode', a.mode, '--scope', scope, '--rank', str(rank), '--world', '16']
            if a.steps:
                cmd += ['--steps', str(a.steps)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port), PYTHONDONTWRITEBYTECODE='1')
            children.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log, rank))
        while any(p.poll() is None for p, _, _ in children):
            failures = [dict(rank=r, rc=p.returncode) for p, _, r in children if p.poll() not in [None, 0]]
            assert not failures, failures
            live = folder / 'LIVE.json'
            if live.exists():
                value = read(live)
                progress(value['updates'], value['total'], 'VIS_F_training')
            time.sleep(10)
        assert all(p.returncode == 0 for p, _, _ in children)
        costs = [read(folder / f'rank{r:02d}_COST.json') for r in range(16)]
        expected = a.steps if a.steps else 5364
        assert all(c['world'] == 16 and c['updates'] == expected for c in costs)
        exposed = sum(c['valid_local_exposures'] for c in costs)
        assert exposed == (64*a.steps if a.steps else 343252)
        for epoch in range(2 if a.steps else 5):
            states = [read(folder / f'epoch{epoch}/rank{r:02d}_FINAL.json') for r in range(16)]
            assert len({r['weights_sha256'] for r in states}) == 1
        wall = time.perf_counter()-start
        loop = sum(max(c['epoch_metrics'][e]['loop_wall_seconds'] for c in costs) for e in range(1 if a.steps else 4))
        save(folder / 'COST_AND_COURSE.json', dict(status='PASS_VISUAL_F_ACTUAL16_COURSE', time=stamp(),
            config=ref(ROOT / 'configs' / (a.mode + '.json')), world=16, physical_devices=devices,
            updates=expected, valid_exposures=exposed, executed_exposures=sum(c['executed_local_exposures'] for c in costs),
            wall_seconds=wall, allocated_GPU_hours=16*wall/3600, training_loop_wall_seconds=loop,
            mean_step_seconds=loop/expected, valid_training_scenes_per_second=exposed/loop,
            CPU_seconds=sum(c['CPU_seconds'] for c in costs),
            nominal_trainable_parameters=costs[0]['nominal_trainable_parameters'],
            new_adapter_parameters=costs[0]['adapter_parameters'], F_resident_parameters=costs[0]['F_resident_parameters'],
            peak_GPU_allocated_bytes=max(c['peak_GPU_allocated_bytes'] for c in costs),
            peak_GPU_reserved_bytes=max(c['peak_GPU_reserved_bytes'] for c in costs),
            rank_costs=[ref(folder / f'rank{r:02d}_COST.json') for r in range(16)],
            no_inline_validation_or_TEST_loss_or_selection=True, full_feedback_arrays_preloaded_but_only_TRAIN_indices_in_loss=True,
            forward_inputs_only_candidate_query_ego_and_visual=True, no_A_G_or_expert_training=True,
            all_rank_weights_equal=True, engineering_only=bool(a.steps)))
        print('VISUAL_F_REAL16_COURSE_READY', a.mode, expected, flush=True)
    finally:
        for child, _, _ in children:
            if child.poll() is None:
                child.terminate()
        for child, log, _ in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
            log.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    p.add_argument('--scope', default='formal'); p.add_argument('--steps', type=int, default=0)
    main(p.parse_args())
