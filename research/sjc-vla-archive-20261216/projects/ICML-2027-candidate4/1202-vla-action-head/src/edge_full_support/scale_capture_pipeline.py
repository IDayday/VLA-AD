"""Feed two real World4Scorer partitions while producing G2 FP32 action surfaces."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import scale_capture as capture
import scale_capture_teacher as world


PARTS = (0, 1)
HERE = Path(__file__).resolve().parent


def worker(gate, rank):
    original = world.inputs

    def when_published(part, plan):
        published = capture.ROOT / capture.key(part) / 'complete.json'
        deadline = monotonic() + 900
        while not published.is_file():
            if monotonic() >= deadline:
                raise TimeoutError(f'No real CPU input delivered for {capture.key(part)}')
            sleep(.5)
        return original(part, plan)

    world.inputs = when_published
    world.worker(PARTS, gate, rank)


def launch():
    if capture.admitted() != capture.NODES[0]:
        raise RuntimeError('The pipelined work is assigned to the release node')
    plan = capture.bound_plan()
    smoke = capture.read(capture.ROOT / 'engineering-dsw/complete.json')
    if smoke['status'] != 'accepted' or not smoke['all_raw_logits_and_ranks_exact']:
        raise RuntimeError('The real DSW saved-state acceptance is required')
    gpus = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    cpus = sorted(os.sched_getaffinity(0))
    if len(set(gpus)) != world.CUDA_COUNT or len(cpus) != 48:
        raise RuntimeError('Expected the admitted 16 PPU / 48 host cores allocation')
    placement = capture.ROOT / 'work' / os.environ['COMPUTE_POOL_TASK']
    for name in ('gate', 'logs'):
        (placement / name).mkdir(exist_ok=True, parents=True)
    for part in PARTS:
        (capture.ROOT / 'work' / capture.key(part)).mkdir(exist_ok=True, parents=True)
    common = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  PYTHONDONTWRITEBYTECODE='1', PYTHONFAULTHANDLER='1')
    start = monotonic()
    plan_sha = capture.sha(capture.PLAN / 'complete.json')
    reads = [placement / 'gate' / f'rank{rank:02d}.json' for rank in range(world.CUDA_COUNT)]
    running = {}
    sent = set()
    with ExitStack() as logs:
        def begin(name, cores, command, device=''):
            target = logs.enter_context((placement / 'logs' / f'{name}.log').open('a'))
            args = ['taskset', '-c', ','.join(map(str, cores)), sys.executable, '-Bu', *command]
            running[name] = subprocess.Popen(args, stdout=target, stderr=subprocess.STDOUT,
                                              env=dict(common, CUDA_VISIBLE_DEVICES=device))
            sent.add(name)

        try:
            for rank, gpu in enumerate(gpus):
                begin(f'ppu-{rank:02d}', cpus[2*rank:2*rank+2],
                      [__file__, 'worker', '--gate', str(placement), '--rank', str(rank)], gpu)
            capture_entry = str(capture.SRC / 'edge_proposals/full_support_capture.py')
            for lane, role in enumerate(('fit', 'design')):
                begin(role, cpus[32+lane:33+lane], [capture_entry, 'capture', '--role', role])
            while running:
                for name, child in list(running.items()):
                    status = child.poll()
                    if status is not None:
                        if status:
                            raise RuntimeError(f'Pipeline stage {name} exited {status}: {placement / "logs"}')
                        del running[name]
                if not (placement / 'gate/accepted.json').is_file() and all(p.is_file() for p in reads):
                    world.accept_gate(placement, plan_sha, reads)
                if 'priority-bind' not in sent and (capture.PRIOR / 'complete.json').is_file():
                    begin('priority-bind', cpus[34:35], [str(HERE / 'scale_capture.py'), 'bind'])
                if (capture.ROOT / 'priority-binding.json').is_file():
                    for part in range(8):
                        name = capture.key(part)
                        if name not in sent:
                            begin(name, cpus[36+part:37+part],
                                  [str(HERE / 'scale_capture.py'), 'capture', '--part', str(part)])
                for part in PARTS:
                    name = capture.key(part)
                    count = plan['parts'][name]['count']
                    if (not (capture.ROOT / name / 'teacher-complete.json').exists() and all(
                            p.with_suffix('.json').is_file() for _, _, p in world.shard_paths(part, count))):
                        world.publish(part, plan, placement)
                if running:
                    sleep(.5)
        finally:
            for child in running.values():
                if child.poll() is None:
                    child.terminate()
            for child in running.values():
                child.wait()
    soft = {capture.key(part): world.verify_part(part, plan)['values_sha256'] for part in PARTS}
    capture.write_json(placement / 'complete.json', dict(status='accepted', node=capture.NODES[0],
                       seconds=monotonic()-start, scores=soft,
                       full_A_small_roles={role:capture.sha(capture.PRIORITY_SUPPORT / role / 'captures.json')
                                           for role in ('fit', 'design')},
                       act={capture.key(part):capture.sha(capture.ROOT / capture.key(part) / 'complete.json')
                            for part in range(8)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('launch', 'worker'))
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--rank', type=int)
    args = parser.parse_args()
    if args.mode == 'launch':
        launch()
    else:
        worker(args.gate, args.rank)
