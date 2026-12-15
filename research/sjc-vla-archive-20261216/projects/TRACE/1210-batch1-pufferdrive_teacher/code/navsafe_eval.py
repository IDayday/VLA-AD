"""Run and audit a NavSafe policy on the team dataset."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
REPO = TASK / 'vendor/NavSafe-infty'
TEAM = Path('/mnt/data/alpasim/0.197.0-ppu22')
DATA = Path('/mnt/data/NavSafe')
PYTHON = TEAM / 'public/envs/alpasim-common/bin/python'
CPU_LIBS = PYTHON.parents[1] / 'lib/python3.12/site-packages/torch/lib'
RECIPES = REPO / 'navsafe/benchmark/recipes/benchmark'
COMMIT = 'd282f972fb9f85f13e945fdbefe340f68507104c'
EDGE = 'alpamayo2_edge'
EDGE_WEIGHTS = Path('/mnt/LLM_weight/nvidia/Alpamayo2-Edge')
EDGE_PYTHON = TEAM / 'public/envs/alpamayo-drivers-ppu22/bin/python'
EDGE_SOURCE = TEAM / 'public/tools/alpamayo2-edge/src'


def write_json(path, value):
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def evaluator_env(root, port, device, args):
    return dict(os.environ, NAVSAFE_DATA_ROOT=str(DATA), NAVSAFE_REPO=str(REPO),
                NAVSAFE_PYTHON=str(PYTHON), NAVSAFE_RENDERER='existing', NUREC_GRPC_HOST='127.0.0.1',
                NUREC_GRPC_PORT=str(port), NAVSAFE_RENDERER_WAIT_TRIES='10', NAVSAFE_GPU='',
                NAVSAFE_CONTROLLER='lqr', NAVSAFE_EXECUTION_MODE='controller', NAVSAFE_REPLAN_RATE='5',
                NAVSAFE_EVAL_FRAMES=str(args.frames), NAVSAFE_ROUTE_TIME_LIMIT_S='120',
                NAVSAFE_ENABLE_VIS='0', NAVSAFE_EVAL_OMIT_UNUSED_RGB=str(int(args.model != EDGE)),
                NAVSAFE_KEEP_ARTIFACTS='1',
                NAVSAFE_TEAM_NUREC_2610='1',
                NAVSAFE_LOG_LEVEL='WARNING', NAVSAFE_NUREC_CACHE_SIZE='2', PYTHONNOUSERSITE='1',
                PYTHONPATH=os.pathsep.join(map(str, (REPO, TASK / 'vendor/navsafe-dependencies',
                                                    TASK / 'vendor/dependencies', TASK / 'code'))),
                LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(CPU_LIBS), os.environ.get('LD_LIBRARY_PATH', '')])),
                PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_MAX_THREADS='1',
                MPLCONFIGDIR=str(root), XDG_CACHE_HOME=str(root), TMPDIR=str(root), CUDA_VISIBLE_DEVICES=device)


def wait_renderer(renderer, port):
    for _ in range(300):
        if renderer.poll() is not None:
            raise RuntimeError(f'NuRec exited with code {renderer.returncode}')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.5):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f'NuRec did not open {port}')


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def wait_edge(process, ready):
    for _ in range(600):
        if process.poll() is not None:
            raise RuntimeError(f'Edge worker exited with code {process.returncode}')
        if ready.is_file():
            return
        time.sleep(1)
    raise TimeoutError('Edge worker never became ready')


def interrupt(signum, frame):
    raise KeyboardInterrupt


def lane(index, device, tokens, args, cores):
    directory = args.output / f'lane-{index:02d}'
    directory.mkdir(parents=True)
    cache = directory / 'cache'
    cache.mkdir()
    assets = directory / 'usdz'
    assets.mkdir()
    for token in tokens:
        scene = DATA / 'full_test' / token
        manifest = json.loads((scene / 'manifest.json').read_text())
        for item in manifest['subclips']:
            source = scene / item['usdz']
            if not source.is_file():
                raise FileNotFoundError(source)
            target = assets / source.name
            if not target.exists():
                target.symlink_to(source)
    port = args.port_base + index
    env = evaluator_env(cache, port, device, args)
    # Keep rendering and inference on their native PPU interpreters.
    render_env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, ALPASIM_WORK_DIR=str(cache),
                      ALPASIM_NATIVE_CACHE_DIR=str(cache), PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1')
    cpus = ','.join(map(str, cores))
    command = ['taskset', '-c', cpus, str(TEAM / 'bin/nurec-ppu'), 'serve-grpc', '--host=127.0.0.1',
               f'--port={port}', f'--artifact-glob={assets}/*.usdz', '--enable-editing-actors',
               '--renderer=gsplat', '--cache-size=2', '--max-workers=1', '--max-backends-per-scene=1',
               f'--download-cache-dir={cache / "nurec-scenes"}']
    with (directory / 'renderer.log').open('x') as log:
        renderer = subprocess.Popen(command, env=render_env, stdout=log, stderr=subprocess.STDOUT)
        edge = None
        try:
            if args.model == EDGE:
                address = 'trace-navsafe-edge-' + uuid.uuid4().hex
                ready = directory / 'edge.ready'
                worker_env = dict(
                    render_env, PYTHONPATH=str(EDGE_SOURCE), HF_HOME=str(cache / 'hf'),
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                    PYTHONDONTWRITEBYTECODE='1', XDG_CACHE_HOME=str(cache), TMPDIR=str(cache),
                    CUDA_CACHE_PATH=str(cache / 'ppu-cuda-sdk22'),
                )
                with (directory / 'edge.log').open('x') as edge_log:
                    edge = subprocess.Popen(
                        ['taskset', '-c', cpus, str(EDGE_PYTHON), '-B', str(TASK / 'code/navsafe_edge_worker.py'),
                         args.checkpoint, address, str(ready)],
                        env=worker_env, stdout=edge_log, stderr=subprocess.STDOUT)
                env.update(NUREC_GRPC_CAM_RIG='navsim', TRACE_EDGE_SOCKET=address,
                           TRACE_EDGE_CHECKPOINT=args.checkpoint, TRACE_EDGE_SEED=str(args.seed))
            wait_renderer(renderer, port)
            if edge is not None:
                wait_edge(edge, ready)
            for token in tokens:
                destination = args.output / 'scenarios' / token
                proc = ['taskset', '-c', cpus, '/bin/bash', str(REPO / 'navsafe/benchmark/eval/run_bundle_eval.sh'),
                        token, 'policy', args.model, args.checkpoint, '--eval-seed', str(args.seed),
                        '--recipe-dir', str(RECIPES), '--sim-dt', '0.1']
                start = time.monotonic()
                try:
                    with (directory / f'{token}.wrapper.log').open('x') as episode_log:
                        finished = subprocess.run(proc, env=dict(env, NAVSAFE_OUT=str(destination)),
                                                  stdout=episode_log, stderr=subprocess.STDOUT,
                                                  timeout=args.episode_timeout)
                    status = finished.returncode
                except subprocess.TimeoutExpired:
                    status = 124
                metric_path = next(destination.rglob('navsafe_metrics.json'), None)
                result = json.loads(metric_path.read_text()) if metric_path else {}
                if result.get('termination', {}).get('reason') == 'infra_failure':
                    status = status or 1
                row = {'token': token, 'seed': args.seed, 'exit_code': status, 'seconds': time.monotonic() - start,
                       'metrics': str(metric_path) if metric_path else None,
                       'status': result.get('status', 'no_result') if status == 0 else 'failed'}
                write_json(args.output / 'receipts' / f'{token}.json', row)
                print(json.dumps(row), flush=True)
        finally:
            if edge is not None:
                stop(edge)
            stop(renderer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--token', action='append', help='Named scenes for smoke. Omit for all 280 scenes.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--frames', type=int, default=1200)
    parser.add_argument('--port-base', type=int, required=True)
    parser.add_argument('--model', choices=['pdm_closed', EDGE], default='pdm_closed')
    parser.add_argument('--episode-timeout', type=int)
    args = parser.parse_args()
    args.checkpoint = str(EDGE_WEIGHTS) if args.model == EDGE else 'none'
    if args.episode_timeout is None:
        args.episode_timeout = 3600 if args.model == EDGE else 900
    assert subprocess.check_output(['git', '-C', REPO, 'rev-parse', 'HEAD'], text=True).strip() == COMMIT
    inventory = sorted(p.name for p in (DATA / 'full_test').iterdir() if p.is_dir())
    if len(inventory) != 280:
        raise ValueError(f'Expected all 280 shared NavSafe scenes, got {len(inventory)}')
    tokens = args.token or inventory
    if len(set(tokens)) != len(tokens) or any(token not in inventory for token in tokens):
        raise ValueError('Requested tokens must be unique and present in the benchmark')
    node = os.getenv('COMPUTE_POOL_NODE')
    if node and node != 'dlc1eyurd7t0qa1g-master-0':
        raise RuntimeError(f'Unassigned TRACE node: {node}')
    devices = os.getenv('CUDA_VISIBLE_DEVICES', '0').split(',')[:len(tokens)]
    if node and args.model == EDGE and len(devices) != 16:
        raise ValueError(f'Expected 16 PPU devices on the assigned node, got {devices}')
    cpus = sorted(os.sched_getaffinity(0))
    if not devices or '' in devices or len(cpus) < len(devices):
        raise ValueError('Require an assigned rendering device and sufficient CPUs for every lane')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    (args.output / 'receipts').mkdir()
    write_json(args.output / 'PLAN.json', {'scenes': tokens, 'seed': args.seed, 'frames': args.frames, 'commit': COMMIT,
                                         'node': socket.gethostname(), 'devices': devices,
                                         'renderer': 'team-ppu-nurec-26.10', 'omit_unused_rgb': args.model != EDGE,
                                         'model': args.model, 'checkpoint': args.checkpoint})
    signal.signal(signal.SIGTERM, interrupt)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        executions = [pool.submit(lane, i, device, tokens[i::len(devices)], args, cpus[i::len(devices)])
                      for i, device in enumerate(devices)]
        if node:
            import sys

            sys.path.insert(0, str(TASK.parents[1] / 'compute-pool'))
            from poollib.monitor import progress

            while True:
                progress(len(list((args.output / 'receipts').glob('*.json'))), len(tokens), 'navsafe_episodes')
                if all(task.done() for task in executions):
                    break
                time.sleep(8)
        for task in executions:
            task.result()
    receipts = [json.loads(path.read_text()) for path in (args.output / 'receipts').glob('*.json')]
    if {row['token'] for row in receipts} != set(tokens):
        raise RuntimeError('NavSafe outputs do not cover the requested scene list')
    scored = sum(row['status'] == 'scored' for row in receipts)
    excluded = sum(row['status'] == 'excluded' for row in receipts)
    print(f'Scored {scored}/{len(tokens)} with {excluded} evaluator exclusions', flush=True)
    return int(scored + excluded != len(tokens))


if __name__ == '__main__':
    raise SystemExit(main())
