"""Validate, submit and monitor the eight application-owned NavSafe evaluations."""

import argparse
from collections import Counter
from contextlib import suppress
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
RECORDS = ROOT / 'records'
BATCH = PROJECT / '1214-batch2-edge-navsim-drivor'
LAB = PROJECT / '1214-navsafe-official-eval-optimization'
TEAM_EVIDENCE = LAB / 'records/generic'
EXTERNAL = LAB / 'external'
DRIVER = EXTERNAL / 'driver.py'
MODELS = ('g2v2', 'g5-inertial', 'edge', 'g1', 'g2', 'g5', 'g2v2-inertial', 'ncoc-e7')
NS = Path('/mnt/data/NavSafe/eval-3ff667e-ppu22-generic')
MODEL_PY = Path('/mnt/data/alpasim/0.197.0-ppu22/public/envs/alpamayo-drivers-ppu22/bin/python')
FACILITY = PROJECT.parent / 'compute-pool'
sys.path.insert(0, str(FACILITY))
from poollib.common import Pool, age, atomic, read, sha, stamp
from poollib.monitor import progress, snapshot
from poollib.queue import submit, verify_code


POOL = Pool(FACILITY / 'pools/main')
POOL_PATH = POOL.path
CAMPAIGN = 'edge1214-navsafe-generic8'
SEED = 20261122
SCENES = sorted(p.name for p in (NS / 'data/full_test').iterdir() if p.is_dir())
PREVIOUS_SMOKES = {
    'g2v2': TEAM_EVIDENCE / 'node-verified.json',
    'g5-inertial': TEAM_EVIDENCE / 'g5-memory-verified.json',
    'edge': TEAM_EVIDENCE / 'edge-one-verified.json',
}
LEDGER = RECORDS / 'submission.json'
assert len(SCENES) == 280


def config_path(model):
    return RECORDS / 'configs' / f'{model}.json'


def prepare():
    (RECORDS / 'configs').mkdir(parents=True, exist_ok=True)
    e7 = PROJECT / '1210-edge-navsim-llm-only/stage7/extension/formal/train/checkpoint-11095'
    proof = read(e7.parent / 'epoch-07.json')
    assert (proof['status'], proof['epoch'], proof['step'], proof['checkpoint']) == ('PASS', 7, 11095, str(e7))
    for name in ('config.json', 'model.safetensors', 'tokenizer.json'):
        assert (e7 / name).stat().st_size == proof['files'][name]
    best = read(BATCH / 'records/inertial-best.json')['groups']
    published = read(TEAM_EVIDENCE / 'published.json')
    assert published['status'] == 'PASS' and published['location'] == str(NS)
    for model in MODELS:
        src = dict(group='edge', checkpoint=str(e7)) if model == 'ncoc-e7' else read(EXTERNAL / 'configs' / f'{model}.json')
        if model not in ('edge', 'ncoc-e7'):
            group = src['group']
            select = best[group] if src['inertial'] else read(BATCH / 'records' / f'benchmark-selected-{group}.json')
            checkpoint = Path(src['checkpoint'])
            assert str(checkpoint) == select['checkpoint'] and Path(src['backbone']) == e7
            accepted = read(checkpoint / 'accepted.json')
            assert (accepted['group'], accepted['epoch'], accepted['state_sha256']) == (
                group, select['epoch'], select['checkpoint_sha256'])
        if config_path(model).exists():
            assert read(config_path(model)) == src, model
        else:
            atomic(config_path(model), src)
        if model in PREVIOUS_SMOKES:
            previous = PREVIOUS_SMOKES[model]
            assert read(previous)['status'] == 'PASS'
            atomic(gate(model), dict(status='PASS', model=model, previous=str(previous), driver_sha=sha(DRIVER),
                                     config_sha=sha(config_path(model))))


def gate(model):
    return RECORDS / 'smoke' / f'{model}.json'


def layout(model):
    return '2/2/1' if model in ('edge', 'ncoc-e7') else '4/4/1'


def verify_run(model, out, smoke=False):
    result = read(out / 'result.json')
    cfg = result['config']
    assert (result['status'], cfg['seed'], cfg['mode'], cfg['harmonizer']) == ('COMPLETE', SEED, 'fast', True)
    assert cfg['driver']['sha256'] == sha(DRIVER) and cfg['driver']['config_sha256'] == sha(config_path(model))
    tokens = {row['token'] for row in result['rows']}
    assert tokens == set(cfg['starts']) and len(tokens) == result['starts'] == len(result['rows'])
    assert result['harmonized'] == sum(row['images'] for row in result['rows']) > 0
    if smoke:
        assert cfg['frames'] == 19 and len(tokens) == (2 if model.endswith('-inertial') else 1)
        if model.endswith('-inertial'):
            for token in tokens:
                import json
                calls = [json.loads(line) for line in (out / 'scenarios' / token / 'calls.jsonl').read_text().splitlines()]
                assert calls and calls[0]['info']['adjacent'] is False
                assert any(row['info']['adjacent'] for row in calls[1:])
    else:
        assert cfg['frames'] == 1200 and tokens == set(SCENES) and result['summary']['scored'] == 280
        assert len(cfg['devices']) == 16 and [cfg[k] for k in ('lanes', 'renderers', 'drivers')] == list(map(int, layout(model).split('/')))
    return result


def run(model, out, smoke=False):
    config = config_path(model)
    job = f'{CAMPAIGN}-{model}'
    if not smoke:
        proof = read(gate(model))
        assert (proof['status'], proof['driver_sha'], proof['config_sha']) == ('PASS', sha(DRIVER), sha(config))
        owner = read(Path(os.environ['COMPUTE_POOL_RUN_DIR']) / 'OWNER.json')
        assert owner['node'] == socket.gethostname() and os.environ['COMPUTE_POOL_TASK'] == job
        assert owner['node'] in read(BATCH / 'records/admission.json')['navtest_allowed_nodes']
        assert len(owner['allocation']['devices']) == 16
    target = out / 'evaluation'
    out.mkdir(parents=True)
    command = [NS / 'fast/run', '--driver', DRIVER, '--driver-python', MODEL_PY, '--driver-config', config,
               '--seed', str(SEED), '--output', target, '--layout', layout(model)]
    if smoke:
        scenes = ['03b66343e1ac5d68', '00185dab0ba153b9'] if model.endswith('-inertial') else ['03b66343e1ac5d68']
        (out / 'scenes.txt').write_text('\n'.join(scenes) + '\n')
        command.extend(('--list', out / 'scenes.txt', '--frames', '19', '--audit',
                        '--compile-cache', ROOT / 'work/smoke-compile'))
    limit = len(scenes) if smoke else len(SCENES)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    with (out / 'launch.log').open('xb') as log:
        with subprocess.Popen(command, cwd=out, stdout=log, stderr=subprocess.STDOUT) as child:
            try:
                while child.poll() is None:
                    if not smoke:
                        progress(len(list((target / 'receipts').glob('*.json'))), limit, 'NavSafe generic full suite')
                    with suppress(subprocess.TimeoutExpired):
                        child.wait(timeout=12)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
            if child.returncode:
                raise RuntimeError(f'NavSafe launcher exited {child.returncode}. See {out / "launch.log"}')
    result = verify_run(model, target, smoke)
    receipt = dict(status='PASS', model=model, seed=SEED, driver_sha=sha(DRIVER), config_sha=sha(config),
                   output=str(target), summary=result['summary'], seconds=result['total_s'])
    atomic(out / 'accepted.json', receipt)
    if smoke:
        atomic(gate(model), receipt)
    else:
        progress(limit, limit, 'NavSafe generic full suite')
    print(receipt, flush=True)


def enqueue():
    if LEDGER.exists():
        raise SystemExit(f'Already submitted. See {LEDGER}')
    approved = read(BATCH / 'records/admission.json')
    nodes = []
    for node in approved['navtest_allowed_nodes']:
        info = read(POOL_PATH / 'nodes' / node / 'LIVE.json')
        binding = read(POOL_PATH / 'bindings' / f'{node}.json')
        if binding['status'] == 'BOUND' and info['instance_id'] == binding['instance_id'] and age(info['time']) < 120:
            nodes.append(node)
    assert nodes and read(POOL_PATH / 'CONTROL.json')['status'] == 'RUNNING'
    pending = [p for p in (POOL_PATH/'tasks').glob('*.json') if not (POOL_PATH/'claims'/p.stem).exists()
               and not any((POOL_PATH/d/p.name).exists() for d in ('results', 'invalid'))]
    priority = min(-1300, min((read(p)['priority'] for p in pending), default=0) - 1)
    checker_files = sorted((NS / 'runtime/navsafe').rglob('*.py'))
    shared = [Path(__file__), DRIVER, NS/'fast/run', NS/'manifests/upstream.json', NS/'manifests/revisions.json',
              *sorted((NS/'runtime').glob('*.py')), NS/'runtime/render', *checker_files,
              *sorted((EXTERNAL/'policies').rglob('*.py')), EXTERNAL/'policies/edge.zip']
    jobs = {}
    for model in MODELS:
        ident = f'{CAMPAIGN}-{model}'
        output = ROOT/'runs'/model
        assert not output.exists()
        config = read(config_path(model))
        checkpoint = Path(config['checkpoint'])
        mandatory = [approved['navtest_placement_marker'], str(NS/'data/full_test'),
                     str(NS/'harmonizer/harmonizer_nontemporal.pt'), str(MODEL_PY), str(Path(config.get('backbone', config['checkpoint']))/'config.json')]
        mandatory.append(str(checkpoint / ('state.pt' if config['group'] != 'edge' else
                                           'model.safetensors' if model == 'ncoc-e7' else 'model.safetensors.index.json')))
        filename = POOL_PATH/'tasks'/f'{ident}.json'
        if not filename.exists():
            submit(POOL, ['/usr/local/bin/python3', '-Bu', str(Path(__file__)), 'run', model, '--out', str(output)],
                   160, 1250, 16, ident, CAMPAIGN, priority, cwd=str(ROOT), required_paths=mandatory,
                   code_files=list(map(str, [*shared, config_path(model)])), labels={'mode': 'production'},
                   requires_status=[dict(path=str(gate(model)), status='PASS')], exclusive=True,
                   stall_seconds=5400, timeout_seconds=6*3600, allow_idle_fill=False)
        task=read(filename)
        verify_code(POOL, task)
        jobs[model] = dict(id=ident, output=str(output), gate=str(gate(model)), priority=task['priority'], layout=layout(model))
    atomic(LEDGER, dict(status='SUBMITTED', time=stamp(), seed=SEED, nodes=nodes, jobs=jobs))
    print({model: (r['id'], gate(model).exists(), r['priority']) for model, r in jobs.items()}, flush=True)


def watch(once=False):
    jobs = read(LEDGER)['jobs']
    while True:
        view = snapshot(POOL, CAMPAIGN, heartbeat_seconds=180)
        found = {t['id']: t for t in view['tasks']}
        ids = {v['id'] for v in jobs.values()}
        nodes = {found[i].get('node') for i in ids & found.keys()}
        alerts = [a for a in view['alerts'] if a['subject'] in ids | nodes
                  and a['code'] != 'LIFETIME_UTILIZATION_UNHEALTHY']
        results = {}
        for model, job in jobs.items():
            item = dict(found.get(job['id'], {'status': 'MISSING'}))
            results[model] = item
            if item['status'] == 'MISSING':
                alerts.append(dict(code='MISSING_NAVSAFE_TASK', subject=job['id']))
            if item['status'] != 'COMPLETE':
                continue
            receipt = Path(job['output']) / 'accepted.json'
            try:
                r = read(receipt)
                assert (r['status'], r['seed'], r['model'], r['summary']['scored']) == ('PASS', SEED, model, 280)
                item['accepted'] = str(receipt)
            except (OSError, KeyError, ValueError, AssertionError) as error:
                alerts.append(dict(code='INVALID_NAVSAFE_RECEIPT', subject=job['id'], error=repr(error)))
        done = all(x.get('accepted') for x in results.values())
        status = dict(time=view['time'], alerts=alerts, complete=done, results=results)
        atomic(RECORDS/'watch.json', status)
        if once or done or alerts:
            print(Counter(x['status'] for x in results.values()), alerts, flush=True)
            return 2 if alerts else 0
        time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'submit', 'smoke', 'run', 'watch'))
    parser.add_argument('model', nargs='?', choices=MODELS)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'submit':
        enqueue()
    elif args.action == 'watch':
        sys.exit(watch(args.once))
    else:
        run(args.model, args.out, args.action == 'smoke')
