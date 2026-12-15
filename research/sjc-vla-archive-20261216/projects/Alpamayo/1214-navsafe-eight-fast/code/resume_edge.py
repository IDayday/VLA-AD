"""Run only unfinished Edge scenes and publish a single official 280-scene score."""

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

from campaign import (
    BATCH, CAMPAIGN, DRIVER, EXTERNAL, LEDGER, MODEL_PY, NS, POOL, POOL_PATH,
    RECORDS, ROOT, SCENES, SEED, age, atomic, config_path, gate, progress,
    read, sha, stamp, submit, verify_code,
)


IDENT = CAMPAIGN + '-edge-resume-441'
OUTPUT = ROOT / 'runs/edge-resume-441'
MANIFEST = RECORDS / 'edge-resume-manifest.json'
HANDOFF = RECORDS / 'edge-resume-submission.json'
LAYOUT = '4/4/1'


def saved_scenes():
    saved = read(MANIFEST)
    old = saved['config']
    done = set(saved['completed'])
    assert saved['status'] == 'PAUSED' and len(done) == 128
    remaining = saved['remaining']
    assert remaining == [token for token in SCENES if token not in done] and len(remaining) == 152
    assert Path(saved['remaining_list']).read_text().splitlines() == remaining
    assert old == read(Path(saved['source']) / 'run.json') and old['starts'] == SCENES
    assert (old['mode'], old['seed'], old['frames'], old['harmonizer']) == ('fast', SEED, 1200, True)
    assert [old[key] for key in ('lanes', 'renderers', 'drivers')] == [2, 2, 1]
    assert old['driver']['sha256'] == sha(DRIVER)
    assert old['driver']['config_sha256'] == sha(config_path('edge'))
    return saved


def enqueue():
    saved = saved_scenes()
    admitted = read(BATCH / 'records/admission.json')
    allowed = admitted['navtest_allowed_nodes']
    assert read(POOL_PATH / 'CONTROL.json')['status'] == 'RUNNING'
    assert any(age(read(POOL_PATH / 'nodes' / node / 'LIVE.json')['time']) < 120
               and read(POOL_PATH / 'bindings' / f'{node}.json')['status'] == 'BOUND'
               for node in allowed)
    pending = [p for p in (POOL_PATH / 'tasks').glob('*.json')
               if not (POOL_PATH / 'claims' / p.stem).exists()
               and not any((POOL_PATH / d / p.name).exists() for d in ('results', 'invalid'))]
    priority = min(-1300, min((read(p)['priority'] for p in pending), default=0) - 1)
    config = config_path('edge')
    checkpoint = Path(read(config)['checkpoint'])
    task_path = POOL_PATH / 'tasks' / f'{IDENT}.json'
    if not task_path.exists():
        assert not OUTPUT.exists()
        code = [Path(__file__), ROOT / 'code/campaign.py', config, MANIFEST,
                Path(saved['remaining_list']), DRIVER, NS / 'fast/run',
                NS / 'manifests/upstream.json', NS / 'manifests/revisions.json',
                *sorted((NS / 'runtime').glob('*.py')), NS / 'runtime/render',
                *sorted((NS / 'runtime/navsafe').rglob('*.py')),
                *sorted((EXTERNAL / 'policies').rglob('*.py')), EXTERNAL / 'policies/edge.zip']
        required = [admitted['navtest_placement_marker'], NS / 'data/full_test',
                    NS / 'harmonizer/harmonizer_nontemporal.pt', MODEL_PY,
                    checkpoint / 'config.json', checkpoint / 'model.safetensors.index.json']
        submit(POOL, ['/usr/local/bin/python3', '-Bu', str(Path(__file__)), 'run'],
               160, 1250, 16, IDENT, CAMPAIGN, priority, cwd=str(ROOT),
               required_paths=list(map(str, required)), code_files=list(map(str, code)),
               labels={'mode': 'production'}, requires_status=[dict(path=str(gate('edge')), status='PASS')],
               exclusive=True, stall_seconds=5400, timeout_seconds=6*3600, allow_idle_fill=False)
    task = read(task_path)
    verify_code(POOL, task)
    atomic(HANDOFF, dict(id=IDENT, original=read(LEDGER)['jobs']['edge']['id'],
                         output=str(OUTPUT), layout=LAYOUT, seed=SEED, priority=task['priority'],
                         saved=len(saved['completed']), remaining=len(saved['remaining']), time=stamp()))
    print(read(HANDOFF), flush=True)


def observed_throughput(rows, ready):
    finished = sorted(rows, key=lambda row: row['returned'])
    # Both node-wide queues can keep all lanes assigned across this range.
    mid = finished[20:80]
    early = finished[19]['returned']
    middle = finished[79]['returned'] - early
    seconds = finished[-1]['returned'] - ready['ready']
    return dict(scenes=len(rows), startup_s=ready['ready'] - ready['start'],
                observed_s=seconds, scenes_per_min=len(rows) * 60 / seconds,
                middle_s=middle, middle_scenes_per_min=len(mid) * 60 / middle,
                middle_model_calls_per_min=sum(row['calls'] for row in mid) * 60 / middle,
                middle_images_per_min=sum(row['images'] for row in mid) * 60 / middle,
                middle_sim_frames_per_min=sum(row['frames']['total'] for row in mid) * 60 / middle,
                last_lease_s=max(row['returned'] for row in rows) - max(row['issued'] for row in rows))


def merge(saved, target):
    old_source = Path(saved['source'])
    fresh = read(target / 'result.json')
    config = fresh['config']
    for field in ('driver', 'mode', 'seed', 'frames', 'harmonizer', 'code', 'data'):
        assert config[field] == saved['config'][field], field
    assert [config[key] for key in ('lanes', 'renderers', 'drivers')] == [4, 4, 1]
    assert len(config['devices']) == 16 and config['starts'] == saved['remaining']
    assert fresh['status'] == 'COMPLETE' and fresh['summary']['scored'] == len(config['starts'])
    assert not (target / 'failed.json').exists()
    new_rows = {row['token']: row for row in fresh['rows']}
    assert set(new_rows) == set(config['starts']) and len(new_rows) == len(fresh['rows'])
    assert fresh['harmonized'] == sum(row['images'] for row in new_rows.values()) > 0

    sys.path.insert(0, str(NS / 'runtime'))
    from navsafe.tools.output_validation import validate_episode

    enhanced = Counter()
    for log in old_source.glob('card-*/render-*.log'):
        with log.open(errors='replace') as stream:
            enhanced.update(line.split()[1] for line in stream if line.startswith('HARMONIZED '))
    old_rows = []
    sources = {}
    for token, entry in saved['completed'].items():
        path = Path(entry['receipt'])
        assert sha(path) == entry['sha256']
        row = read(path)
        assert row['token'] == token and row['status'] == 'scored'
        assert row['images'] == enhanced[token] > 0
        scene = Path(entry['scene'])
        assert scene == old_source / 'scenarios' / token
        assert sha(scene / 'vehicle_states.npy') == row['vehicle']
        assert sha(scene / 'trajectory.npy') == row['trajectory']
        assert validate_episode(scene)['passed'], token
        old_rows.append(row)
        sources[token] = scene
    for token in new_rows:
        assert token not in sources and new_rows[token]['status'] == 'scored'
        sources[token] = target / 'scenarios' / token
    assert set(sources) == set(SCENES)

    output = OUTPUT / 'merged'
    folder = output / 'scenarios'
    folder.mkdir(parents=True, exist_ok=True)
    for token, source in sources.items():
        link = folder / token
        if link.is_symlink():
            assert link.resolve() == source
        else:
            link.symlink_to(source, target_is_directory=True)
    with (output / 'report.log').open('w') as log:
        subprocess.run([sys.executable, '-B', NS / 'runtime/navsafe/tools/report.py', '--run', output],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    report = read(output / 'report.json')
    summary = report['aggregate']
    assert summary['scored'] == summary['cells'] == len(SCENES) and summary['excluded'] == 0
    assert {cell['token'] for cell in report['cells']} == set(SCENES)
    old_perf = observed_throughput(old_rows, read(old_source / 'ready.json'))
    new_perf = observed_throughput(list(new_rows.values()), read(target / 'ready.json'))
    performance = dict(two_lanes=old_perf, four_lanes=new_perf,
                       four_lane_total_s=fresh['total_s'], four_lane_wall_s=fresh['wall_s'])
    atomic(output / 'coverage.json', dict(seed=SEED, sources={k: str(v) for k, v in sources.items()},
                                         paused_manifest=str(MANIFEST), continuation=str(target / 'result.json')))
    atomic(OUTPUT / 'accepted.json', dict(status='PASS', model='edge', seed=SEED,
                                         output=str(output), summary=summary,
                                         seconds=sum(row['observed_s'] + row['startup_s']
                                                     for row in (old_perf, new_perf)),
                                         performance=performance, node=socket.gethostname()))
    print(summary, performance, flush=True)


def run():
    saved = saved_scenes()
    owner = read(Path(os.environ['COMPUTE_POOL_RUN_DIR']) / 'OWNER.json')
    allowed = read(BATCH / 'records/admission.json')['navtest_allowed_nodes']
    assert owner['node'] == socket.gethostname() and owner['node'] in allowed
    assert os.environ['COMPUTE_POOL_TASK'] == IDENT and len(owner['allocation']['devices']) == 16
    target = OUTPUT / 'evaluation'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    command = [NS / 'fast/run', '--driver', DRIVER, '--driver-python', MODEL_PY,
               '--driver-config', config_path('edge'), '--layout', LAYOUT, '--seed', str(SEED),
               '--list', saved['remaining_list'], '--output', target]

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    limit = len(saved['remaining'])
    with (OUTPUT / 'launch.log').open('xb') as log:
        with subprocess.Popen(command, cwd=OUTPUT, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                while process.poll() is None:
                    progress(len(list((target / 'receipts').glob('*.json'))), limit, 'NavSafe Edge scenes remaining')
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=12)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
            if process.returncode:
                raise RuntimeError(f'NavSafe continuation exited {process.returncode}. See {OUTPUT / "launch.log"}')
    merge(saved, target)
    progress(limit, limit, 'NavSafe Edge scenes remaining')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', 'run'))
    if parser.parse_args().action == 'submit':
        enqueue()
    else:
        run()
