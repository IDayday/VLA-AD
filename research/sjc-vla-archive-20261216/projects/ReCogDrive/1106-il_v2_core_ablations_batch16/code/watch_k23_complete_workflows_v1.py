"""B21-dependent promotion, public monitoring and the required raw K2/K3 timing chain."""
from pathlib import Path
import datetime, fcntl, hashlib, json, os, subprocess, sys, time

R = Path(__file__).resolve().parents[1]
OUT = R / 'a5_k2_k3_extension_v1'
P = '/mnt/workspace/compute-pool/bin/pool'


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def save(path, value, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if replace:
        temp = path.with_name(path.name + '.tmp')
        temp.write_text(json.dumps(value, indent=2) + '\n'); os.replace(temp, path)
    else:
        with path.open('x') as f:
            json.dump(value, f, indent=2); f.write('\n')


def submit_raw(K, spec):
    target = OUT / 'resources' / f'K{K}_RAW_TASKS_V1.json'
    if target.exists():
        return
    name = f'A5_K{K}'
    gate = R / f'deployment_amended_v1/{name}/card00/DSW/{name}/COMPLETE.json'
    assert read(gate)['status'] == 'PASS_B13_RAW_DEPLOYMENT_DSW'
    prefix = f'b16_a5_k{K}_raw'
    tasks = []
    codes = [R / 'code' / filename for filename in ['deployment_amended_v1.py',
        'deployment_internal_runtime_v1.py', 'deployment_nav2_runtime_v1.py', 'native_nav2_common_v1.py']]
    for scope, parents in [('REAL16', []), ('formal', [prefix + '_actual16_v1'])]:
        ident = prefix + ('_actual16_v1' if scope == 'REAL16' else '_formal_v1')
        cmd = [P, 'submit', '--id', ident, '--group', 'b16_a5_k2_k3_v1', '--gpus', '16',
            '--cpus', '128', '--mem-gb', '256', '--priority', '90', '--stall-seconds', '1800',
            '--require-status', str(gate) + '=PASS_B13_RAW_DEPLOYMENT_DSW']
        for parent in parents:
            cmd += ['--after', parent]
        for code in codes:
            cmd += ['--code', str(code)]
        cmd += ['--', '{python}', '-u', '-B', str(R / 'code/deployment_amended_v1.py'),
            'launch', '--spec', str(spec), '--scope', scope]
        tasks.append(json.loads(subprocess.check_output(cmd, text=True)))
    cmd = [P, 'submit', '--id', prefix + '_accept_v1', '--group', 'b16_a5_k2_k3_v1',
        '--gpus', '0', '--cpus', '16', '--mem-gb', '96', '--priority', '90',
        '--after', prefix + '_formal_v1', '--code', str(R / 'code/deployment_amended_v1.py'),
        '--', '{python}', '-u', '-B', str(R / 'code/deployment_amended_v1.py'), 'audit', '--spec', str(spec)]
    tasks.append(json.loads(subprocess.check_output(cmd, text=True)))
    save(target, dict(status='SUBMITTED_REQUIRED_RAW_K23_PERFORMANCE', K=K, tasks=tasks,
        models_not_chosen_for_fastest_weight=True, same_128_predeclared_images_as_main=True,
        replicas=16, primary_card=0, warmup=32, repeats=5, priority=90))


def promote_performance(model):
    K = model['K']; cfg = read(model['config']['path']); name = f'A5_K{K}'
    accepted = R / 'accepted' / (cfg['name'] + '.json')
    if not accepted.exists():
        return False
    assert read(accepted)['status'] == 'PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
    spec = R / 'resources/raw_performance_specs' / (name + '.json')
    if not spec.exists():
        save(spec, dict(name=name, config=model['config'], fixed_delta=True,
            selection='seed27 and complete TUNE selected epoch, exactly the matched K curve model'))
    folder = R / 'deployment_amended_v1' / name
    gate = folder / f'card00/DSW/{name}/COMPLETE.json'
    if not gate.exists():
        lockpath = R / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
        lockpath.parent.mkdir(parents=True, exist_ok=True)
        gpu_lock = lockpath.open('a+')
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        try:
            logpath = OUT / 'logs' / (name + '_raw_DSW.log')
            logpath.parent.mkdir(parents=True, exist_ok=True)
            with logpath.open('x') as log:
                base = [sys.executable, '-u', '-B', str(R / 'code/deployment_amended_v1.py')]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1')
                if not (folder / 'PROTOCOL.json').exists():
                    subprocess.run(base + ['prepare', '--spec', str(spec)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(base + ['worker', '--spec', str(spec), '--scope', 'DSW', '--card', '0'],
                    env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            fcntl.flock(gpu_lock, fcntl.LOCK_UN); gpu_lock.close()
    submit_raw(K, spec)
    return True


def main():
    folder = OUT / 'resources/watch_v1'
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'watch.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    final21 = R.parent / '1113-minimal_repair_workflow_cost_batch21/acceptance/FINAL_DELIVERY_V1.json'
    while not final21.exists():
        save(folder / 'LIVE.json', dict(status='WAITING_B21_FINAL_ACCEPTANCE_NO_FORMAL_K23_SUBMITTED',
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=os.getpid()), replace=True)
        time.sleep(60)
    assert read(final21).get('all_required_work_complete') is True
    graph = OUT / 'resources/TASK_GRAPH_V1.json'
    if not graph.exists():
        subprocess.run([sys.executable, '-u', '-B', str(R / 'code/dispatch_k23_v1.py'), 'submit'], check=True)
    sys.path.insert(0, '/mnt/workspace/compute-pool')
    from poollib.common import Pool
    from poollib.monitor import snapshot
    pool = Pool(Path('/mnt/workspace/compute-pool/pools/main'))
    previous = None
    while True:
        state = snapshot(pool, 'b16_a5_k2_k3_v1', heartbeat_seconds=120)
        models = read(graph)['models']
        for model in models:
            promote_performance(model)
        alerts = state['alerts']
        rows = [dict(id=t['id'], status=t['status']) for t in state['tasks']]
        signature = json.dumps(dict(tasks=rows, alerts=alerts), sort_keys=True)
        if signature != previous:
            print(json.dumps(dict(event='K23_PUBLIC_TASK_STAGE', time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                tasks=rows, alerts=alerts)), flush=True)
            previous = signature
        done = all((R / f'deployment_amended_v1/A5_K{m["K"]}/ACCEPTANCE.json').exists() and
                   (R / 'accepted' / (read(m['config']['path'])['name'] + '.json')).exists() for m in models)
        save(folder / 'LIVE.json', dict(status='RESULTS_READY_REPORT_ACCEPTANCE_STILL_REQUIRED' if done else 'RUNNING_K23_FULL_WORKFLOWS',
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=os.getpid(), tasks=rows, alerts=alerts), replace=True)
        if done:
            save(OUT / 'resources/RESULTS_READY_V1.json', dict(status='PASS_K23_MODELS_ORACLES_AND_RAW_PERFORMANCE_READY',
                time=datetime.datetime.now(datetime.timezone.utc).isoformat(), graph=ref(graph),
                final_report_and_aggregate_acceptance_not_yet_complete=True))
            print('K23_COMPLETE_RESULTS_READY_NEED_REPORT_MERGE', flush=True)
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
