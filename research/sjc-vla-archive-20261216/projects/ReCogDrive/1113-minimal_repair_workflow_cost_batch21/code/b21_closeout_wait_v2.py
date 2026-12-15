"""Promote final CPU accounting/report only after scientific and DSW deployment acceptance."""
from b21_common_v1 import *
import fcntl, subprocess


def main():
    folder = ROOT / 'resources/closeout_wait_v2'
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'watch.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ident = 'b21_full_costs_models_and_report_final_acceptance_v1'
    while True:
        ready = all((ROOT / 'acceptance' / (g + '.json')).exists() for g in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY'])
        ready = ready and (ROOT / 'manifests/FINAL_MODELS.json').exists()
        save(folder / 'LIVE.json', dict(status='WAITING_TWO_FULL_MODELS_AND_OWN_RAW_DEPLOYMENT' if not ready else 'FINAL_ACCOUNTING_READY',
            time=stamp(), pid=os.getpid()), replace=True)
        if ready:
            break
        time.sleep(60)
    task = POOL / 'tasks' / (ident + '.json')
    if not task.exists():
        cmd = ['/mnt/workspace/compute-pool/bin/pool', 'submit', '--id', ident, '--group', GROUP,
            '--gpus', '0', '--cpus', '16', '--mem-gb', '64', '--priority', '25', '--stall-seconds', '1200']
        for row in read(ROOT / 'resources/INDEPENDENT_MODEL_ACCEPTANCE_DAG_V1.json')['rows']:
            cmd += ['--after', row['task']]
        cmd += ['--require-status', str(ROOT / 'manifests/FINAL_MODELS.json') + '=PASS_B21_TWO_OWN_DEPLOYABLE_MODEL_BUNDLES']
        for name in ['b21_closeout_v1.py', 'b21_complete_costs_v1.py', 'b21_cost_ledger_v3.py',
                     'b21_flops_scalar_review_v1.py', 'b21_report_v3.py', 'b21_common_v1.py']:
            cmd += ['--code', str(ROOT / 'code' / name)]
        cmd += ['--', '{python}', '-u', '-B', str(ROOT / 'code/b21_no_fill_cpu_job_v1.py'), '--',
            '{python}', '-u', '-B', str(ROOT / 'code/b21_closeout_v1.py')]
        receipt = json.loads(subprocess.check_output(cmd, text=True))
        save(folder / 'SUBMITTED.json', receipt)
        print('B21_FINAL_COST_AND_REPORT_CPU_TASK_SUBMITTED', ident, flush=True)
    while not (POOL / 'results' / (ident + '.json')).exists():
        save(folder / 'LIVE.json', dict(status='WAITING_FINAL_PUBLIC_CPU_TASK', time=stamp(), pid=os.getpid(), task=ident), replace=True)
        time.sleep(60)
    outcome = read(POOL / 'results' / (ident + '.json'))
    assert outcome['status'] == 'COMPLETE', outcome
    assert read(ROOT / 'acceptance/FINAL_DELIVERY_V1.json')['all_required_work_complete']
    save(folder / 'COMPLETE.json', dict(status='PASS_B21_FINAL_PUBLIC_TASK_AND_REPORT_DELIVERY', time=stamp(), outcome=ref(POOL / 'results' / (ident + '.json'))))
    print('B21_FINAL_ACCEPTANCE_READY_PREPARED_K23_CAN_PROCEED', flush=True)


if __name__ == '__main__':
    main()
