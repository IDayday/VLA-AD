"""Read exact public start/exit receipts; resource time is not utilization."""
from native_common_v1 import *


def value(argv, key, default=None):
    return argv[argv.index(key) + 1] if key in argv else default


def main():
    pool = Path('/mnt/workspace/compute-pool/pools/main')
    expected = ['S219', 'S220', 'S221', 'S222', 'S223', 'S224', 'S221_S10', 'S222_H25']
    for exp in expected:
        assert read(ROOT / f'acceptance/{exp}_FULL_ACCEPTANCE_V1.json')['status'] == 'PASS_NATIVE_UPDATED_MODEL_FULL_TRAIN_TUNE_TEST'
    rows = []
    for path in sorted((ROOT / 'resources/submitted').glob('*.json')):
        task = read(path)
        ident = task['id']
        exit_path = pool / 'results' / (ident + '.json')
        start_path = pool / 'claims' / ident / 'STARTED.json'
        if not exit_path.exists() or not start_path.exists():
            continue
        exited, started = read(exit_path), read(start_path)
        assert exited['task'] == ident and started['task'] == ident
        seconds = (datetime.datetime.fromisoformat(exited['time']) - datetime.datetime.fromisoformat(started['time'])).total_seconds()
        assert seconds >= 0
        argv = task['argv']
        exp = value(argv, '--experiment')
        trainer = any(str(x).endswith(('native_train_v4.py', 'native_train_v5.py')) for x in argv)
        evaluator = any(str(x).endswith('native_evaluate_v4.py') for x in argv)
        if trainer and value(argv, '--scope', '').startswith('formal') and exited['status'] == 'COMPLETE':
            category = 'formal_parameter_updates'
        elif evaluator and exp in expected and exited['status'] == 'COMPLETE' and value(argv, '--scope', 'formal') == 'formal' and value(argv, '--case-limit', '0') == '0':
            category = 'full_policy_evaluation'
        elif exited['status'] != 'COMPLETE':
            category = 'engineering_failed_attempt'
        else:
            category = 'preparation_gate_or_management'
        resources = task['resources']
        rows.append(dict(task=ident, experiment=exp, category=category,
            status=exited['status'], node=exited.get('node'), seconds=seconds,
            allocated_gpus=resources['gpus'], allocated_cpus=resources['cpus'],
            allocated_GPU_hours=seconds * resources['gpus'] / 3600,
            reserved_CPU_hours=seconds * resources['cpus'] / 3600,
            source_task=ref(path), started=ref(start_path), process_exit=ref(exit_path)))
    totals = {}
    for row in rows:
        d = totals.setdefault(row['category'], dict(tasks=0, GPU_hours=0., CPU_hours=0.))
        d['tasks'] += 1
        d['GPU_hours'] += row['allocated_GPU_hours']
        d['CPU_hours'] += row['reserved_CPU_hours']
    save(ROOT / 'analysis/NATIVE_PUBLIC_RESOURCE_COST_V1.json', dict(
        status='PASS_NATIVE_PUBLIC_TASK_RESOURCE_TIME_LEDGER', rows=rows, totals=totals,
        resource_reservation_time_not_measured_compute_utilization=True,
        wall_clock_spans_overlap_and_must_not_be_summed_as_completion_latency=True,
        includes_all_recorded_native_attempts_not_only_selected_epoch=True,
        excludes_DSW_debug_and_reused_historical_asset_construction=True,
        no_claim_of_equal_total_budget_with_representation_repair=True))
    print('NATIVE_PUBLIC_RESOURCE_COST_LEDGER_ACCEPTED', len(rows), flush=True)


if __name__ == '__main__':
    main()
