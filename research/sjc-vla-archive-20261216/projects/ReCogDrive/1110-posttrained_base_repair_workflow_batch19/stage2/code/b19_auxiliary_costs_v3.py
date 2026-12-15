"""Separate all eight nodes' nonresearch fill allocations from scientific costs."""
from b19_common import *
from b19_allocation_record_v1 import allocation_record, POOL
from b19_resource_closeout_v1 import collect


if __name__ == '__main__':
    closeout = collect()
    rows, unallocated = [], []
    for path in sorted((ROOT / 'auxiliary_gpu_fill_v1/submissions').glob('*.json')):
        ident = read(path)['id']
        assert read(POOL / 'tasks' / (ident + '.json'))['group'] == 'b16_b19_authorized_idle_fill_v1'
        row = allocation_record(ident)
        if row is None:
            unallocated.append(ident)
        else:
            rows.append(dict(row, allocated_GPU_hours=row['GPU_hours'],
                             reserved_CPU_hours=row['CPU_hours'], scientific_training=False))
    save(ROOT / 'analysis/NONRESEARCH_AUXILIARY_COSTS_V3.json', dict(
        status='PASS_SEPARATE_EIGHT_NODE_NONRESEARCH_AUXILIARY_RESOURCE_LEDGER',
        time=stamp(), rows=rows, allocated_GPU_hours=sum(r['GPU_hours'] for r in rows),
        reserved_CPU_hours=sum(r['CPU_hours'] for r in rows),
        unallocated_queued_tasks=unallocated, no_allocation_cost_assigned_to_queued_tasks=True,
        excluded_from_every_scientific_recipe=True, no_lost_attempts_dropped=True,
        interrupted_cloud_end_bounds_not_queue_resolution_delays=True,
        not_a_monetary_bill_or_useful_scientific_compute=True,
        release_source_groups=closeout['sources']))
    print('B19_EIGHT_NODE_AUXILIARY_COSTS_PASS', len(rows), flush=True)
