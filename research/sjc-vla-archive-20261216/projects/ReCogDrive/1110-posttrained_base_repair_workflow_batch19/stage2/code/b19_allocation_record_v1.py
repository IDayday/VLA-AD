"""Allocation bounds for completed and interrupted owned tasks, with evidence."""
from b19_common import *

POOL = Path('/mnt/workspace/compute-pool/pools/main')
PAIR = ROOT / 'resources/replacement_nodes_v1'


def parse(value):
    return datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))


def allocation_record(ident):
    spec_path = POOL / 'tasks' / (ident + '.json')
    start_path = POOL / 'claims' / ident / 'STARTED.json'
    end_path = POOL / 'results' / (ident + '.json')
    spec = read(spec_path)
    if not start_path.exists():
        return None
    a, b = read(start_path), read(end_path)
    assert b['status'] in {'COMPLETE', 'FAILED', 'INVALID', 'LOST'}
    begin, finish = parse(a['time']), parse(b['time'])
    job = a['owner']['instance_id']
    proof = None
    finish_field = None
    if b['status'] in {'LOST', 'FAILED'}:
        timing_path = PAIR / 'recovery_preparation/TERMINAL_TIMINGS_V1.json'
        if timing_path.exists():
            timing = read(timing_path)
            assert timing['status'] == 'VERIFIED_GETJOB_FINISH_TIMES_AND_STATUS_HISTORY_FOR_OLD_SIX'
            matches = [row for row in timing['rows'] if row['JobId'] == job]
            if matches:
                assert len(matches) == 1 and matches[0]['Status'] in {'Stopped', 'Failed', 'Succeeded', 'Cancelled', 'Canceled', 'Deleted'}
                if matches[0].get('GmtFinishTime'):
                    actual_end = parse(matches[0]['GmtFinishTime'])
                    assert actual_end >= begin
                    if actual_end < finish:
                        finish, proof, finish_field = actual_end, ref(timing_path), 'GetJob.GmtFinishTime'
        for folder in [ROOT / 'resources/resource_release_v2', PAIR / 'resource_release_v1']:
            path = folder / job / 'TERMINAL.json'
            if not path.exists():
                continue
            state = read(path)
            assert state['JobId'] == job
            if state.get('GmtEndTime'):
                cloud_end = parse(state['GmtEndTime'])
                assert cloud_end >= begin
                if cloud_end < finish:
                    finish, proof, finish_field = cloud_end, ref(path), 'GetJob.GmtEndTime'
            break
    sec = (finish - begin).total_seconds()
    assert sec >= 0
    res = spec['resources']
    return dict(task=ident, status=b['status'], node=a['owner']['node'], job=job,
        seconds=sec, GPU_hours=sec * res['gpus'] / 3600,
        CPU_hours=sec * res['cpus'] / 3600, memory_GiB_hours=sec * res['memory_gb'] / 3600,
        GPUs=res['gpus'], reserved_CPUs=res['cpus'], reserved_memory_GiB=res['memory_gb'],
        allocation_end=finish.isoformat(), original_queue_outcome_time=b['time'],
        allocation_end_capped_at_confirmed_cloud_end=proof is not None,
        cloud_end_evidence=proof, cloud_finish_field=finish_field, interrupted_duration_is_allocation_upper_bound=b['status'] == 'LOST',
        process_CPU_seconds_not_inferred_from_reservation=True,
        spec=ref(spec_path), start=ref(start_path), end=ref(end_path))
