"""Measure each replacement's actual occupied lifecycle; queued time is excluded."""
from cpt_common_v1 import *
import argparse
import math
import uuid

sys.path.insert(0, '/mnt/workspace/dlc-gpu-report')
from gpu_report.client import Client
from gpu_report.collect import sanitize_job, fetch_metric, prepare
from gpu_report.model import integrate, utilization, timestamp

PAIR = ROOT / 'resources/additional_nodes_lifecycle_v1'
WATCH = PAIR / 'utilization_watch'
UNALLOCATED = {'Creating', 'Queuing', 'Bidding'}


def once(final=False):
    policy = read(ROOT / 'resources/LIFETIME75_IDLE_FILL_RELEASE_POLICY_V4.json')
    stopped = PAIR / 'acceptance/RESOURCE_CLOUD_STOPPED_V1.json'
    if final:
        end = timestamp(read(stopped)['time'])
        if time.time() - end < 180:
            return False
    else:
        end = math.floor((time.time() - 180) / 60) * 60
    authorization = PAIR / 'AUTHORIZATION_V2.json'
    ids = [row['job'] for row in read(authorization)['nodes']]
    client = Client('cn-wulanchabu')
    jobs = []
    for ident in ids:
        raw = client.request('pai-dlc', 'GetJob', job_id=ident)
        job = sanitize_job(raw.get('Job', raw))
        assert job['JobId'] == ident
        jobs.append(job)
    out = PAIR / 'analysis/gpu_utilization_lifetime_v1' / (
        datetime.datetime.fromtimestamp(end, datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
        + '_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    (out / 'metrics').mkdir()
    allocated = [job for job in jobs if job['Status'] not in UNALLOCATED]
    queued = [job['JobId'] for job in jobs if job['Status'] in UNALLOCATED]
    rows, unresolved = [], []
    if allocated:
        begin = min(timestamp(job['GmtCreateTime']) for job in allocated)
        quotas = {job['ResourceId'] for job in allocated}
        assert len(quotas) == 1
        items, unresolved = prepare(allocated, next(iter(quotas)), begin, end)
        for item in items:
            assert item['gpu_count'] == 16
            points = fetch_metric(client, item, out, 'cn-wulanchabu')
            result = integrate(item['segments'], 16, points)
            totals = result[0] if isinstance(result, tuple) else result
            value = utilization(totals)
            rows.append(dict(job=item['job']['JobId'], cloud_status=item['job']['Status'],
                totals=dict(totals), utilization=value,
                occupied_start=min(segment['start'] for segment in item['segments']),
                occupied_end=max(segment['end'] for segment in item['segments']),
                minute_points=len(points), ready_for_release_mean_guard=(
                    value['has_monitor_data'] and value['coverage'] >= 99
                    and value['util_low'] >= policy['operational_release_guard_percent'])))
    summary = dict(status='PASS_REPLACEMENT_LIFECYCLE_MEASUREMENT' if rows else 'WAITING_FOR_ACTUAL_OCCUPANCY',
        time=stamp(), end=end, rows=rows, queued_job_ids=queued, unresolved=unresolved,
        authorization=ref(authorization), metric='JOB_GPU_ACCELERATOR_DUTTY_UTIL',
        minute_timestamp_is_right_endpoint=True, final=final,
        denominator='each instance actual occupied GPU-seconds including preparation and retention; queued and released time excluded',
        no_old_or_other_node_mean_offsets=True, target_each_node_mean=80,
        release_minimum_each_node_mean=75, operational_release_guard_percent=policy['operational_release_guard_percent'],
        no_instantaneous_floor=True, nonresearch_filling_separately_attributed=True)
    save(out / 'SUMMARY.json', summary)
    save(WATCH / 'LIFETIME_LATEST_V1.json', summary, replace=True)
    print(json.dumps(dict(kind='B19_OWN_GPU_UTILIZATION', window='replacement_nodes_each_occupied_lifecycle',
        summary=str(out / 'SUMMARY.json'), queued_job_ids=queued,
        per_job=[dict(job=row['job'], mean=row['utilization']['util_low'],
                      ready=row['ready_for_release_mean_guard']) for row in rows], unresolved=unresolved,
        final=final)), flush=True)
    if final:
        assert {row['job'] for row in rows} == set(ids) and not unresolved
        save(WATCH / 'FINAL_LIFETIME_UTILIZATION_V1.json', dict(
            status='PASS_FINAL_REPLACEMENT_LIFECYCLE_MEASUREMENT', time=stamp(),
            measurement=ref(out / 'SUMMARY.json'), rows=rows,
            all_actual_node_mean_lower_bounds_at_least75=all(row['utilization']['util_low'] >= 75 for row in rows)))
    return True


def main():
    next_query = 0
    previous_admission = None
    while True:
        closed = (ROOT / 'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json').exists()
        final = (PAIR / 'acceptance/RESOURCE_CLOUD_STOPPED_V1.json').exists()
        admission = ROOT / 'resources/additional_node_admissions/LIVE.json'
        signature = tuple(read(admission)['admitted']) if admission.exists() else None
        if signature != previous_admission:
            next_query = 0
            previous_admission = signature
        if time.time() >= next_query or final:
            try:
                if once(final):
                    if final:
                        return
                    next_query = time.time() + (300 if closed else 1800)
            except Exception as error:
                print('CPT_NEW_NODE_UTILIZATION_ATTENTION ' + repr(error), flush=True)
                next_query = time.time() + 300
        if closed:
            next_query = min(next_query, time.time() + 300)
        save(WATCH / 'LIVE.json', dict(status='ACTIVE_REPLACEMENT_PER_NODE_LIFECYCLE_MONITOR',
            pid=os.getpid(), time=stamp(), final_padding_phase=closed), replace=True)
        time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    once() if args.once else main()
