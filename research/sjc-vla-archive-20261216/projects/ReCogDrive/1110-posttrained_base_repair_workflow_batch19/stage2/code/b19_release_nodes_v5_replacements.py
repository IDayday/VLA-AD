"""Old-six closure with honest natural-expiry exceptions and verified dead claims."""
from b19_common import *
import subprocess
from b19_release_nodes_v1 import authorized, cloud, TERMINAL, CLI, POOL
from b19_release_nodes_v4_lifetime import release_one
from b19_science_closure_v2 import complete_gate

FOLDER = ROOT / 'resources/resource_release_v2'
AUX = ROOT / 'auxiliary_gpu_fill_v1'


def once(path, value):
    if not path.exists():
        save(path, value)


def retain_terminal(row, state):
    assert state['JobId'] == row['job'] and state['Status'] in TERMINAL
    record = FOLDER / row['job']
    once(record / 'TERMINAL.json', state)
    live = read(POOL / 'nodes' / row['node'] / 'LIVE.json')
    unresolved = [task['id'] for task in live.get('tasks', [])
                  if not (POOL / 'results' / (task['id'] + '.json')).exists()]
    if unresolved:
        return unresolved
    once(AUX / 'retiring_nodes' / (row['node'] + '.json'), dict(
        time=stamp(), job=row['job'], reason='confirmed_cloud_terminal_no_StopJob_from_this_path'))
    binding = read(POOL / 'bindings' / (row['node'] + '.json'))
    if binding.get('status') != 'RETIRED':
        subprocess.run([CLI, 'node', 'retire', row['node'], '--confirm-stopped'],
                       check=True, capture_output=True, text=True)
    once(record / 'RETIRED.json', dict(status='PASS_ALREADY_TERMINAL_NODE_METADATA_RETIRED',
        time=stamp(), job=row['job'], node=row['node']))
    if not (record / 'STOP_RESPONSE.json').exists() and not (record / 'STOP_RESPONSE_UNKNOWN.json').exists():
        once(record / 'NATURAL_OR_EXTERNAL_TERMINATION.json', dict(
            status='CLOUD_WAS_ALREADY_TERMINAL_NO_ACTIVE_RELEASE_BY_THIS_MANAGER',
            time=stamp(), cloud=state, incomplete_scientific_outputs_retained=True))
    return []


def main():
    rows = authorized()
    next_cloud, last_pending, last_error = {}, {}, None
    while True:
        try:
            closed = complete_gate()
            summary = read(ROOT / 'resources/utilization_watch/LIFETIME_LATEST_V3.json')
            metrics = {metric['job']: metric for metric in summary['rows']}
            for row in rows:
                record = FOLDER / row['job']
                if (record / 'RETIRED.json').exists():
                    continue
                terminal = record / 'TERMINAL.json'
                live = read(POOL / 'nodes' / row['node'] / 'LIVE.json')
                age = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(live['time'])).total_seconds()
                observed_terminal = metrics.get(row['job'], {}).get('cloud_status') in TERMINAL
                if terminal.exists():
                    state = read(terminal)
                elif (age > 180 or observed_terminal) and time.time() >= next_cloud.get(row['job'], 0):
                    # A stale heartbeat only triggers GetJob; it is never death proof.
                    state = cloud(row['job'])
                    next_cloud[row['job']] = time.time() + 300
                else:
                    state = None
                if state and state['Status'] in TERMINAL:
                    pending = retain_terminal(row, state)
                    if pending and last_pending.get(row['job']) != pending:
                        print('B19_NODE_RELEASE_CLOUD_TERMINAL_NEEDS_CLAIM_REVIEW ' + json.dumps(dict(
                            job=row['job'], proof=str(record / 'TERMINAL.json'), tasks=pending)), flush=True)
                    last_pending[row['job']] = pending
                    continue
                if closed and time.time() - summary['end'] < 2400:
                    metric = metrics[row['job']]
                    if metric['ready_for_release_mean_guard']:
                        assert metric['utilization']['util_low'] >= 75.05 and metric['utilization']['coverage'] >= 99
                        denominator = metric['totals']['gpu_seconds']
                        extra = max(0., time.time() - summary['end']) + 180.
                        projected = metric['utilization']['util_low'] * denominator / (denominator + 16 * extra)
                        if projected >= 75:
                            release_one(row, dict(metric, conservative_idle_shutdown_seconds=extra,
                                projected_mean_lower_bound_after_shutdown=projected))
            retired = [row for row in rows if (FOLDER / row['job'] / 'RETIRED.json').exists()]
            save(FOLDER / 'LIVE.json', dict(status='ACTIVE_OLD_SIX_INDIVIDUAL75_AND_NATURAL_TERMINAL_MANAGER',
                pid=os.getpid(), time=stamp(), science_closed=closed,
                released=[row['job'] for row in retired], terminal_does_not_imply_scientific_completion=True), replace=True)
            if len(retired) == 6:
                states = [read(FOLDER / row['job'] / 'TERMINAL.json') for row in rows]
                once(ROOT / 'acceptance/RESOURCE_CLOUD_STOPPED_V2.json', dict(
                    status='PASS_SIX_AUTHORIZED_CLOUD_IDENTITIES_TERMINAL_AND_RETIRED',
                    time=stamp(), states=states, scientific_completion=closed,
                    old_six_termination_does_not_end_replacement_science=True))
                final = ROOT / 'resources/utilization_watch/FINAL_LIFETIME_UTILIZATION_V3.json'
                if final.exists():
                    measured = read(final)
                    final_by_job = {value['job']: value for value in measured['rows']}
                    active = [row['job'] for row in rows if
                              (FOLDER / row['job'] / 'STOP_RESPONSE.json').exists() or
                              (FOLDER / row['job'] / 'STOP_RESPONSE_UNKNOWN.json').exists()]
                    for job in active:
                        assert read(FOLDER / job / 'ELIGIBLE_METRIC.json')['metric']['utilization']['util_low'] >= 75.05
                        assert final_by_job[job]['utilization']['util_low'] >= 75, ('active_release_final_mean_under75', job)
                    once(ROOT / 'acceptance/RESOURCE_RELEASE_V3.json', dict(
                        status='PASS_OLD_SIX_TERMINAL_WITH_MEASURED_MEANS_AND_EXPLICIT_NATURAL_EXCEPTIONS',
                        time=stamp(), states=states, final_utilization=ref(final), active_stop_jobs=active,
                        every_active_stop_measured_at_least75=True,
                        all_actual_node_mean_lower_bounds_at_least75=measured['all_actual_node_mean_lower_bounds_at_least75'],
                        under75_natural_or_external_jobs=[row['job'] for row in measured['rows'] if row['utilization']['util_low'] < 75],
                        scientific_completion_at_old_resource_end=closed, new_two_continue_separately=True))
                    if measured['all_actual_node_mean_lower_bounds_at_least75']:
                        once(ROOT / 'acceptance/RESOURCE_RELEASE_V2.json', dict(
                            status='PASS_SIX_NODES_RELEASED_EACH_FULL_LIFECYCLE_MEAN_AT_LEAST75',
                            time=stamp(), states=states, final_utilization=ref(final), minimum_applies_to_each_node=True))
                    print('B19_NODE_RELEASE_OLD_SIX_COMPLETE ' + str(ROOT / 'acceptance/RESOURCE_RELEASE_V3.json'), flush=True)
                    return
            last_error = None
        except Exception as error:
            signature = (type(error).__name__, str(error)[:300])
            if signature != last_error:
                print('B19_RESOURCE_RELEASE_ATTENTION ' + json.dumps(dict(error=signature, time=stamp())), flush=True)
            last_error = signature
        time.sleep(60)


if __name__ == '__main__':
    main()
