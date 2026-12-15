"""Close the two replacements only after science and each active-stop mean gate."""
from cpt_common_v1 import *
sys.path.insert(0,str(W/'1110-posttrained_base_repair_workflow_batch19/stage2/code'))
import subprocess
import b19_release_nodes_v4_lifetime as legacy
def complete_gate():
    p=ROOT/'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json'
    return p.exists() and read(p).get('status')=='PASS_CPT_ALL_FOUR_LONG_BUDGET_EXPERIMENTS'

PAIR = ROOT / 'resources/additional_nodes_lifecycle_v1'
RECORDS = PAIR / 'resource_release_v1'
legacy.FOLDER = RECORDS
# This process-local adapter never modifies the historical release module on disk.
def bounded_save(path,value,replace=False):
    path=Path(path).resolve()
    if path.is_relative_to(ROOT):
        return save(path,value,replace=replace)
    expected={legacy.AUX/'retiring_nodes'/(job+'-master-0.json') for job in ['dlc11xxbm3ynxl7w','dlc1n1uk23b5iyuu']}
    assert path in expected,path
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    if replace:os.replace(temp,path)
    else:os.link(temp,path);temp.unlink()
legacy.save=bounded_save



def once(path, value):
    if not path.exists():
        save(path, value)


def admitted_rows():
    authorization = read(PAIR / 'AUTHORIZATION_V3.json')
    permitted = {row['job'] for row in authorization['nodes']}
    assert permitted == {'dlc11xxbm3ynxl7w', 'dlc1n1uk23b5iyuu'}
    proofs=[ROOT/'resources/additional_node_admissions'/job/'BOUND_V1.json' for job in sorted(permitted)]
    rows=[dict(job=d['job'],node=d['node'],HELLO=d['HELLO']) for p in proofs if p.exists() for d in [read(p)]]
    assert len({row['job'] for row in rows}) == len(rows)
    for row in rows:
        assert row['job'] in permitted and row['node'] == row['job'] + '-master-0'
        binding = read(legacy.POOL / 'bindings' / (row['node'] + '.json'))
        assert binding['instance_id'] == row['job'] and binding['shared_id'] == row['HELLO']['shared_id']
    return rows


def retain_terminal(row, state):
    """Metadata retirement of an already terminal instance never calls StopJob."""
    assert state['JobId'] == row['job'] and state['Status'] in legacy.TERMINAL
    record = RECORDS / row['job']
    once(record / 'TERMINAL.json', state)
    legacy.once(legacy.AUX / 'retiring_nodes' / (row['node'] + '.json'), dict(
        time=stamp(), job=row['job'], reason='cloud_already_terminal_no_active_stop'))
    binding = read(legacy.POOL / 'bindings' / (row['node'] + '.json'))
    if binding.get('status') != 'RETIRED':
        subprocess.run([legacy.CLI, 'node', 'retire', row['node'], '--confirm-stopped'],
                       check=True, capture_output=True, text=True)
    once(record / 'RETIRED.json', dict(status='PASS_ALREADY_TERMINAL_NODE_RETIRED_NO_STOPJOB',
        time=stamp(), job=row['job'], node=row['node']))
    if not (record / 'STOP_RESPONSE.json').exists() and not (record / 'STOP_RESPONSE_UNKNOWN.json').exists():
        once(record / 'NATURAL_OR_EXTERNAL_TERMINATION.json', dict(
            status='CLOUD_WAS_ALREADY_TERMINAL_NO_ACTIVE_RELEASE_BY_THIS_HELPER', time=stamp(), cloud=state,
            progress_and_unfinished_science_preserved=True))


def main():
    last = None
    next_cloud = 0
    states = {}
    while True:
        try:
            rows = admitted_rows()
            closed = complete_gate()
            if time.time() >= next_cloud:
                for row in rows:
                    state = legacy.cloud(row['job'])
                    states[row['job']] = state
                    if state['Status'] in legacy.TERMINAL:
                        retain_terminal(row, state)
                next_cloud = time.time() + 300
            metric_path = PAIR / 'utilization_watch/LIFETIME_LATEST_V1.json'
            metric = read(metric_path) if metric_path.exists() else None
            if closed and metric and time.time() - metric['end'] < 2400:
                metrics = {value['job']: value for value in metric['rows']}
                for row in rows:
                    if (RECORDS / row['job'] / 'RETIRED.json').exists():
                        continue
                    value = metrics.get(row['job'])
                    if value and value['ready_for_release_mean_guard']:
                        assert value['utilization']['util_low'] >= 75.05
                        assert value['utilization']['coverage'] >= 99
                        # Account conservatively for metric publication lag and
                        # another three entirely idle minutes while draining/stopping.
                        denominator = value['totals']['gpu_seconds']
                        extra_seconds = max(0., time.time() - metric['end']) + 180.
                        projected = value['utilization']['util_low'] * denominator / (denominator + 16 * extra_seconds)
                        if projected < 75.:
                            continue
                        value = dict(value, conservative_idle_shutdown_seconds=extra_seconds,
                                     projected_mean_lower_bound_after_shutdown=projected)
                        # The reused routine rechecks exact cloud identity, drains,
                        # verifies no genuine task/unresolved owner, then stops only this job.
                        legacy.release_one(row, value)
                        states[row['job']] = read(RECORDS / row['job'] / 'TERMINAL.json')
            retired = [row for row in rows if (RECORDS / row['job'] / 'RETIRED.json').exists()]
            save(RECORDS / 'LIVE.json', dict(status='ACTIVE_REPLACEMENT_PER_NODE_RELEASE75_MANAGER',
                pid=os.getpid(), time=stamp(), science_closed=closed, admitted=[row['job'] for row in rows],
                retired=[row['job'] for row in retired], queued_nodes_not_actively_cancelled=True), replace=True)
            if len(retired) == 2:
                terminal = [read(RECORDS / row['job'] / 'TERMINAL.json') for row in retired]
                once(PAIR / 'acceptance/RESOURCE_CLOUD_STOPPED_V1.json', dict(
                    status='PASS_TWO_REPLACEMENT_CLOUD_IDENTITIES_TERMINAL_AND_RETIRED',
                    time=stamp(), states=terminal, scientific_completion=closed,
                    no_active_under75_release=True, scientific_queue_and_partial_outputs_retained=True))
                final = PAIR / 'utilization_watch/FINAL_LIFETIME_UTILIZATION_V1.json'
                if final.exists():
                    result = read(final)
                    active_stops = [row['job'] for row in retired
                                    if (RECORDS / row['job'] / 'STOP_RESPONSE.json').exists()
                                    or (RECORDS / row['job'] / 'STOP_RESPONSE_UNKNOWN.json').exists()]
                    for job in active_stops:
                        before = read(RECORDS / job / 'ELIGIBLE_METRIC.json')['metric']
                        assert before['utilization']['util_low'] >= 75.05
                    once(PAIR / 'acceptance/RESOURCE_RELEASE_V1.json', dict(
                        status='PASS_REPLACEMENTS_CLOSED_WITH_ACTUAL_PER_NODE_LIFECYCLE_MEASUREMENT',
                        time=stamp(), final_utilization=ref(final), states=terminal, science_closed=closed,
                        active_stop_jobs=active_stops, every_active_stop_passed_individual75_gate=True,
                        all_actual_node_mean_lower_bounds_at_least75=result['all_actual_node_mean_lower_bounds_at_least75'],
                        natural_or_external_under75_ends_are_not_relabelled_as_active75_releases=True))
                    print('B19_NODE_RELEASE_REPLACEMENTS_COMPLETE ' + str(PAIR / 'acceptance/RESOURCE_RELEASE_V1.json'), flush=True)
                    return
            last = None
        except Exception as error:
            signature = (type(error).__name__, str(error)[:300])
            if signature != last:
                print('B19_RESOURCE_RELEASE_ATTENTION ' + json.dumps(dict(error=signature, time=stamp())), flush=True)
            last = signature
        time.sleep(60)


if __name__ == '__main__':
    main()
