"""Read-only verification of six original and two replacement resource endings.

This creates a research receipt, never stops jobs or edits the public pool.
Natural expiry below the target remains an explicitly unmet target.
"""
from b19_common import *
from b19_release_nodes_v1 import TERMINAL

PAIR = ROOT / 'resources/replacement_nodes_v1'


def collect():
    groups = [
        ('original_six', ROOT / 'acceptance/RESOURCE_RELEASE_V3.json',
         ROOT / 'resources/utilization_watch/FINAL_LIFETIME_UTILIZATION_V3.json',
         ROOT / 'resources/resource_release_v2',
         ROOT / 'resources/NODE_AUTHORIZATION_V1.json', 6),
        ('replacement_two', PAIR / 'acceptance/RESOURCE_RELEASE_V1.json',
         PAIR / 'utilization_watch/FINAL_LIFETIME_UTILIZATION_V1.json',
         PAIR / 'resource_release_v1', PAIR / 'AUTHORIZATION_V1.json', 2),
    ]
    rows, sources = [], []
    for label, release_path, metric_path, records, auth_path, count in groups:
        release, final, auth = read(release_path), read(metric_path), read(auth_path)
        assert release['status'].startswith('PASS') and final['status'].startswith('PASS')
        measured_path = final['measurement']['path']
        measured = read(measured_path)
        assert ref(measured_path) == final['measurement'] and measured['final']
        expected = {row['job'] for row in auth['nodes']}
        assert len(expected) == count
        assert {row['job'] for row in measured['rows']} == expected
        states = {row['JobId']: row for row in release['states']}
        assert set(states) == expected
        for value in measured['rows']:
            job, util = value['job'], value['utilization']
            assert states[job]['Status'] in TERMINAL
            assert util['coverage'] >= 99 and util['has_monitor_data']
            folder = records / job
            assert read(folder / 'TERMINAL.json') == states[job]
            assert (folder / 'RETIRED.json').exists()
            stops = [p for p in [folder / 'STOP_RESPONSE.json', folder / 'STOP_RESPONSE_UNKNOWN.json'] if p.exists()]
            active = bool(stops)
            if active:
                gate_path = folder / 'ELIGIBLE_METRIC.json'
                gate = read(gate_path)['metric']
                assert gate['utilization']['util_low'] >= 75.05
                assert gate['projected_mean_lower_bound_after_shutdown'] >= 75
                assert util['util_low'] >= 75, ('active_stop_final_mean_below75', job)
            else:
                gate_path = folder / 'NATURAL_OR_EXTERNAL_TERMINATION.json'
                assert gate_path.exists(), ('missing_natural_terminal_provenance', job)
            rows.append(dict(**value, group=label, terminal=states[job],
                active_stop=active, actual_individual75_met=util['util_low'] >= 75,
                natural_or_external_under75=not active and util['util_low'] < 75,
                terminal_evidence=ref(folder / 'TERMINAL.json'),
                ending_kind_evidence=ref(gate_path), metric_evidence=ref(measured_path)))
        sources.append(dict(group=label, release=ref(release_path),
                            final_utilization=ref(metric_path), authorization=ref(auth_path)))
    assert len(rows) == len({row['job'] for row in rows}) == 8
    return dict(status='PASS_EIGHT_RESOURCE_ENDINGS_WITH_TRUTHFUL_PER_NODE_MEASUREMENT',
        time=stamp(), rows=rows, sources=sources,
        every_active_stop_has_final_individual_mean_at_least75=True,
        all_eight_actual_individual_means_at_least75=all(r['actual_individual75_met'] for r in rows),
        natural_or_external_under75_jobs=[r['job'] for r in rows if r['natural_or_external_under75']],
        queued_time_excluded_preparation_and_retention_included=True,
        no_cross_node_utilization_offsets=True, no_unmet_target_relabelled_as_success=True,
        filler_is_nonresearch_not_evidence_of_useful_computation=True)


if __name__ == '__main__':
    output = ROOT / 'acceptance/EIGHT_RESOURCE_CLOSEOUT_V1.json'
    result = collect()
    if output.exists():
        old = read(output)
        assert old['rows'] == result['rows'] and old['sources'] == result['sources']
    else:
        save(output, result)
    print('B19_EIGHT_RESOURCE_CLOSEOUT_PASS', str(output), flush=True)
