"""Terminal raw-image cache audit, labels absent; account every recorded prefix call."""
from b22_common_v1 import *
import argparse


def audit(group):
    import numpy as np
    source = ROOT/'cold_start'/group/'TEST_v2/COMPLETE.json'
    out = ROOT/'acceptance'/group/'TERMINAL_RAW_TEST_CACHE_V1.json'
    if not source.exists() or out.exists():
        return
    d = read(source)
    meta = read(ROOT/'manifests/DATA_V2.json')
    ids = meta['indices']['TEST']
    assert d['status'] == 'COMPLETE_B22_INDEPENDENT_RAW_TEST_CACHE' and d['scenes'] == len(ids) == 12146
    freeze = Path(d['selection_freeze']['path'])
    allowed = [ROOT/'selection'/group/n for n in ['BUDGET_REPRESENTATIVE_V1.json','FINAL_SELECTION_V1.json']]
    assert freeze in allowed and d['selection_freeze'] == ref(freeze)
    selection = read(freeze)
    if freeze.name == 'BUDGET_REPRESENTATIVE_V1.json':
        assert not selection['TEST_used'] and selection['status'] == 'FROZEN_B22_BUDGET_TUNE_REPRESENTATIVE'
        assert (ROOT/'acceptance'/group/'BUDGET_FREEZE_ACCEPTANCE_V1.json').exists()
    else:
        assert not selection['TEST_used_for_selection'] and selection['all_prescribed_full_TUNE_accepted']
    mapping = np.load(d['mapping']['path'])
    assert sha(d['mapping']['path']) == d['mapping']['sha256']
    assert mapping.shape == (len(meta['rows']),2)
    probe = read(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')
    seen = set()
    devices = set()
    actual_calls = CPU = 0
    peak = reserved = 0.
    sources = []
    for rank, path in enumerate(d['rank_receipts']):
        row = read(path)
        folder = Path(path).parent
        wanted = ids[rank::d['world']]
        assert row['indices'] == wanted and row['rank'] == rank and row['world'] == d['world']
        assert row['no_GT_Base_scores_hard_labels_or_updated_policy_predictions']
        assert row['selection_freeze'] == ref(freeze)
        assert datetime.datetime.fromisoformat(row['time']) >= datetime.datetime.fromisoformat(selection['time'])
        committed = read(folder/'COMMITTED.json')
        assert committed['rows'] == len(wanted) and committed['indices_prefix'] == wanted
        assert set(wanted).isdisjoint(seen)
        seen.update(wanted)
        devices.add(row['physical_device'])
        arrays = {k:np.load(v,mmap_mode='r') for k,v in row['arrays'].items()}
        assert set(arrays) == {'z','mask','aux'}
        assert arrays['z'].shape == (len(wanted),2800,384)
        assert arrays['mask'].shape == (len(wanted),2800)
        assert arrays['aux'].shape == (len(wanted),24)
        assert np.isfinite(arrays['aux']).all()
        for j in [0,len(wanted)-1]:
            assert np.isfinite(arrays['z'][j]).all() and arrays['mask'][j].any()
        for j,i in enumerate(wanted):
            assert tuple(mapping[i]) == (rank,j)
        logged = []
        for p in row['all_actual_call_logs']:
            for line in Path(p).read_text().splitlines():
                call = json.loads(line)
                assert call['index'] in wanted and call['pixel_shape'] == probe['pixel_shape']
                logged.append(call['index'])
            sources.append(ref(p))
        assert set(logged) == set(wanted)
        actual_calls += len(logged)
        CPU += row['CPU_seconds']
        peak = max(peak,row['peak_allocated_GiB'])
        reserved = max(reserved,row['peak_reserved_GiB'])
    assert seen == set(ids) and len(devices) == 16 and actual_calls >= len(ids)
    save(out,dict(status='PASS_B22_TERMINAL_RAW_TEST_IDENTITY_COVERAGE_AND_RECORDED_CALL_COST',
        time=stamp(), group=group, source=ref(source), selection=ref(freeze), scenes=12146,
        actual_devices=16, logical_workers=d['world'], exact_TEST_indices_and_committed_rows=True,
        no_GT_or_Base_mining_targets=True, aux_all_finite=True, z_first_last_per_shard_finite=True,
        all_z_elements_not_rescanned=True, recorded_actual_raw_prefix_calls=actual_calls,
        replayed_recorded_calls_charged=actual_calls-len(ids),
        neural_PFLOPs=actual_calls*probe['frozen_prefix']['covered_FLOPs_including_estimates']/1e15,
        recorded_worker_CPU_body_hours_lower_bound=CPU/3600,
        peak_single_GPU_allocated_GiB=peak, peak_single_GPU_reserved_GiB=reserved,
        actual_call_sources=sources, no_policy_TEST_score_read=True,
        queue_allocation_GPU_hours_separately_in_terminal_ledger=True))
    print('TERMINAL_RAW_TEST_INDEPENDENT_AUDIT_PASS',group,len(ids),actual_calls,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group',required=True,choices=GROUPS)
    audit(parser.parse_args().group)
