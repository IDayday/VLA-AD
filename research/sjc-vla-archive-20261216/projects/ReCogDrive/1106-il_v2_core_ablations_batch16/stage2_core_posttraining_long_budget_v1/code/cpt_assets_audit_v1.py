"""Audit the exact natural TRAIN, fixed hard pool, GT and reusable input boundary."""
from cpt_common_v1 import *


def main():
    import numpy as np
    import concurrent.futures
    destination = ROOT / 'acceptance/ASSET_DATA_IDENTITY_V1.json'
    assert not destination.exists()
    source = NATIVE / 'manifests/DATA_V1.json'
    data, meta = read(source), read(NV / 'resources/DATA.json')
    real, hard = data['real'], data['hard_offsets']
    assert len(real) == 85813 and len(hard) == len(set(hard)) == 3926
    assert [r['global_index'] for r in real] == meta['indices']['TRAIN']
    assert len({r['token'] for r in real}) == len(real)
    expected_hard = []
    for j, row in enumerate(real):
        identity = meta['rows'][row['global_index']]
        assert row['domain'] == 'REAL' and row['identity'] == 'REAL|' + row['token']
        assert row['token'] == identity['token'] and row['session'] == identity['session']
        assert row['v2_case']['population'] == 'TRAIN'
        if row['v2_case']['base_own'][0] < 70:
            expected_hard.append(j)
    assert expected_hard == hard
    tokens = {pop: {meta['rows'][i]['token'] for i in meta['indices'][pop]} for pop in ('TRAIN', 'TUNE', 'TEST')}
    sessions = {pop: {meta['rows'][i]['session'] for i in meta['indices'][pop]} for pop in tokens}
    assert all(not tokens[a] & tokens[b] for a, b in [('TRAIN','TUNE'),('TRAIN','TEST'),('TUNE','TEST')])
    overlaps = {a + '_' + b: len(sessions[a] & sessions[b]) for a, b in [('TRAIN','TUNE'),('TRAIN','TEST'),('TUNE','TEST')]}
    assert overlaps['TRAIN_TUNE'] == overlaps['TRAIN_TEST'] == 0, overlaps
    gt_proof = NATIVE / 'acceptance/REAL_GT_V1.json'
    gt = read(gt_proof)
    assert gt['status'] == 'PASS_FULL_NATIVE_REAL_GT' and gt['scenes'] == 115434
    assert gt['source'] == ref(NV / 'resources/DATA.json')
    assert ref(gt['array']['path']) == gt['array']
    values = np.load(gt['array']['path'], mmap_mode='r')
    assert values.shape == (115434, 8, 3) and np.isfinite(values).all()
    prefix_proof = VP / 'acceptance/FROZEN_LANGUAGE_INPUT_FULL_V2.json'
    prefix = read(prefix_proof)
    assert prefix['status'] == 'PASS_FROZEN_LANGUAGE_INPUT_FULL_COVERAGE_AND_IDENTITY'
    assert prefix['scenes'] == 115434 and len(prefix['workers']) == 64
    prefix_case_audit = read(prefix['full_case_audit']['path'])
    assert prefix_case_audit['status'] == prefix['status']
    assert ref(prefix['full_case_audit']['path']) == prefix['full_case_audit']
    def probe(index):
        row = meta['rows'][index]
        path = VP / 'cache/language_inputs/cases' / row['token'] / 'COMPLETE.json'
        d = read(path)
        assert d['status'] == 'COMPLETE_EXACT_FROZEN_LANGUAGE_INPUT'
        assert d['token'] == row['token'] and d['index'] == index
        assert d['VLM_source'] == ref(IL / 'resources/MODEL.json')
        assert d['trainable_language_outputs_not_cached'] and d['shape'] == [1, 2800, 1536]
        assert Path(d['array']['path']).exists()
        return ref(path)
    take = [meta['indices'][pop][j] for pop in ('TRAIN','TUNE','TEST') for j in (0, 10, -1)]
    take += [real[hard[j]]['global_index'] for j in (0, 1, -1)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        probes = list(pool.map(probe, take))
    frozen = dict(status='FROZEN_CPT_REAL_ONLY_NAT_H50_DATA', real=real, hard_offsets=hard,
        source=ref(source), no_synthetic=True, no_repair_targets=True,
        full_TUNE_TEST_not_for_training=True, fixed_original_IL_S0_hard_pool=True)
    save(ROOT / 'manifests/DATA_V1.json', frozen)
    save(destination, dict(status='PASS_CPT_NAT_H50_DATA_GT_AND_FROZEN_INPUT_IDENTITIES', time=stamp(),
        real_scenes=len(real), hard_scenes=len(hard), populations={p: len(meta['indices'][p]) for p in tokens},
        session_overlap_counts=overlaps, original_IL=ref(IL / 'resources/MODEL.json'),
        GT=ref(gt_proof), prelanguage_cache_reused=ref(prefix_proof), prefix_probe_metadata=probes,
        full_original_prefix_audit_reused_not_recomputed=True,
        trainable_language_final_hidden_not_reused_for_SFT=True,
        frozen_final_pre1536_only_allowed_for_RL=True,
        inputs_and_GT_only_no_oracle_expert_or_repair_trajectory_reads=True,
        data=ref(ROOT / 'manifests/DATA_V1.json')))
    print('CPT_ASSET_DATA_IDENTITY_PASS', len(real), len(hard), flush=True)


if __name__ == '__main__':
    main()
