"""Independent final audit; preserve the sealed producer's result and report."""
from b13_common import *


def main():
    import numpy as np
    from b13_finalize_reports import validate_html
    base = ROOT/'stage3d_native_core_space_v1'
    source = base/'FINAL_ACCEPTANCE.json'
    result = read(source)
    assert result['status'] == 'PASS_B13_NATIVE_CORE_SPACE_FULL_END_TO_END_CONTROLS'
    assert result['models'] == 15 and result['full_TRAIN_TUNE_TEST']
    assert abs(result['formal_core']['TEST']-92.40739184664649) < 1e-10
    meta = read(NV/'resources/DATA.json')
    checks = []
    expected = ['NATIVE_D64', 'NATIVE_FULL384'] + [
        f'INDEPENDENT_RANDOM384_S{s}' for s in [2026111401, 2026111402, 2026111403]
    ]
    assert [row['library'] for row in result['libraries']] == expected
    for library in result['libraries']:
        name = library['library']
        accepted = read(base/f'acceptance/{name}/COMPLETE.json')
        feedback = read(base/f'feedback/{name}/merged/COMPLETE.json')
        truth = np.load(feedback['components_path'], mmap_mode='r')
        observed = {p: [] for p in ['TRAIN', 'TUNE', 'TEST']}
        assert sorted(m['seed'] for m in accepted['models']) == [20261026, 20261027, 20261028]
        for model in accepted['models']:
            path = model['config']['path']
            assert sha(path) == model['config']['sha256']
            config = read(path)
            assert config['library'] == name and config['K'] == 8
            assert config['lambda_fixed'] == 1.5 and config['course'] == 'DIRECT3'
            assert config['behavior_teacher'] == str(base/f'feedback/{name}/merged/COMPLETE.json')
            assert config['no_CEM'] and config['no_synthetic']
            folder = Path(config['workflow_root'])/'scorers'/config['name']/'formal'
            initialization = read(folder/'INITIALIZATION.json')
            assert initialization['no_historical_learned_init']
            assert initialization['views'] == 'current front only'
            validation = [read(folder/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)]
            epoch = max(validation, key=lambda r: (r['PDMS'], -r['epoch']))['epoch']
            assert epoch == read(folder/'COMPLETE.json')['main_epoch']
            for pop in observed:
                receipt = folder/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json'
                saved = read(receipt)
                values = np.load(saved['result']['path'])
                indices = np.asarray(meta['indices'][pop])
                assert np.array_equal(indices, values['indices'])
                choice = values['scores'].argmax(1)
                assert np.array_equal(choice, values['choice'])
                actual = np.asarray(truth[indices, choice, :, 0])*100
                error = float(abs(actual-values['selected_per_noise']).max())
                assert error < 1e-10 and abs(actual.mean()-saved['PDMS']) < 1e-10
                observed[pop].append(float(actual.mean()))
                checks.append(dict(library=name, seed=config['seed'], population=pop,
                                   scenes=len(indices), PDMS=float(actual.mean()),
                                   maximum_score_error=error, source=ref(receipt)))
        for pop, scores in observed.items():
            summary = library['statistics'][pop]
            assert abs(np.mean(scores)-summary['mean']) < 1e-10
            assert abs(np.std(scores, ddof=1)-summary['seed_SD']) < 1e-10
            assert abs(summary['mean']-result['formal_core'][pop]-summary['delta_formal_core']) < 1e-10
    assert len(checks) == 45
    build = read(base/'CODE_BUILD.json')
    for filename, digest in build['files'].items():
        assert sha(base/'code'/filename) == digest, filename
    oracles = base/'ALL_FIVE_LIBRARY_FULL_ORACLE_AUDIT.json'
    assert read(oracles)['status'] == 'PASS_B13_ALL_FIVE_CORRECTED_NATIVE_LIBRARY_ORACLES'
    report = result['report']
    assert sha(report['path']) == report['sha256']
    validate_html(report['path'])
    text = Path(report['path']).read_text()
    assert '92.4074' in text and '92.2046' not in text
    audit = base/'FINAL_NUMERIC_AUDIT.json'
    atomic(audit, dict(status='PASS_B13_NATIVE_CORE_15_MODELS_45_FULL_POPULATIONS',
                      time=stamp(), checks=checks, source=ref(source),
                      sole_primary_comparator_is_official_core=True,
                      no_E1_baseline=True, immutable_queued_code_unchanged=True), True)
    registry = ROOT/'resources/REPORT_FINALIZATION_EXTENSIONS.json'
    record = read(registry)
    key = 'stage3d_native_core_space.html'
    assert key not in record['finalized_files']
    record['finalized_files'][key] = dict(artifact=report, source=ref(source),
                                        numeric_audit=ref(audit), code=ref(Path(__file__).resolve()))
    record['time'] = stamp()
    atomic(registry, record)
    atomic(base/'FINAL_DELIVERY.json', dict(
        status='PASS_B13_NATIVE_CORE_SPACE_INDEPENDENT_FINAL_DELIVERY', time=stamp(),
        report=report, ordinary=ref(source), numeric_audit=ref(audit), Oracle_audit=ref(oracles),
        configuration_equivalence=ref(base/'FINAL_BANK_CONFIGURATION_EQUIVALENCE.json'),
        protocol_differences=ref(base/'PROTOCOL_DIFFERENCE_LEDGER.json'),
        independent_random_and_rotated_original_are_distinct=True,
        does_not_claim_all_batch_tasks_finished=True,
    ), True)
    print('NATIVE_CORE_SPACE_INDEPENDENT_FINAL_DELIVERY_PASS', report, flush=True)


if __name__ == '__main__':
    main()
