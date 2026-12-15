"""Independently check and promote an already staged K2/K3 report extension.

The marker covers only these two required K experiments, not the rest of B16.
There are no node/cloud/process operations in this program.
"""
from pathlib import Path
from collections import Counter
from html.parser import HTMLParser
import datetime
import hashlib
import json
import os

R = Path(__file__).resolve().parents[1]
OUT = R / 'a5_k2_k3_extension_v1'


def read(p):
    return json.loads(Path(p).read_text())


def ref(p):
    p = Path(p).resolve()
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.fragments = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get('id'):
            self.ids.append(values['id'])
        if values.get('href', '').startswith('#'):
            self.fragments.append(values['href'][1:])


def main():
    target = OUT / 'acceptance/FINAL_DELIVERY_V1.json'
    assert not target.exists()
    folder = OUT / 'analysis/report_v1'
    staged_path = folder / 'STAGED.json'
    staged = read(staged_path)
    assert staged['status'] == 'STAGED_K23_COMPLETE_RESULTS_REQUIRES_INDEPENDENT_QA'
    for key in ['report', 'previous', 'backup']:
        assert ref(staged[key]['path']) == staged[key], ('changed source; restage, never overwrite', key)
    report = Path(staged['previous']['path'])
    data = Path(staged['report']['path']).read_bytes()
    text = data.decode()
    parsed = Links(); parsed.feed(text)
    assert not [k for k, v in Counter(parsed.ids).items() if v != 1]
    assert set(parsed.fragments) <= set(parsed.ids)
    assert parsed.ids.count('k23-required-extension') == 1
    full_sources = []
    for source in staged['sources']:
        K = source['K']
        assert K in [2, 3]
        for key in ['config', 'scientific', 'deployment']:
            assert source[key] == ref(source[key]['path'])
        cfg = read(source['config']['path'])
        accepted = read(source['scientific']['path'])
        deployment = read(source['deployment']['path'])
        assert accepted['status'] == 'PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
        assert accepted['config'] == source['config']
        assert accepted['K'] == K and accepted['seed'] == 20261027 and accepted['dose'] == 1
        for p in ['TRAIN', 'TUNE', 'TEST']:
            value = accepted['population_metrics'][p]
            assert f'{value["ePDMS"]:.4f}' in text and f'{value["delta"]:+.4f}' in text
            oracle = next(r for r in accepted['Oracle'] if r['population'] == p)
            assert f'{oracle["Oracle_ePDMS"]:.4f}' in text
        assert deployment['status'] == 'PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS'
        assert deployment['record']['scenes'] == 128 and deployment['record']['repetitions'] == 5
        assert deployment['five_noise_output_validation']
        assert deployment['record']['maximum_true_PDMS_difference'] <= .001
        assert {r['card'] for r in deployment['replicas']} == set(range(16))
        for name in ['P50', 'P95']:
            assert f'{deployment["record"]["latency_ms"][name]:.2f}' in text
        measured = []
        for item in source['measured']:
            assert ref(item['path']) == item
            value = read(item['path'])
            assert value['status'] == 'COMPLETE_K23_MEASURED_STAGE'
            assert value['allocated_GPU_count'] == 16
            measured.append(value)
        assert {v['stage'] for v in measured} == {'train', 'predict', 'score'}
        for stage in measured:
            if stage['stage'] in ['train', 'score']:
                assert stage['global_optimizer_updates'] == (4096 if stage['stage'] == 'train' else 5364)
        full_sources.append(source)
    assert {s['K'] for s in full_sources} == {2, 3}
    # Strict preservation is established by the staging proof; require its two
    # explicit guards again before changing the formal report.
    assert staged['only_capacity_K2_K3_additions'] and staged['all_prior_report_content_preserved']
    tmp = report.with_name(report.name + '.K23.tmp')
    assert not tmp.exists()
    with tmp.open('xb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, report)
    assert ref(report)['sha256'] == staged['report']['sha256']
    result = dict(status='PASS_K23_REQUIRED_WORKFLOWS_FULL_RESULTS_COSTS_RAW_PERFORMANCE_AND_REPORT',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), K=[2, 3], report=ref(report),
        report_staging=ref(staged_path), report_before=staged['backup'], sources=full_sources,
        all_required_work_complete=True, scope='Only the two required A5 K2/K3 complete workflows',
        no_other_B16_or_CPT_completion_inferred=True, public_workers_and_cloud_nodes_unchanged=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
    print('K23_REPORT_AND_REQUIRED_SCOPE_ACCEPTED', report, flush=True)


if __name__ == '__main__':
    main()
