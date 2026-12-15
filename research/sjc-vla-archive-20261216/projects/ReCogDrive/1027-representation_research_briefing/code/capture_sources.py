"""Read existing evidence once; never call an experiment or queue helper."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
from bs4 import BeautifulSoup

ROOT = Path('/mnt/workspace/ReCogDrive')
TASK = ROOT / '1027-representation_research_briefing'
OUT = ROOT / 'doc/work-output/1027-representation_research_briefing'
B6 = ROOT / '1026-route_token_batch6'
P3 = B6 / 'phase3'


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def main():
    assert not (TASK / 'sources/MANIFEST.json').exists(), 'Use a new capture/version'
    for p in (TASK / 'sources', TASK / 'assets', TASK / 'analysis', OUT):
        p.mkdir(parents=True, exist_ok=True)
    manifest = []
    def capture(name, path):
        path = Path(path).resolve()
        blob = path.read_bytes()
        dest = TASK / 'sources' / name
        assert not dest.exists()
        dest.write_bytes(blob)
        manifest.append(dict(name=name, source=str(path), snapshot=str(dest),
                             bytes=len(blob), sha256=digest(blob)))
        return dest
    sources = {
        'old_synthesis.html': ROOT / 'doc/work-output/1022-representation_research_synthesis/representation_research_synthesis.html',
        'interface_repair.html': ROOT / 'doc/work-output/1024-representation_distillation_diagnosis_batch5/interface_representation_repair.html',
        'diagnosis.html': ROOT / 'doc/work-output/1024-representation_distillation_diagnosis_batch5/representation_distillation_diagnosis.html',
        'route_token.html': ROOT / 'doc/work-output/1026-route_token_batch6/route_token.html',
        'distillation_batch4.html': ROOT / 'doc/work-output/1021-representation_distillation_batch4/representation_distillation.html',
        'route_plan.md': B6 / 'PLAN.md',
        'phase3_handoff.md': P3 / 'CURRENT_HANDOFF.md',
        'phase2_results.json': B6 / 'phase2/expanded_test/analysis/LATEST.json',
        'label_structure.json': B6 / 'phase2/analysis/label_structure_v1/SUMMARY.json',
        'learnability.json': B6 / 'phase2/analysis/learnability/SUMMARY.json',
        'phase2_population.json': B6 / 'phase2/expanded_test/diagnostics_v2/SUMMARY.json',
        'phase3_seed_review.json': P3 / 'analysis/THREE_SEED_JOINT_RESULT_REVIEW_V1.json',
        'phase3_tune_review.json': P3 / 'analysis/TUNE_REVIEW_LATEST.json',
        'phase3_crossed_components.json': P3 / 'analysis/crossed_components_v1/SUMMARY.json',
    }
    for name, path in sources.items():
        capture(name, path)
    for alias, directory in [('phase3_results', 'evaluation_audit'), ('phase3_bounds', 'decision_bounds_sweep')]:
        ptr = json.loads(capture(alias + '_pointer.json', P3 / f'analysis/{directory}/LATEST_EXPORT.json').read_text())
        for field, suffix in [('summary', '.json'), ('table', '.csv')]:
            saved = capture(alias + ('' if field == 'summary' else '_table') + suffix, ptr[field]['path'])
            assert digest(saved.read_bytes()) == ptr[field]['sha256']
    bounds = json.loads((TASK / 'sources/phase3_bounds.json').read_text())
    p = bounds['best_observed_TEST_diagnostic']
    saved = capture('best_decision_diagnostic.json', p['path'])
    assert digest(saved.read_bytes()) == p['sha256']
    waves = ['CORE_A_V1', 'JOINT_BJ_V1', 'HEAD_C_V1', 'REPEAT_LOSS_V1', 'JOINT_READ_D_V1', 'RICH_SCENE_E_V1']
    status = []
    for wave in waves:
        saved = capture(wave + '.json', P3 / f'manifests/{wave}.json')
        for row in json.loads(saved.read_text())['variants']:
            complete = Path(row['root']) / 'COMPLETE.json'
            result = dict(wave=wave, name=row['name'], training_complete=complete.exists(), root=row['root'])
            if complete.exists():
                capture(row['name'] + '_COMPLETE.json', complete)
            status.append(result)
    (TASK / 'analysis/TRAINING_SNAPSHOT.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
    # Reuse exact figure content; standalone SVG attribute names are restored
    # after the HTML parser's case normalization.
    old = BeautifulSoup((TASK / 'sources/old_synthesis.html').read_text(), 'html.parser')
    renames = {'viewbox': 'viewBox', 'markerheight': 'markerHeight', 'markerwidth': 'markerWidth',
               'markerunits': 'markerUnits', 'refx': 'refX', 'refy': 'refY',
               'preserveaspectratio': 'preserveAspectRatio'}
    figure_provenance = []
    for idx, name in [(0, 'historical_teacher_workflow.svg'), (10, 'subspace_intervention.svg'), (12, 'historical_local_distillation.svg')]:
        fig = old.find_all('figure')[idx]
        svg = fig.find('svg')
        for node in [svg, *svg.find_all(True)]:
            for src, dst in renames.items():
                if src in node.attrs:
                    node[dst] = node.attrs.pop(src)
        blob = str(svg).encode()
        (TASK / 'assets' / name).write_bytes(blob)
        figure_provenance.append(dict(asset=name, source='old_synthesis.html', figure_index=idx,
                                      sha256=digest(blob), caption=fig.find('figcaption').get_text(' ', strip=True)))
    interface = BeautifulSoup((TASK / 'sources/interface_repair.html').read_text(), 'html.parser')
    fig = interface.find_all('figure')[0]
    src = fig.find('img')['src']
    import base64
    blob = base64.b64decode(src.split(',', 1)[1])
    (TASK / 'assets/paired_D48_R48_scatter.png').write_bytes(blob)
    figure_provenance.append(dict(asset='paired_D48_R48_scatter.png', source='interface_repair.html',
                                  figure_index=0, sha256=digest(blob), exact_original_image_bytes=True,
                                  caption=fig.find('figcaption').get_text(' ', strip=True)))
    (TASK / 'analysis/FIGURE_PROVENANCE.json').write_text(json.dumps(figure_provenance, ensure_ascii=False, indent=2))
    result = dict(captured_at=datetime.now(timezone.utc).isoformat(), mode='existing_sources_only',
                  no_experiment_or_monitor_operations=True, sources=manifest)
    (TASK / 'sources/MANIFEST.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(dict(status='CAPTURED', sources=len(manifest), training_completed=sum(x['training_complete'] for x in status),
                          training_declared=len(status), captured_at=result['captured_at']), ensure_ascii=False))


if __name__ == '__main__':
    main()
