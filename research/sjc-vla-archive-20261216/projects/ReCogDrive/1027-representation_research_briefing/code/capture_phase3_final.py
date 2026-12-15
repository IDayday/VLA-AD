"""Snapshot completed phase-three evidence; never execute research programs."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path('/mnt/workspace/ReCogDrive')
TASK = ROOT / '1027-representation_research_briefing'
P3 = ROOT / '1026-route_token_batch6/phase3'
DEST = TASK / 'sources/phase3_final_v1'


def main():
    DEST.mkdir(exist_ok=False)
    items = []

    def capture(name, path, expected=None):
        path = Path(path).resolve()
        blob = path.read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        if expected:
            assert sha == expected, str(path)
        target = DEST / name
        assert not target.exists()
        target.write_bytes(blob)
        items.append(dict(name=name, source=str(path), snapshot=str(target),
                          bytes=len(blob), sha256=sha))
        return json.loads(blob) if path.suffix == '.json' else None

    closed = capture('phase3_closeout.json', P3 / 'CLOSEOUT.json')
    assert closed['status'] == 'COMPLETE_ALL_DECLARED_PHASE3_AND_WINDOW_SUPPLEMENTS'
    capture('route_token.html', closed['report']['path'], closed['report']['sha256'])
    pub = capture('phase3_publication.json', closed['publication']['path'], closed['publication']['sha256'])
    capture('phase3_delivery.json', closed['delivery']['path'], closed['delivery']['sha256'])
    for name, directory in [('phase3_results', 'evaluation_audit'),
                            ('phase3_train_results', 'evaluation_audit_TRAIN'),
                            ('phase3_bounds', 'decision_bounds_sweep')]:
        pointer = capture(name + '_pointer.json', P3 / f'analysis/{directory}/LATEST_EXPORT.json')
        for field, suffix in [('summary', '.json'), ('table', '_table.csv')]:
            ref = pointer[field]
            capture(name + suffix, ref['path'], ref['sha256'])
    bounds = json.loads((DEST / 'phase3_bounds.json').read_text())
    ref = bounds['best_observed_TEST_diagnostic']
    capture('best_decision_diagnostic.json', ref['path'], ref['sha256'])
    evidence = {
        'phase3_final_interpretation.json': P3 / 'analysis/FINAL_INTERPRETATION_V1.json',
        'phase3_handoff.md': P3 / 'CURRENT_HANDOFF.md',
        'phase3_window_acceptance.json': P3 / 'analysis/WINDOW_SUPPLEMENTS_ACCEPTANCE_V1.json',
        'phase3_common_final_fit.json': P3 / 'common_final_fit/INDEPENDENT_AUDIT.json',
        'phase3_expert_study.json': P3 / 'expert_comparison/INDEPENDENT_AUDIT_V2.json',
        'phase3_expert_protocol.json': P3 / 'expert_comparison/PROTOCOL_AMENDMENT_V2.json',
        'phase3_expert_extension.json': P3 / 'expert_comparison/IDLE_CAPACITY_EXTENSION_PROTOCOL.json',
        'phase3_joint_evidence.json': P3 / 'joint_evidence/INDEPENDENT_AUDIT.json',
        'phase3_tune_review.json': P3 / 'analysis/TUNE_REVIEW_LATEST.json',
        'phase3_E_acceptance.json': P3 / 'analysis/RICH_SCENE_E_V1_FULL_TRAIN_ACCEPTANCE_V1.json',
        'late8_final_tune.json': P3 / 'runs/training/B6_P3_D_A11_LATE8_v1/validation/step004023/SUMMARY.json',
    }
    publication_shas = {r['path']: r['sha256'] for r in pub['sources']}
    for name, path in evidence.items():
        capture(name, path, publication_shas.get(str(path)))
    status = []
    waves = ['CORE_A_V1', 'JOINT_BJ_V1', 'HEAD_C_V1', 'REPEAT_LOSS_V1', 'JOINT_READ_D_V1', 'RICH_SCENE_E_V1']
    for wave in waves:
        manifest = json.loads((TASK / 'sources' / (wave + '.json')).read_text())
        for row in manifest['variants']:
            complete = Path(row['root']) / 'COMPLETE.json'
            record = capture(row['name'] + '_COMPLETE.json', complete)
            status.append(dict(wave=wave, name=row['name'], training_complete=True,
                               root=row['root'], completion_status=record.get('status')))
    (DEST / 'TRAINING_SNAPSHOT.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
    result = dict(captured_at=datetime.now(timezone.utc).isoformat(),
                  mode='completed_existing_sources_only',
                  no_experiment_or_monitor_operations=True,
                  completion_evidence_time=closed['time'], sources=items)
    (DEST / 'MANIFEST.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(dict(status='CAPTURED_FINAL_PHASE3', sources=len(items),
                          training_complete=len(status), captured_at=result['captured_at'])))


if __name__ == '__main__':
    main()
