"""Hash-bound TRAIN state contract for the prospective fixed-generator study.

Qualification receipts identify exact reviewed observations, not a training-run
approval. A separate frozen experiment protocol is required for formal fits.
"""
import hashlib
import json
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_SHA256 = '0b84b325e5006902aa1cebf931f9f1d8e5b10d8e1be02386992e17ba49c68c7d'
CAMERAS = ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']
IDENTITY = ['key', 'token', 'noise_token', 'scene_id', 'parent_session', 'research_split', 'source_kind', 'stage_id']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def file_ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def verify_ref(ref, checked=None):
    assert set(ref) == {'path', 'sha256'}, 'Unexpected file-reference fields'
    path = Path(ref['path'])
    assert path.is_absolute() and path.is_file()
    assert isinstance(ref['sha256'], str) and len(ref['sha256']) == 64
    stamp = (str(path), ref['sha256'])
    if checked is None or stamp not in checked:
        assert sha256(path) == ref['sha256'], f'Changed input: {path}'
        if checked is not None:
            checked.add(stamp)
    return path


def load_verified_json(ref, checked=None):
    return json.loads(verify_ref(ref, checked).read_text())


def train_session(session):
    value = hashlib.sha256(('navhard-recovery-pilot-v1:' + session).encode()).hexdigest()
    return int(value[:8], 16) % 5 != 0


def keyed(records):
    result = {r['key']: r for r in records}
    assert len(result) == len(records), 'Duplicate record key'
    return result


def load_input_manifest(path):
    manifest = json.loads(Path(path).read_text())
    assert manifest['schema'] == 'c1_qualified_state_inputs_v1'
    assert manifest['status'] == 'exact_states_qualified'
    assert manifest['test_data_used'] is False and manifest['formal_training_approved'] is False
    records = manifest['records']
    assert 1 <= len(records) <= 512 and len(keyed(records)) == len(records)
    checked, receipts = set(), {}
    for record in records:
        ref = record['eligibility_receipt']
        rid = (ref['path'], ref['sha256'])
        if rid not in receipts:
            receipt = load_verified_json(ref, checked)
            assert receipt['schema'] == 'c1_state_eligibility_receipt_v1'
            assert receipt['status'] == 'passed_exact_states' and receipt['test_data_used'] is False
            assert receipt['formal_training_approved'] is False
            for review in receipt['reviews']:
                assert load_verified_json(review, checked)['correct'] is True
            assert receipt['reviews'], 'No independent qualification evidence'
            receipts[rid] = keyed(receipt['records'])
        bound = dict(record)
        bound.pop('eligibility_receipt')
        assert receipts[rid][record['key']] == bound, 'State differs from exact eligibility receipt'
        assert record['research_split'] == 'train' and train_session(record['parent_session'])
        assert record['scene_id'].startswith(record['parent_session'] + '_')
        assert record['official_navtrain_membership'] is True
        assert record['noise_token'] == record['source_train_token'], 'Use common per-parent diffusion noise across conditions'
        kind, offset = record['source_kind'], record['lateral_offset_m']
        assert kind in ['source_real', 'zero_render', 'shifted_render'] and math.isfinite(offset)
        assert record['stage_id'] == (0 if kind == 'source_real' else 1)
        assert (offset == 0) == (kind != 'shifted_render')
        assert abs(offset) <= 1.5
        if kind == 'source_real':
            assert record['token'] == record['source_train_token']
        else:
            assert record['token'].startswith(record['source_train_token'] + '__new_')
        qual = load_verified_json(record['qualification_summary'], checked)
        assert qual['status'] == 'passed' and qual['test_data_used'] is False
        q = keyed(qual['records'])[record['key']]
        assert q['metadata_teacher_qualified'] and q['research_split'] == 'train'
        assert q['parent_session'] == record['parent_session']
        assert q.get('scene_id', q.get('parent_scene_id')) == record['scene_id']
        if kind == 'source_real':
            assert q['source_kind'] == 'source_real' and q['source_train_token'] == record['source_train_token']
            assert record['sensor_root'] == q['sensor_root']
        else:
            assert q['newly_rendered'] is True and q['test_data_used'] is False
            assert q['lateral_offset_m'] == offset
            assert record['token'] == record['source_train_token'] + '__new_' + q['condition']
        for name in ['metadata_path', 'context_path', 'teacher_path']:
            assert q[name] == record[name]
        gate = load_verified_json(record['map_gate'], checked)
        assert gate['schema_version'] == 3 and gate['test_data_used'] is False
        assert keyed(gate['records']).keys() == keyed(qual['records']).keys(), 'Map ledger must retain every qualification condition'
        expected_status = 'passed' if all(r['passed'] for r in gate['records']) else 'rejected_signal_control_or_teacher'
        assert gate['status'] == expected_status
        assert Path(gate['source_qualification']).resolve() == Path(record['qualification_summary']['path']).resolve()
        assert gate['source_qualification_sha256'] == record['qualification_summary']['sha256']
        # A failed TRAIN condition remains in the batch ledger. It does not
        # invalidate other exact qualified states; the paired-pool builder
        # separately requires both signs at each amplitude.
        selected_gate = keyed(gate['records'])[record['key']]
        assert selected_gate['passed'] is True
        assert selected_gate['target_producing_rollout_10hz_check']['passed'] is True
        assert selected_gate['canonical_scored_rollout_10hz_check']['passed'] is True
        assert set(selected_gate['source_checks']) == {'current_through_future', 'history_through_future'}
        assert all(c['passed'] is True for c in selected_gate['source_checks'].values())
        causal = load_verified_json(record['causal_gate'], checked)
        assert causal['status'] == 'passed' and causal['test_data_used'] is False
        assert Path(causal['source_qualification']).resolve() == Path(record['qualification_summary']['path']).resolve()
        assert causal['source_qualification_sha256'] == record['qualification_summary']['sha256']
        c = keyed(causal['records'])[record['key']]
        assert c['status'] == 'passed' and c['complete_vs_history_equal'] and c['poisoned_future_equal']
        files = {f['path']: f for f in record['input_files']}
        assert len(files) == len(record['input_files'])
        for f in files.values():
            verify_ref(f, checked)
        assert all(record[k] in files for k in ['metadata_path', 'context_path', 'teacher_path'])
        assert q['source_path'] in files
        source = pickle.load(open(q['source_path'], 'rb'))['metadata']
        assert source['nuplan_lidar_pc_tokens'][3] == record['source_train_token']
        frames = pickle.load(open(record['metadata_path'], 'rb'))
        assert len(frames) == 12 and frames[3]['token'] == record['token']
        image_paths = {str((Path(record['sensor_root']) / frame['cams'][cam]['data_path']).resolve())
                       for frame in frames[:4] for cam in CAMERAS}
        assert image_paths <= set(files), 'Every reviewed history image must be hash-bound'
    return manifest


def verify_cached_identity(record, data, manifest_sha256):
    assert all(data[k] == record[k] for k in IDENTITY)
    assert data['input_manifest_sha256'] == manifest_sha256
    assert data['release_checkpoint_sha256'] == RELEASE_SHA256

