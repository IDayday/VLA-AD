"""Check the deployed Edge source and replay the policy from physically restricted observations."""
import argparse
import ast
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from checkpoint import TASK, checked, digest, now, read, save, verify
from native_cohorts import NAMES, REC
from native_optics_branches import EXTRA

VERSIONS = (*NAMES, *EXTRA)
EGO = ('token', 'timestamp', 'ego2global_translation', 'ego2global_rotation',
       'ego_dynamic_state', 'driving_command')
OPTICS = ('cam_intrinsic', 'sensor2lidar_rotation', 'distortion')


def sdk():
    project = TASK.parent
    upstream = project / 'public/tools/alpamayo2-edge'
    git = ['git', '-C', str(upstream)]
    revision = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    public = project / 'public/alpasim/src/driver/src/alpasim_driver/models'
    shared = project / 'public/models/Alpamayo2-Edge'
    base = checked(VERSIONS[0]) / 'policy'
    assets = read(base / 'assets.json')
    weights = {}
    for item in assets['files']:
        p = shared / item['name']
        if p.suffix == '.safetensors':
            sha = digest(p)
            assert sha == item['sha256'] and p.stat().st_size == item['size']
            weights[p.name] = sha
    assert weights
    sdk_files = sorted((base / 'runtime/alpamayo2_edge').rglob('*.py'))
    driver_files = sorted((base / 'runtime/alpasim_driver/models').rglob('*.py'))
    changed = []
    for f in sdk_files:
        rel = f.relative_to(base / 'runtime')
        assert f.read_bytes() == (upstream / 'src' / rel).read_bytes()
        if f.read_bytes() != subprocess.check_output(git + ['show', 'HEAD:src/' + rel.as_posix()]):
            changed.append(str(rel))
    assert changed == ['alpamayo2_edge/helper.py']
    for f in driver_files:
        assert f.read_bytes() == (public / f.relative_to(base / 'runtime/alpasim_driver/models')).read_bytes()
    summaries = {}
    for name in VERSIONS:
        version = verify(name)
        policy = checked(name) / 'policy'
        assert (policy / 'assets.json').read_bytes() == (base / 'assets.json').read_bytes()
        assert all(digest(policy / p.relative_to(base)) == digest(p) for p in sdk_files + driver_files)
        assert not any(p.suffix in ('.npz', '.pth', '.pt', '.safetensors', '.onnx') for p in policy.rglob('*'))
        config = read(policy / 'config.json')
        assert config['planner_contract'] == 'stock-edge-input-only-v1' and config['num_trajectory_samples'] == 1
        model, = [n for n in ast.parse((policy / 'observed.py').read_text()).body if isinstance(n, ast.ClassDef)]
        assert [n.name for n in model.body if isinstance(n, ast.FunctionDef)] == ['_prepare_sample']
        assert len(model.bases) == 1 and model.bases[0].id == 'Alpamayo2EdgeModel'
        entry = (policy / 'infer_edge.py').read_text()
        assert 'infer.trajectory(model.predict(infer.PredictionInput(**inputs,inference_seed=s)))' in entry
        summaries[name] = dict(archive=digest(checked(name) / 'CHECKPOINT.json'), parent=version['parent'],
                               entry_sha256=digest(policy / 'infer_edge.py'), adapter_sha256=digest(policy / 'observed.py'))
    save(REC / 'SDK.json', dict(utc=now(), status='verified', model_revision=assets['revision'], weights=weights,
         sdk_git_revision=revision, sdk_source_count=len(sdk_files), driver_model_source_count=len(driver_files),
         matched_local_sources=True, sdk_differences_from_git=changed,
         helper_change='Optional reuse of the same image processor instance in prepare_model_inputs.',
         overridden_driver_methods=['_prepare_sample'], sample_count=1, additional_weights=[], versions=summaries))


def causal(name):
    p = checked(name)
    verify(name)
    cfg = read(p / 'policy/config.json')
    views = ['CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_L2', 'CAM_R2']
    if cfg['geometry'] != 'wide':
        views.extend(['CAM_L1', 'CAM_R1'])
    root = TASK / 'work/native-causal' / name
    root.mkdir(exist_ok=True, parents=True)
    if np.__version__.startswith('1.'):
        sys.modules.setdefault('numpy._core.numeric', np.core.numeric)
    cases = []
    for c in read(p / 'manifests/smoke.json'):
        token = c['token']
        folder = root / token
        photos = folder / 'images'
        photos.mkdir(parents=True, exist_ok=True)
        frames = pickle.loads(Path(c['raw_path']).read_bytes())[c['frame_index'] - 3:c['frame_index'] + 1]
        assert len(frames) == 4 and frames[-1]['token'] == token
        minimal = []
        for i, frame in enumerate(frames):
            cams = {}
            for view in views:
                src = frame['cams'][view]
                original = Path(c['sensor_root']) / src['data_path']
                target = photos / f'{i}-{view}{original.suffix}'
                if not target.is_symlink():
                    target.symlink_to(original)
                assert target.resolve(strict=True) == original.resolve(strict=True)
                cams[view] = dict(data_path=target.name, **{k:src[k] for k in OPTICS})
            minimal.append(dict(cams=cams, **{k:frame[k] for k in EGO}))
        file = folder / 'four-frames.pkl'
        file.write_bytes(pickle.dumps(minimal, protocol=pickle.HIGHEST_PROTOCOL))
        cases.append(dict(token=token, frame_index=3, raw_path=str(file), sensor_root=str(photos)))
    loc = root / 'locators.json'
    save(loc, cases)
    out = root / 'predictions'
    subprocess.run([sys.executable, '-B', TASK/'code/checkpoint.py', 'run', name, loc, out],
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'), check=True)
    errors = []
    for c in cases:
        t = c['token']
        before = read(TASK/'work/smoke'/name/(t+'.json'))
        after = read(out/(t+'.json'))
        assert before['archive'] == after['archive'] == digest(p/'CHECKPOINT.json')
        assert after['manifest'] == digest(loc) and after['seeds'] == [20261121] and after['candidate_count'] == 1
        delta = np.array(after['plans']) - np.array(before['plans'])
        assert delta.shape == (1,8,3)
        errors.append(dict(token=t, max_xy_m=float(np.linalg.norm(delta[0,:,:2],axis=1).max()),
                           max_yaw_rad=float(abs(delta[0,:,2]).max())))
    assert all(e['max_xy_m'] < 2e-5 and e['max_yaw_rad'] < 2e-5 for e in errors)
    save(TASK/'records'/name/'causal-input-check.json', dict(status='accepted', utc=now(), archive=digest(p/'CHECKPOINT.json'),
        views=views, camera_fields=['data_path', *OPTICS], ego_fields=list(EGO), scenes=len(cases),
        rows_per_scene=4, seed=20261121, future_rows=0, metric_cache_locators=0, expert_trajectory_fields=0,
        prediction_manifest=digest(loc), cases=errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['sdk', 'causal'])
    parser.add_argument('versions', nargs='*', choices=(*VERSIONS, []))
    args = parser.parse_args()
    if args.operation == 'sdk':
        sdk()
    else:
        for name in args.versions or VERSIONS:
            causal(name)
