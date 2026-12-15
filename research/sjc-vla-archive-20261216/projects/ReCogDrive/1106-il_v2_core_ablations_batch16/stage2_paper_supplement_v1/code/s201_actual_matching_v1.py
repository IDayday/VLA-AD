"""Actual native-G trajectories, same scorer recipe; no auxiliary model trained."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, str(B16 / 'frozen/train_v1'))


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return dict(path=str(path.resolve()), sha256=h.hexdigest())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def prepare():
    import numpy as np
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    feedback = read(baseline['feedback']['path'])
    assert ref(baseline['feedback']['path']) == baseline['feedback']
    source = np.load(feedback['arrays']['trajectories'], mmap_mode='r')
    assert source.shape == (115434, 33, 5, 8, 3)
    cfg = read(baseline['config']['path'])
    cfg.update(name='B16_S2_01_ACTUAL_FIXED_S20261027',
               workflow_root=str(ROOT / 'workflow'),
               feedback=baseline['feedback']['path'],
               source_baseline=ref(B16 / 'resources/NEW_BASELINE.json'),
               candidate_input='actual_original_G_trajectory_S0',
               auxiliary_not_used=True,
               actual_trajectory_labels='same five-noise mean components and marginal as frozen main',
               initialization='same native Nav1 scorer initialization; no auxiliary model needed')
    cfg.pop('engineering_recovery', None)
    cp = ROOT / 'configs/S2_01_ACTUAL_FIXED.json'
    save(cp, cfg)
    folder = ROOT / 'workflow/predictions' / cfg['name'] / 'formal'
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / 'ACTUAL_TRAJECTORIES.npz'
    values = np.asarray(source[:, :, 0], dtype=np.float32)
    assert np.isfinite(values).all()
    np.savez(target, indices=np.arange(115434, dtype=np.int64), trajectories=values)
    actual = np.load(target)
    for start in range(0, 115434, 1024):
        assert np.array_equal(actual['trajectories'][start:start + 1024], source[start:start + 1024, :, 0])
    assert np.array_equal(actual['indices'], np.arange(115434))
    native = read(baseline['native_head_source']['path'])['weights']
    save(folder / 'COMPLETE.json', dict(
        status='COMPLETE_B16_S2_ACTUAL_G_INPUTS', scenes=115434,
        result=ref(target), model=native, engineering_only=False,
        uses_actual_trajectories_as_input=True, auxiliary_not_loaded=True,
        source_feedback=baseline['feedback'], source_array=ref(feedback['arrays']['trajectories']),
        full_array_S0_bit_exact=True, candidate_count=33,
        coordinate_units='native G output x/y metres and yaw radians; same as A trajectory output',
        selection='S0 inputs; one scene-fixed expert for S0-S4',
    ))
    save(ROOT / 'resources/S2_01_PREPARED_V1.json', dict(
        status='READY_B16_S2_ACTUAL_MATCHED_SCORER', config=ref(cp),
        actual_inputs=ref(folder / 'COMPLETE.json'), same_feedback_as_frozen_main=True,
        no_new_G_or_A_training=True, Oracle_unchanged=True,
    ))
    print('S2_01_ACTUAL_INPUTS_READY', flush=True)


def smoke():
    import socket
    import numpy as np
    import torch
    import b13_common
    assert socket.gethostname().startswith('dsw-')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    b13_common.TASKROOT = ROOT
    b13_common.environment('S2_01_DSW', 'drivor')
    from b8s2_model_v1 import native_parts, KEYS
    torch.set_num_threads(1)
    torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = read(ROOT / 'configs/S2_01_ACTUAL_FIXED.json')
    prediction = read(ROOT / 'workflow/predictions' / cfg['name'] / 'formal/COMPLETE.json')
    z = np.load(prediction['result']['path'])
    meta = read(b13_common.NV / 'resources/DATA.json')
    ids = np.asarray(meta['indices']['TRAIN'][:4])
    parts, _ = native_parts()
    parts.cuda().eval().requires_grad_(False)
    parts['attention'].requires_grad_(True)
    parts['heads'].requires_grad_(True)
    def digest(module):
        h = hashlib.sha256()
        for k, v in sorted(module.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    frozen = {k: digest(parts[k]) for k in ['position', 'ego']}
    inputs = torch.tensor(z['trajectories'][ids], device='cuda')
    query = parts['position'](inputs.flatten(2)).detach()
    cache = b13_common.W / '1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1'
    scene = torch.tensor(np.array(np.load(cache / 'scene.npy', mmap_mode='r')[ids, :16]), device='cuda')
    ego = torch.tensor(np.array(np.load(cache / 'ego.npy', mmap_mode='r')[ids]), device='cuda')
    tokens = parts['attention'](query, scene) + ego
    logits = torch.stack([parts['heads'][k](tokens).squeeze(-1) for k in KEYS], -1)
    feedback = read(cfg['feedback'])
    target = torch.tensor(np.array(np.load(feedback['arrays']['components'], mmap_mode='r')[ids].mean(2)), device='cuda', dtype=torch.float32)
    assert logits.shape == (4, 33, 6) and torch.isfinite(logits).all()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    loss.backward()
    parameters = list(parts['attention'].parameters()) + list(parts['heads'].parameters())
    gradient = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    assert gradient > 0 and frozen == {k: digest(parts[k]) for k in frozen}
    save(ROOT / 'resources/S2_01_DSW_GATE_V1.json', dict(
        status='PASS_B16_S2_ACTUAL_MATCHED_F_DSW', hostname=socket.gethostname(),
        config=ref(ROOT / 'configs/S2_01_ACTUAL_FIXED.json'),
        indices=ids.tolist(), query_shape=list(query.shape), logits_shape=list(logits.shape),
        loss=float(loss), gradient=float(gradient), frozen_hashes=frozen,
        actual_original_G_trajectories=True, same_native_front_scene=True,
        no_auxiliary_loaded=True, not_multicard_acceptance=True,
    ))
    print('S2_01_DSW_REAL_MODEL_GRADIENT_PASS', flush=True)


def real16_gate():
    cfg = read(ROOT / 'configs/S2_01_ACTUAL_FIXED.json')
    folder = ROOT / 'workflow/scorers' / cfg['name'] / 'real16'
    done = read(folder / 'COMPLETE.json')
    assert done['engineering_only']
    for epoch in range(1, 5):
        d = read(folder / f'epoch{epoch}/COMPLETE.json')
        assert d['distributed_world'] == 16 and d['all_rank_weights_equal']
        assert d['exposed'] == 128 and any(row['gradient'] > 0 for row in d['trace'])
    save(ROOT / 'resources/S2_01_REAL16_GATE_V1.json', dict(
        status='PASS_B16_S2_ACTUAL_MATCHED_F_REAL16', world=16, global_batch=64,
        same_rank_parameters=True, four_epochs_two_updates_each=True,
        source=ref(folder / 'COMPLETE.json'), not_formal_result=True))
    print('S2_01_REAL16_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'smoke', 'real16_gate'])
    globals()[parser.parse_args().action]()
