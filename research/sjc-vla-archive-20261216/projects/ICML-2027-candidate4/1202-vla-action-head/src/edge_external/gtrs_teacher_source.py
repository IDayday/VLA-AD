"""Freeze a small, training-only GTRS behavior comparison and export author top-one poses."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np

TASK = Path(__file__).resolve().parents[2]
OUT = TASK / 'runtime/edge-external/gtrs-teacher'
G2 = TASK / 'runtime/edge-expert-distill'
OFFSETS = TASK / 'runtime/edge-source-recovery'
DRIVOR = TASK / 'runtime/public_planner_teacher/TRAIN-v1'
ENGINE = TASK / 'runtime/navsafe_senior_ppu/engine/NavSafe-infty'
TRAIN = TASK / 'runtime/raw_vlm_causal_v1/TRAIN'
WEIGHT = 'gtrs_dense_vov_sim_expert_navhard.ckpt'
VOCAB = '16384.npy'
FRONT = ('CAM_L0', 'CAM_F0', 'CAM_R0')
CAMS = (*FRONT, 'CAM_B0')
DRIVOR_SHA = '0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d'
ASSETS = {
    WEIGHT: (332348155, 'badcf3e7c3e2ecc1d7ecb9fc744c78420c368f96e47b89d1681ade7833cd5e57'),
    VOCAB: (7864448, 'e8c29cfc25add59ae8b64769a4554c6518878726178c0bd889fc8518ebe1261d'),
}


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix('.pending.json')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def order(value):
    return hashlib.sha256(f'gtrs-train-source-20261205:{value}'.encode()).hexdigest()


def verify(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Input identity changed: {path}')


def download_receipt():
    for name, (size, sha) in ASSETS.items():
        path = OUT / 'weights' / name
        verify(path, sha)
        if path.stat().st_size != size:
            raise ValueError(f'Released size changed: {name}')
    write(OUT / 'download-receipt.json', {
        'recorded_utc': utc(),
        'route': 'DMIT-HY2',
        'route_approval': 'Previously authorized senior America DMIT HY2 port-hopping path; the local alias passed its fixed-route HTTPS preflight.',
        'scope': 'Only the explicit net-run commands; global proxy selection untouched.',
        'preflight_command': '/mnt/workspace/net-run DMIT-HY2 --check',
        'download_sources': {
            WEIGHT: f'https://huggingface.co/datasets/OpenDriveLab/SimScale/resolve/97db3f9/SimScale_ckpts/GTRS_Dense/{WEIGHT}',
            VOCAB: 'https://raw.githubusercontent.com/OpenDriveLab/SimScale/e7eb8a0ef3bcc41e86ccfdf4d0e5c9bb4a5826a1/traj_final/16384.npy',
        },
        'files': {name: dict(bytes=size, sha256=sha) for name, (size, sha) in ASSETS.items()},
        'new_payload_bytes': sum(size for size, _ in ASSETS.values()),
        'previous_ledger_payload_bytes': 2857168977,
        'cap_bytes': 500000000000,
        'datasets_downloaded': 0,
    })


@lru_cache(maxsize=2)
def frames(path):
    with Path(path).open('rb') as handle:
        return pickle.load(handle)


def frame(row):
    source = frames(row['raw_path'])
    index = row['frame_index']
    if index < 3 or source[index]['token'] != row['token']:
        raise ValueError(f'Unexpected training frame {row["token"]}')
    return source[index]


def image_paths(row, required=CAMS):
    current = frame(row)
    paths = {}
    for key in required:
        if not (spec := current['cams'].get(key)):
            raise FileNotFoundError(f'{row["token"]} {key}')
        relative = Path(spec['data_path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid sensor-relative camera path')
        path = Path(row['sensor_root']) / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[key] = path
    return paths


def bind(row):
    state = frame(row)
    return {**row, 'camera_sha256': {k: digest(p) for k, p in image_paths(row).items()},
            'ego_velocity_acceleration': np.asarray(state['ego_dynamic_state']).tolist(),
            'command': np.asarray(state['driving_command']).tolist(), 'time_us': int(state['timestamp'])}


def plan():
    output = OUT / 'source-roster.json'
    if output.exists():
        raise FileExistsError(output)
    source = G2 / 'source-roster.json'
    offset_source = OFFSETS / 'rosters/fit.json'
    verify(source, read(G2 / 'roster-verified.json')['roster'])
    verify(offset_source, read(OFFSETS / 'rosters/fit-accepted.json')['roster'])
    native = read(DRIVOR / 'complete.json')
    if native['status'] != 'EXACT_FULL_TRAIN_EXPORT' or native['rows'] != 85813 or native['checkpoint_sha256'] != DRIVOR_SHA:
        raise ValueError('Exact DrivoR-85k TRAIN export unavailable')
    real = []
    used = set()
    for row in sorted(read(source), key=lambda row: order(row['token'])):
        recording = str(Path(row['raw_path']).stem.rsplit('_', 2)[0])
        if recording not in used:
            try:
                real.append(dict(bind(row), recording=recording))
            except FileNotFoundError:
                continue
            used.add(recording)
            if len(real) == 24:
                break
    offsets = read(offset_source)
    breaks = np.quantile([r['offset_m'] for r in offsets], [.25, .5, .75])
    targets = [3, 3, 3, 3]
    simulated = []
    used = set()
    for i, row in sorted(enumerate(offsets), key=lambda item: order(item[1]['child'])):
        band = int(np.searchsorted(breaks, row['offset_m'], side='right'))
        if not targets[band] or row['recording'] in used:
            continue
        try:
            clean, moved = bind(row['clean']), bind(row['moved'])
        except FileNotFoundError:
            continue
        if [clean['camera_sha256']['CAM_F0'], moved['camera_sha256']['CAM_F0']] != row['front_sha']:
            raise ValueError('Changed offset source cameras')
        simulated.append(dict(row, clean=clean, moved=moved, capture_index=i, offset_band=band))
        targets[band] -= 1
        used.add(row['recording'])
        if not any(targets):
            break
    if len(real) != 24 or len(simulated) != 12:
        raise ValueError(f'Incomplete source panels: {len(real)}, {len(simulated)}')
    write(output, {'frozen_utc': utc(), 'split': 'TRAIN', 'real': real, 'simscale_offset_pairs': simulated,
                   'offset_quantiles_m': breaks.tolist(), 'original_roster_sha256': digest(source),
                   'offset_roster_sha256': digest(offset_source), 'drivor_receipt_sha256': digest(DRIVOR / 'complete.json'),
                   'recipe': 'Each distinct recording chosen by hash, three offset cases in each source quartile; images, time, command and current ego state locked before inference.'})


def load_teacher(device):
    import torch

    sys.path.insert(0, str(ENGINE))
    from navsafe.modelzoo.navsim.gtrs_dense.hydra_config import HydraConfig
    from navsafe.modelzoo.navsim.gtrs_dense.hydra_model import HydraModel

    for name, (_, sha) in ASSETS.items():
        verify(OUT / 'weights' / name, sha)
    checkpoint = OUT / 'weights' / WEIGHT
    if torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint):
        raise ValueError('Checkpoint needs globals outside the weights-only loader')
    raw = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
    clean = {key.removeprefix('agent.model.'): value for key, value in raw.items()
             if 'model._trajectory_head.vocab' not in key}
    vocabulary = OUT / 'weights' / VOCAB
    menu = np.load(vocabulary, allow_pickle=False)
    if clean['_status_encoding.weight'].shape[1] != 8 or 'downscale_layer.weight' not in clean or menu.shape != (16384, 40, 3):
        raise ValueError('Released checkpoint must be the eight-state, VoV, 16k variant')
    config = HydraConfig(vocab_path=str(vocabulary), vocab_size=16384, lidar_seq_len=4, sigma=.5,
                         trajectory_imi_weight=1., progress_weight=2., vocab_dropout=True, normalize_vocab_pos=True,
                         camera_width=2048, camera_height=512, img_vert_anchors=16, img_horz_anchors=64,
                         backbone_type='vov', bkb_path='')
    if config.use_back_view or config.num_ego_status != 1:
        raise ValueError('Author feature binding changed')
    model = HydraModel(config)
    missing, unexpected = model.load_state_dict(clean, strict=False)
    if set(missing) - {'_trajectory_head.vocab'} or set(unexpected) - {'_query_embedding.weight'}:
        raise ValueError(f'Unexpected checkpoint state: {missing=!r}, {unexpected=!r}')
    source_file = Path(sys.modules[HydraModel.__module__].__file__)
    return model.to(device).eval(), menu, {'missing_keys': list(missing), 'unused_keys': list(unexpected),
                                          'loaded_tensors': len(clean) - len(unexpected), 'device': device,
                                          'torch': torch.__version__, 'vendored_model_sha256': digest(source_file)}


def infer(row, model, menu, device):
    import cv2
    from PIL import Image
    import torch

    images = []
    paths = image_paths(row, required=FRONT)
    for key in FRONT:
        if 'camera_sha256' in row:
            verify(paths[key], row['camera_sha256'][key])
        with Image.open(paths[key]) as handle:
            image = np.asarray(handle.convert('RGB'))
        if image.shape != (1080, 1920, 3):
            raise ValueError(f'Author raw camera layout changed {key}: {image.shape}')
        images.append(image[28:-28] if key == 'CAM_F0' else image[28:-28, 416:-416])
    camera = cv2.resize(np.concatenate(images, axis=1), (2048, 512))
    camera = torch.from_numpy(np.ascontiguousarray(camera.transpose(2, 0, 1))).to(torch.float32).div_(255.)
    raw = frame(row)
    command = raw['driving_command']
    dynamics = raw['ego_dynamic_state']
    if 'command' in row and (list(command) != row['command'] or list(dynamics) != row['ego_velocity_acceleration']):
        raise ValueError('Frozen author ego state changed')
    state = np.asarray([*command, *dynamics], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError('Incomplete author ego state')
    data = {'camera_feature': camera[None].to(device), 'status_feature': [torch.from_numpy(state)[None].to(device)]}
    with torch.inference_mode():
        output = model(data)
    selected = int(output['selected_indices'][0].item())
    prediction = output['trajectory'][0].cpu().numpy()
    if not np.array_equal(prediction, menu[selected]) or not np.isfinite(prediction).all():
        raise ValueError('Unreproducible 4 s author top-one prediction')
    return prediction, selected


def export(device, one):
    import torch

    torch.set_num_threads(8)
    path = OUT / 'source-roster.json'
    panel = read(path)
    rows = panel['real'] + [r[stream] for r in panel['simscale_offset_pairs'] for stream in ('clean', 'moved')]
    model, vocab, identity = load_teacher(device)
    if one:
        rows = rows[:1]
    directory = OUT / ('one-frame' if one else 'top-one')
    directory.mkdir(exist_ok=True)
    pred, indices = [], []
    for i, row in enumerate(rows):
        start = monotonic()
        output, index = infer(row, model, vocab, device)
        pred.append(output)
        indices.append(index)
        print(i + 1, row['token'], index, round(monotonic() - start, 2), flush=True)
    file = directory / 'poses.npz'
    full = np.stack(pred)
    np.savez(file, tokens=np.array([r['token'] for r in rows]), poses_10hz=full, poses=full[:, 4::5, :],
             selected_indices=np.array(indices))
    write(directory / 'complete.json', {'source': digest(path), 'poses_sha256': digest(file), 'rows': len(rows),
          'torch_load': 'safe weights-only', 'identity': identity, 'completed_utc': utc()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('receipt', 'plan', 'smoke', 'export'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if args.action == 'receipt':
        download_receipt()
    elif args.action == 'plan':
        plan()
    else:
        export(args.device, args.action == 'smoke')
