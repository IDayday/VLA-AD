"""Development-only StreetWorld A-B-A visual probe; no training samples."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

from streetworld_egl_guard import install

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'operations/streetworld_0071_nosky_probe_20261126/results'
ARCHIVE = ROOT / 'data/streetworld/nuscenes/0071.npz'
EXPECTED_SHA = 'b7d84424a674db4994805d1d025e68dd0b0278839ee31b40a5575879ffdbf415'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    digest = hashlib.sha256()
    with ARCHIVE.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != EXPECTED_SHA:
        raise RuntimeError('archive hash mismatch')
    guard = install(1, 'GPU-c976d64e-44ea-d8bd-a026-d1c1f14d4db6', '0000:16:00.0')
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA must not be initialized before memory cap')
    from cuda import cuda, cudart
    rc, = cuda.cuInit(0)
    if int(rc) != 0: raise RuntimeError(f'CUDA driver init: {rc}')
    rc, context = cuda.cuCtxGetCurrent()
    if int(rc) != 0 or int(context) != 0: raise RuntimeError('unexpected CUDA context before device identity check')
    rc, raw_pci = cudart.cudaDeviceGetPCIBusId(64, 0)
    pci = raw_pci.split(b'\0', 1)[0].decode('ascii').lower()
    if int(rc) != 0 or pci != '0000:16:00.0': raise RuntimeError(f'CUDA device identity mismatch: {rc}, {pci}')
    torch.cuda.set_per_process_memory_fraction(8 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    from st_renderer import SimulatorInterface
    sim = SimulatorInterface('nuscenes', root=ARCHIVE.parent)
    sim.load_metadata('0071')
    meta = sim.scene_data['0071']
    camera = meta.cameras['FRONT']
    K = torch.tensor(camera['K'], dtype=torch.float32)
    e2c = torch.tensor(camera['ego2camera'], dtype=torch.float32)
    # Development-only deterministic screening by projected actor center.
    options = []
    for t in [12257605]:  # raw CAM_FRONT timestamp 1533153558512404 minus verified source offset 1533153546254799 us
        try:
            w2c = e2c @ torch.linalg.inv(meta.ego_poses.get_transform(t))
        except ValueError:
            continue
        for identifier, box in meta.bounding_boxes.items():
            if box.object_type != 'rigid' or not box.first_timestamp <= t <= box.last_timestamp:
                continue
            point = w2c @ box.get_transform(t)[:, 3]
            if not 5 < point[2].item() < 35:
                continue
            uvw = K @ point[:3]
            u, v = (uvw[:2] / uvw[2]).tolist()
            if 0.2 * camera['W'] < u < 0.8 * camera['W'] and 0.2 * camera['H'] < v < 0.8 * camera['H']:
                options.append((float(point[2]), t, identifier, u, v))
    if not options:
        raise RuntimeError('no projected candidate')
    _, timestamp, actor, u, v = min(options)
    poses = {k: b.get_transform(timestamp) for k, b in meta.bounding_boxes.items()
             if b.first_timestamp <= timestamp <= b.last_timestamp}
    w2c = e2c @ torch.linalg.inv(meta.ego_poses.get_transform(timestamp))
    # Half-resolution calibrated camera; rendering here tests pixels, not physics.
    K = K.clone(); K[:2] *= 0.5
    H, W = camera['H'] // 2, camera['W'] // 2
    meta.map_id = None  # render-only, no map/controller/physics is claimed
    original_load = torch.load
    def safe_load(*args, **kwargs):
        kwargs['weights_only'] = True
        with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype('float64')), type(np.dtype('float32')), type(np.dtype('int64'))]):
            return original_load(*args, **kwargs)
    try:
        torch.cuda.synchronize()
        load_start = time.monotonic()
        try:
            torch.load = safe_load
            sim.load_model('0071')
        finally:
            torch.load = original_load
        torch.cuda.synchronize()
        load_seconds = time.monotonic() - load_start
        shifted = {k: p.clone() for k, p in poses.items()}
        # Move selected actor along camera horizontal axis in world coordinates.
        shifted[actor][:3, 3] += 2.0 * w2c[:3, :3].T[:, 0]
        images = []; render_seconds = {}
        no_actor = {k: v for k, v in poses.items() if k != actor}
        for label, p in [('A', poses), ('B', shifted), ('actor_removed', no_actor), ('background_only', {}), ('A_repeat', poses)]:
            sim.update_scene(timestamp, p)
            torch.cuda.synchronize(); frame_start = time.monotonic()
            image = sim.render(K=K[None], H=[H], W=[W], extrinsics=w2c[None])[0]
            torch.cuda.synchronize(); render_seconds[label] = time.monotonic() - frame_start
            if image.shape != (H, W, 3) or image.dtype != np.uint8 or not np.any(image):
                raise RuntimeError(f'invalid {label} image')
            Image.fromarray(image).save(OUT / (label + '.png'))
            images.append(image)
        diff = np.abs(images[0].astype(np.int16) - images[1].astype(np.int16))
        removal = np.abs(images[0].astype(np.int16) - images[2].astype(np.int16))
        repeat = np.abs(images[0].astype(np.int16) - images[4].astype(np.int16))
        if not (diff > 0).any() or repeat.max() != 0:
            raise RuntimeError('A-B-A visual smoke failed: no B change or non-identical A')
        # Repeat the previously observed ghost case in this same loaded scene,
        # removing only that exact independent asset, then restoring it.
        old_t = 18000000
        old_actor = 'cbbc0dcf78f64d39ad57542f3edb5938'
        old_w2c = e2c @ torch.linalg.inv(meta.ego_poses.get_transform(old_t))
        old_poses = {k: b.get_transform(old_t) for k, b in meta.bounding_boxes.items()
                     if b.first_timestamp <= old_t <= b.last_timestamp}
        assert old_actor in old_poses
        old_removed = {k: v for k, v in old_poses.items() if k != old_actor}
        old_images = []
        for label, p in [('old_A', old_poses), ('old_actor_removed', old_removed), ('old_background_only', {}), ('old_A_repeat', old_poses)]:
            sim.update_scene(old_t, p)
            torch.cuda.synchronize(); frame_start = time.monotonic()
            im = sim.render(K=K[None], H=[H], W=[W], extrinsics=old_w2c[None])[0]
            torch.cuda.synchronize(); render_seconds[label] = time.monotonic() - frame_start
            if im.shape != (H,W,3) or im.dtype != np.uint8 or not np.any(im):
                raise RuntimeError(f'invalid {label} image')
            Image.fromarray(im).save(OUT / (label + '.png'))
            old_images.append(im)
        old_repeat = np.abs(old_images[0].astype(np.int16)-old_images[3].astype(np.int16))
        if old_repeat.max() != 0: raise RuntimeError('old case repeat differs')
        old_removal = np.abs(old_images[0].astype(np.int16)-old_images[1].astype(np.int16))
        original_A = np.asarray(Image.open(ROOT / 'operations/streetworld_0071_visual_probe_v2_20261126/results/A.png').convert('RGB'))
        old_previous_diff = np.abs(old_images[0].astype(np.int16)-original_A.astype(np.int16))
        # With all dynamic assets absent, suppress sky contribution transiently;
        # a residual still visible here comes from background Gaussian rendering.
        sky = sim.scene_model.sky_cubemap
        del sim.scene_model.sky_cubemap
        try:
            for label, t, view in [('anchor_background_without_sky', timestamp, w2c),
                                   ('old_background_without_sky', old_t, old_w2c)]:
                sim.update_scene(t, {})
                torch.cuda.synchronize(); frame_start = time.monotonic()
                no_sky = sim.render(K=K[None], H=[H], W=[W], extrinsics=view[None])[0]
                torch.cuda.synchronize(); render_seconds[label] = time.monotonic()-frame_start
                if no_sky.shape != (H,W,3) or no_sky.dtype != np.uint8 or not np.any(no_sky):
                    raise RuntimeError(f'invalid {label} image')
                Image.fromarray(no_sky).save(OUT / (label+'.png'))
        finally:
            sim.scene_model.sky_cubemap = sky
        for label,t,view,reference in [('anchor_sky_restored',timestamp,w2c,images[3]),
                                       ('old_sky_restored',old_t,old_w2c,old_images[2])]:
            sim.update_scene(t,{})
            torch.cuda.synchronize(); frame_start = time.monotonic()
            restored = sim.render(K=K[None], H=[H], W=[W], extrinsics=view[None])[0]
            torch.cuda.synchronize(); render_seconds[label] = time.monotonic()-frame_start
            if np.max(np.abs(restored.astype(np.int16)-reference.astype(np.int16))) != 0:
                raise RuntimeError(f'{label} did not reproduce the background-only image')
            Image.fromarray(restored).save(OUT / (label+'.png'))
        result = {'status': 'rendered_visual_probe_only', 'accepted_for_training': False,
                  'navhard_test_data_used': False, 'archive_sha256': digest.hexdigest(),
                  'device_guard': guard, 'cuda_visible_device_0_pci':pci, 'camera': 'FRONT', 'size_wh': [W,H],
                  'timestamp_us_relative': timestamp, 'actor_id': actor, 'projected_center_original_pixels': [u,v],
                  'active_dynamic_count': len(poses), 'shift_camera_horizontal_m': 2.0,
                  'model_load_seconds':load_seconds, 'render_seconds_by_frame':render_seconds,
                  'changed_pixels_any_channel': int((diff > 0).any(axis=2).sum()),
                  'actor_removal_changed_pixels_any_channel': int((removal > 0).any(axis=2).sum()),
                  'background_only_available': True, 'sky_restoration_max_abs_diff':0,
                  'old_ghost_case': {'timestamp_us_relative':old_t,'actor_id':old_actor,
                      'actor_removal_changed_pixels_any_channel':int((old_removal > 0).any(axis=2).sum()),
                      'repeat_max_abs_diff':int(old_repeat.max()),'previous_A_max_abs_diff':int(old_previous_diff.max())},
                  'repeat_max_abs_diff': int(repeat.max()), 'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'wall_seconds': time.monotonic()-start,
                  'scope': 'scene-0071 same raw-image timestamp as exploratory HUGSIM frame 144 alignment; HUGSIM exact pose/time unverified, fixed ego and moved one actor; not physical, identity proof or training qualification'}
    finally:
        if hasattr(sim, 'scene_model'):
            sim.close()
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
