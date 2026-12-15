"""Check real camera projection, native vision features and the three action-head arms."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from vlm_prefix import TASK, configure_runtime


def check_projection(out, panel, indices):
    import cv2
    from PIL import Image, ImageDraw
    import torch

    from spatial_vlm import camera_pixels, observed_camera
    from tracking_geometry import COARSE_STEPS, TrackingLookup, load_vocabulary

    table = TrackingLookup(TASK / 'cache/tracking-native-v22')
    vocabulary = load_vocabulary()
    details, paths, calibrations = [], [], []
    for index in indices:
        image_path, calibration = observed_camera(panel.rows[index])
        with Image.open(image_path) as opened:
            image = opened.convert('RGB')
        _, aux = panel.baseline_features(index)
        target_distance = np.clip(float(aux[16]) * 4., 12., 36.)
        goal = np.asarray([[target_distance, 4.], [target_distance, 0.], [target_distance, -4.]])
        path_ids = ((vocabulary[:, None, -1, :2] - goal[None]) ** 2).sum(-1).argmin(axis=0)
        paths_xy = table.query(float(aux[16]), float(aux[18]), path_ids, COARSE_STEPS)[..., :2]
        array = paths_xy
        packed = torch.from_numpy(calibration[None])
        pixels, visible, depth = (value[0].numpy() for value in camera_pixels(torch.from_numpy(array[None]), packed))
        expected, _ = cv2.projectPoints(
            np.column_stack((array.reshape(-1, 2), np.zeros(array.size//2))),
            cv2.Rodrigues(calibration[:9].reshape(3, 3).astype(np.float64))[0],
            calibration[9:12].astype(np.float64), calibration[12:21].reshape(3, 3).astype(np.float64),
            calibration[21:26].astype(np.float64))
        expected = expected.reshape(*array.shape)
        error = np.max(np.abs(expected[visible] - pixels[visible]))
        sample_points = torch.tensor([[[0.,0.], [12.,0.], [12.,1.], [12.,-1.], [6.,20.], [-1.,0.]]])
        sanity, sanity_valid, sanity_depth = camera_pixels(sample_points, packed)
        valid = sanity_valid[0].tolist()
        uv = sanity[0].tolist()
        if error > .002 or valid != [False, True, True, True, False, False] or not uv[2][0] < uv[1][0] < uv[3][0]:
            raise ValueError(f'Unexpected reference projection at {panel.tokens[index]}: {error}, {valid}, {uv}')
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for x in range(1, 32):
            draw.line((x*width/32, 0, x*width/32, height), fill=(105,105,105), width=1)
        for y in range(1, 16):
            draw.line((0, y*height/16, width, y*height/16), fill=(105,105,105), width=1)
        for color, path, mask in zip(('#e9ff5b','#4ae6ff','#fc769f'), pixels, visible, strict=True):
            for i, (u, v) in enumerate(path):
                if not mask[i]:
                    continue
                if i and mask[i-1]:
                    draw.line([tuple(path[i-1]), (u, v)], fill=color, width=4)
                draw.ellipse((u-5,v-5,u+5,v+5), fill=color, outline='#1b2026', width=1)
                draw.text((u+7,v), str((i+1)*.5), fill=color, stroke_width=1, stroke_fill='#141621')
        token = panel.tokens[index]
        overlay = out / f'spatial_vlm-{token}.jpg'
        draw.rectangle((11,11,598,51), fill='#101620')
        draw.text((20,24), f'{token} | Left: yellow   Straight: cyan   Right: pink   (seconds)', fill='#f2f6ff')
        image.save(overlay, quality=88)
        details.append({'token': token, 'image': str(image_path), 'size': list(image.size),
                        'source_overlay': overlay.name, 'cv2_max_visible_pixel_error': float(error),
                        'ego_left_projects_left': True, 'behind_and_offscreen_excluded': True,
                        'valid_counts': visible.sum(1).tolist(), 'candidate_ids': path_ids.tolist(),
                        'depth_test_samples': sanity_depth[0].tolist()})
        paths.append(image_path)
        calibrations.append(calibration)
    return details, paths, np.stack(calibrations)


def train_check(out, panel, indices, paths, calibration):
    import torch

    from action_head import HeadConfig
    from spatial_vlm import SpatialEncoder, camera_pixels
    from spatial_vlm_head import MODES, SpatialActionHead, SpatialFrame
    from train_head import seeded

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')
    torch.cuda.set_device(0)
    start = time.monotonic()
    encoder = SpatialEncoder(device)
    load_s = time.monotonic() - start
    grids, observed_layouts, trace_seconds = [], [], []
    for path in paths:
        start = time.monotonic()
        grid, layout = encoder.encode(path)
        trace_seconds.append(time.monotonic()-start)
        grids.append(grid)
        observed_layouts.append(layout)
    vision = np.stack(grids)
    if not np.isfinite(vision).all() or not np.all(vision.std(axis=(1,2,3), dtype=np.float32) > 0):
        raise ValueError('Invalid or invariant native spatial patch features')
    if all(np.array_equal(vision[0], grid) for grid in vision[1:]):
        raise ValueError('Native visual tower did not vary across real images')
    np.save(out/'spatial_vlm-visual-grid.npy', vision)
    vision_peak = torch.cuda.max_memory_allocated()
    del encoder
    torch.cuda.reset_peak_memory_stats(0)
    prefix, aux = panel.baseline_features(indices)
    labels, metrics = panel.supervision(indices)
    to_device = lambda value: torch.from_numpy(value).to(device)
    features = SpatialFrame(to_device(prefix), to_device(vision), to_device(calibration))
    aux, labels, metrics = (to_device(value) for value in (aux, labels, metrics))
    arms = {}
    for mode in MODES:
        seeded(1202)
        model = SpatialActionHead(HeadConfig(), TASK/'cache/cells256.npz', TASK/'cache/tracking-native-v22', device, mode)
        optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
        times = []
        for step in range(5):
            torch.cuda.synchronize()
            start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = model.losses(features, aux, labels, metrics)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            times.append(time.monotonic()-start)
        grads = {name: model.get_parameter(name).grad.norm().item() for name in
                 ('patch_project.1.weight','global_attention.in_proj_weight','local_key.weight','local_value.weight')}
        if not all(np.isfinite(v) and v > 0 for v in grads.values()) or not torch.isfinite(loss):
            raise ValueError(f'The {mode} spatial branch received no finite action gradient: {grads}')
        model.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            action, shortlist = model.decide(features, aux)
        if action.shape != (len(indices),) or shortlist.shape != (len(indices), 64):
            raise ValueError(f'Invalid action head command shape for {mode}')
        arms[mode] = {'parameters':sum(weight.numel() for weight in model.parameters()),
                      'last_loss': loss.item(), 'grad_norms': grads, 'step_seconds': times,
                      'action_ids': action.tolist(), 'shortlist_shape': list(shortlist.shape)}
    if len({value['parameters'] for value in arms.values()}) != 1:
        raise ValueError('Training comparisons changed the parameter count')
    return {'vision_load_seconds': load_s, 'trace_seconds': trace_seconds, 'layouts': observed_layouts,
            'vision_shape':list(vision.shape),'vision_bytes_per_row':vision[0].nbytes+calibration[0].nbytes,
            'vision_peak_bytes': vision_peak, 'head_peak_bytes': torch.cuda.max_memory_allocated(), 'arms': arms}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--projection-only', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    configure_runtime(args.out / 'runtime')
    import torch
    from pack_labels import atomic_json
    from vlm_adapt_data import Panel

    torch.set_num_threads(1)
    panel = Panel('TRAIN-4k')
    indices = np.arange(3)
    details, paths, calibration = check_projection(args.out, panel, indices)
    result = {'status':'PASS', 'projection':details}
    if not args.projection_only:
        result.update(train_check(args.out, panel, indices, paths, calibration))
    atomic_json(args.out/'PASS.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
