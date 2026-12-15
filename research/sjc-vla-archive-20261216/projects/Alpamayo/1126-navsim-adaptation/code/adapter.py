"""NAVSIM observations for frozen Alpamayo drivers. Only read the four legal frames."""
from dataclasses import replace
from pathlib import Path
import sys
from types import MethodType

import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'1121-first-baselines/code/navsim_r2'))
import infer
from actor import EdgeAt4Hz
from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel

TELE = 'camera_front_tele_30fov'

def edge_jitter(self, prediction, t0_us):
    # Preserve the old causal selection except for clock jitter at a nominal slot.
    # Keep capture time in the prompt even if slightly later than the historical slot.
    slots, captures = {}, []
    for camera in self.CAMERA_IDS:
        offsets = self.FRONT_OFFSETS_US if 'camera_front_' in camera else self.OTHER_OFFSETS_US
        frames = prediction.camera_images[camera]
        if any(f.timestamp_us > t0_us for f in frames):
            raise ValueError('Future observation')
        slots[camera] = []
        for offset in offsets:
            target = t0_us + offset
            closest = min(frames, key=lambda f: abs(f.timestamp_us-target))
            source = closest if abs(closest.timestamp_us-target)<=50_000 else infer.frame_at(frames,target)
            slots[camera].append(infer.CameraFrame(target, source.image))
            captures.append(source.timestamp_us)
    result = Alpamayo2EdgeModel._prepare_sample(self, replace(prediction,camera_images=slots), t0_us)
    result['sample']['absolute_timestamps'] = torch.tensor(captures,dtype=torch.int64)
    return result

def configure(model, name, variant, cameras):
    if name == '1.5':
        model._camera_ids = [c for c in cameras if not ('three' in variant and c == TELE)]
    else:
        method = edge_jitter if 'jitter' in variant else EdgeAt4Hz._prepare_sample
        model._prepare_sample = MethodType(method, model)

def observations(case, model, name, variant):
    # The shared loader's Edge branch retains all four real NAVSIM observations.
    loader = 'edge-single' if name == '1.5' and 'history' in variant else name
    obs = infer.observations(case,loader,model.camera_ids)
    if 'wide' in variant:
        from vision import panorama
        keys = ['camera_front_wide_120fov','camera_cross_left_120fov','camera_cross_right_120fov']
        images = obs['camera_images']
        raw = infer.log(case['raw_path'])
        idx = case['frame_index']
        history = {int(f['timestamp']):f for f in raw[idx-3:idx+1]}
        stitched = []
        for triple in zip(*(images[k] for k in keys),strict=True):
            stamp = triple[0].timestamp_us
            if any(f.timestamp_us != stamp for f in triple):
                raise ValueError('Unsynchronized views')
            calib = [history[stamp]['cams'][infer.CAMERAS[k]] for k in keys]
            stitched.append(infer.CameraFrame(stamp, panorama([f.image for f in triple],calib)))
        images[keys[0]] = stitched
    return obs
