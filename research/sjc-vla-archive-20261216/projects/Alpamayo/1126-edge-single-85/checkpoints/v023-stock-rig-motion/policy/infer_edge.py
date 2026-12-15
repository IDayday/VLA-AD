"""Run a single sampled trajectory from this archived adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '1126-navsim-adaptation/code'))
from adapter import infer, observations
from observed import load_native, curved_history
import actor

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--ranks', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=[20261121])
    args = parser.parse_args()
    cfg = infer.read(HERE / 'config.json')
    if cfg['num_trajectory_samples'] != 1 or not 0 <= args.rank < args.ranks or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Invalid single-trajectory run configuration')
    project = Path(os.environ['ALPAMAYO_ROOT']).resolve()
    if not args.output.resolve().is_relative_to(project) or torch.cuda.device_count() != 1:
        raise ValueError('Use a project output and one visible PPU per process')
    cases = infer.read(args.manifest)
    if not cases or len({c['token'] for c in cases}) != len(cases):
        raise ValueError('Empty manifest or duplicate tokens')
    identity = dict(version=HERE.parent.name, archive=os.environ['EDGE_ARCHIVE_SHA256'],
                    manifest=hashlib.sha256(args.manifest.read_bytes()).hexdigest(), seeds=args.seeds,
                    model='edge-single', candidate_count=1)
    actor.PROJECT = project
    torch.set_num_threads(1)
    model = load_native(actor,cfg)
    for c in cases[args.rank::args.ranks]:
        token = c['token']
        if not token.isalnum():
            raise ValueError('Invalid token')
        target = args.output / (token + '.json')
        header = dict(identity, token=token)
        if target.exists():
            saved = infer.read(target)
            if any(saved.get(k) != v for k,v in header.items()):
                raise ValueError(f'Conflicting archived result: {target}')
            plans = np.asarray(saved['plans'])
            if plans.shape != (len(args.seeds),8,3) or not np.isfinite(plans).all():
                raise ValueError(f'Incomplete archived result: {target}')
            continue
        # Pass only the observation locator. The simulator's metric cache and future labels stay out.
        locator = {k:c[k] for k in ('token','frame_index','raw_path','sensor_root')}
        if cfg['geometry'] == 'wide':
            inputs = observations(locator, model, cfg['model'], 'wide')
        else:
            inputs = infer.observations(locator, cfg['model'], model.camera_ids)
            from camera_geometry import apply_geometry
            apply_geometry(inputs, locator, model, cfg)
        if cfg['ego_history_resampling']=='body_twist':
            inputs['ego_pose_history']=curved_history(inputs['ego_pose_history'])
        plans = [infer.trajectory(model.predict(infer.PredictionInput(**inputs,inference_seed=s))).tolist() for s in args.seeds]
        infer.write(target,dict(header, plans=plans,device=str(torch.cuda.get_device_properties(0).uuid)))

if __name__=='__main__':
    main()
