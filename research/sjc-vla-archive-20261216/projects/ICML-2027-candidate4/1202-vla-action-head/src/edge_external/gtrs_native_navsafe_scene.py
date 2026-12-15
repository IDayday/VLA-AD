"""Use the released non-VLA GTRS policy in the already matched native PPU simulator."""

import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

import cv2
import numpy as np
import torch

import navsafe_scene
from navsafe.policy.registry import register_policy
from navsafe.policy.sensor.gtrs_dense import GTRSDenseAdapter
from navsafe.policy.sensor.utils.frames import renderer_bgr_to_rgb
from navsafe.policy.sensor.vla_client import local_velocity_acceleration, navsim_command_one_hot
from navsafe.utils.camera_utils import NAVSIM_CAM_CONFIGS

TASK=navsafe_scene.TASK
ASSETS=TASK/'runtime/edge-external/gtrs-teacher/weights'
WEIGHT=ASSETS/'gtrs_dense_vov_sim_expert_navhard.ckpt'
VOCAB=ASSETS/'16384.npy'
FRONT=('CAM_L0','CAM_F0','CAM_R0')
SLOTS={'CAM_L0':0,'CAM_F0':1,'CAM_R0':2}
EXPECTED={WEIGHT:'badcf3e7c3e2ecc1d7ecb9fc744c78420c368f96e47b89d1681ade7833cd5e57',
          VOCAB:'e8c29cfc25add59ae8b64769a4554c6518878726178c0bd889fc8518ebe1261d'}
ANCHORS=(0,5,8)
NAME='candidate4_native_gtrs_vov'
install_scene=navsafe_scene.install_adapter
run_engine=navsafe_scene.runpy.run_module


def sha(path):
    result=hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda:src.read(2**20),b''):
            result.update(chunk)
    return result.hexdigest()


def fingerprint(x):
    x=x.detach().cpu().contiguous()
    d=hashlib.sha256(f'{tuple(x.shape)}:{x.dtype}'.encode())
    d.update(x.reshape(-1).view(torch.uint8).numpy())
    return d.hexdigest()


@register_policy(NAME)
class MeasuredGTRS(GTRSDenseAdapter):
    def load_model(self):
        if Path(self.checkpoint_path).resolve()!=WEIGHT.resolve():
            raise ValueError('Different actual released GTRS weights')
        for path,expected in EXPECTED.items():
            if sha(path)!=expected:
                raise ValueError(f'Changed frozen author asset {path}')
        os.environ.update(NAVSAFE_GTRS_VOCAB=str(VOCAB),NAVSAFE_GTRS_VOCAB_SIZE='16384',
                          NAVSAFE_GTRS_BACKBONE='vov')
        self.backbone='vov'
        raw_load=torch.load
        def weights_only(path,**kwargs):
            if Path(path).resolve()!=WEIGHT.resolve():
                raise ValueError('Unexpected checkpoint dependency in released GTRS')
            kwargs['weights_only']=True
            return raw_load(path,**kwargs)
        with patch.object(torch,'load',weights_only):
            super().load_model()
        self.vocabulary=np.load(VOCAB,allow_pickle=False)
        self.trace=Path(os.environ['EDGE_NAVSAFE_TRACE'])
        self.last_frame=-1

    def get_camera_configs(self):
        return {key:{**NAVSIM_CAM_CONFIGS[key],'width':1920,'height':1080} for key in navsafe_scene.CAMERAS}

    def prepare_input(self,images,ego_state,scenario_data,frame_id):
        started=monotonic()
        if (set(images)!=set(navsafe_scene.CAMERAS) or any(x.shape!=(1080,1920,3) or x.dtype!=np.uint8 for x in images.values())
                or frame_id<=self.last_frame):
            raise ValueError('Missing actual calibrated PPU camera or repeated controller call')
        self.last_frame=frame_id
        only={name:images[name] for name in FRONT}
        features=super().prepare_input(only,ego_state,scenario_data,frame_id)
        status=np.asarray([*navsim_command_one_hot(ego_state),*(z for seq in local_velocity_acceleration(ego_state) for z in seq)],dtype=np.float32)
        if not np.array_equal(features['status_feature'][0].cpu().numpy()[0],status):
            raise ValueError('Author ego-frame command, velocity or acceleration changed')
        self.stamp={'frame':int(frame_id),'seed':0,'status8':status.tolist(),
                    'position':np.asarray(ego_state['position'][:2]).tolist(),'yaw':float(ego_state['heading']),
                    'prepare_seconds':monotonic()-started}
        if frame_id in ANCHORS:
            rgb={name:renderer_bgr_to_rgb(only[name]) for name in FRONT}
            strips=[rgb[name][28:-28] if name=='CAM_F0' else rgb[name][28:-28,416:-416] for name in FRONT]
            stitched=np.concatenate(strips,axis=1)
            native=cv2.resize(stitched,(2048,512))
            reference=torch.from_numpy(native.transpose(2,0,1)).float().div_(255.)[None]
            used=features['camera_feature'].cpu()
            if stitched.shape!=(1024,4096,3) or not torch.equal(reference,used):
                raise ValueError('Actual author three-camera RGB stitched image differs from independent image reconstruction')
            self.stamp['camera_rgb_CHW_sha256']={k:fingerprint(torch.from_numpy(v).permute(2,0,1)) for k,v in rgb.items()}
            self.stamp['author_stitched_tensor_sha256']=fingerprint(used)
            self.stamp['author_stitched_wh']=[2048,512]
            np.savez(self.trace.parent/f'author-f{frame_id}.npz',**rgb,stitched_rgb=native,status8=status)
        return features

    def run_inference(self,model_input):
        start=monotonic()
        result=super().run_inference(model_input)
        index=int(result['selected_indices'][0].cpu().item())
        actual=result['trajectory'][0].detach().cpu()
        if (tuple(actual.shape)!=(40,3) or not np.array_equal(actual.numpy(),self.vocabulary[index])
                or not bool(torch.isfinite(actual).all()) or self.get_waypoint_dt()!=.1):
            raise ValueError('Native frozen top-1 must use the 40-point 10 Hz released vocabulary')
        self.stamp.update(selected=index,trajectory_xy_yaw=actual.tolist(),native_plan_sha256=fingerprint(actual),
                          model_seconds=monotonic()-start,model_dt_s=self.get_waypoint_dt())
        return result

    def parse_output(self,model_output,ego_state):
        value=super().parse_output(model_output,ego_state)
        author=np.asarray(self.stamp['trajectory_xy_yaw'],dtype=np.float32)
        if not np.array_equal(author[:,[1,0]],value['trajectory']):
            raise ValueError('Incorrect author local x/y to native lateral/forward order')
        with self.trace.open('a') as sink:
            sink.write(json.dumps(self.stamp,allow_nan=False)+'\n')
        return value


def run_native(module_name,**kwargs):
    for flag,value in (('--model-type',NAME),('--checkpoint',str(WEIGHT))):
        sys.argv[sys.argv.index(flag)+1]=value
    return run_engine(module_name,**kwargs)


if __name__=='__main__':
    # Reuse the exact five-camera renderer, native handoff, traffic and scorer.
    # Only three RGB cameras ever enter the official non-VLA policy.
    with patch.object(navsafe_scene.runpy,'run_module',run_native):
        navsafe_scene.main()
