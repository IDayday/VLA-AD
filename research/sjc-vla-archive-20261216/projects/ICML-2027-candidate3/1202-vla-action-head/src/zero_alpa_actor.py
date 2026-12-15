"""Use the historical AlpaSim ReCogDrive driver with a frozen independent head."""

from __future__ import annotations

import argparse
from contextvars import ContextVar
import hashlib
import json
import logging
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from alpasim_driver import main as server
from alpasim_driver.models.base import ModelInputValidationError, ModelPrediction
from alpasim_driver.schema import DriverConfig
from alpasim_plugins.plugins import models
from model.recogdrive_backbone import RecogDriveBackbone, get_conv_template, system_message
from omegaconf import OmegaConf
from recog_model import CAMERA, INTERVAL_US, ReCogDriveModel, pose_history

from vlm_prefix import ReCogDrivePrefix
from zero_hug_actor import FrozenAction, half_second_commands
from zero_hug_protocol import read

ACTIVE = ContextVar('alpasim_driver_job',default=None)


class NativePrefix(ReCogDrivePrefix):
    """Reuse the original IL backbone in its own compatible model environment."""

    def __init__(self, device, weights):
        self.device = torch.device(device)
        backbone=RecogDriveBackbone('internvl',str(weights),str(self.device)).eval().requires_grad_(False)
        self.model=backbone.model
        self.tokenizer=backbone.tokenizer
        self.tokenizer.padding_side='left'
        self.image_start,self.image_marker,self.image_end='<img>','<IMG_CONTEXT>','</img>'
        self.image_token_id=backbone.img_context_token_id
        self.model.language_model.lm_head=torch.nn.Identity()
        self.system_prompt=system_message
        self.conversation=backbone
        self.conversation.get_conv_template=get_conv_template


def native_input(observation):
    (at_us,image),=observation.camera_images[CAMERA]
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:
        raise ModelInputValidationError('Expected the official front-wide RGB decoded on CPU')
    history,reference=pose_history(observation.ego_pose_history,at_us)
    states=dict(observation.ego_rig_dynamics or ())
    dynamics=states.get(at_us)
    if dynamics is None:
        raise ModelInputValidationError('Rig dynamics must coincide with the camera frame')
    command=np.eye(4,dtype=np.float32)[int(observation.command)]
    motion=np.array([dynamics.linear_velocity.x,dynamics.linear_velocity.y,
                     dynamics.linear_acceleration.x,dynamics.linear_acceleration.y],dtype=np.float32)
    status=np.concatenate([command,motion])
    if not np.isfinite(history).all() or not np.isfinite(status).all():
        raise ModelInputValidationError('Observed history or dynamics is invalid')
    return at_us,image,history,reference,status


def prefix_state(history,status):
    return [{'ego2global_translation':[float(x),float(y),0.],
             'ego2global_rotation':[math.cos(h*.5),0.,0.,math.sin(h*.5)],
             'ego_dynamic_state':status[4:].tolist(),'driving_command':status[:4].tolist()}
            for x,y,h in history]


def observation_hashes(image,history,status):
    return {name:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for name,value in (('RGB',image),('history',history),('status',status))}


class CandidateReCogDrive(ReCogDriveModel):
    def __init__(self, spec, vlm, device):
        self.encoder=NativePrefix(device,vlm)
        self.action=FrozenAction(spec,device)
        self.device=torch.device(device)
        self.last_action=None

    @classmethod
    def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
        if (device.type!='cuda' or camera_ids!=[CAMERA] or context_length!=1 or output_frequency_hz!=2):
            raise ValueError('Expected the official ReCogDrive driver configuration')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        return cls(read(model_cfg.checkpoint_path)['model'],model_cfg.tokenizer_path,device)

    @torch.inference_mode()
    def predict(self, observation):
        at_us,image,history,reference,status=native_input(observation)
        step_started=perf_counter()
        encoded=self.encoder.encode(image,prefix_state(history,status))
        after_vlm=perf_counter()
        prefix=torch.as_tensor(encoded['prefix'],device=self.device)[None]
        aux=torch.as_tensor(encoded['aux'],device=self.device)[None]
        raw,choice,probes=self.action.decide(prefix,aux)
        poses=half_second_commands(raw,self.action.interval)
        self.last_action={'choice':choice,'probes':probes,
                          'vlm_ms':1000*(after_vlm-step_started),'actor_ms':1000*(perf_counter()-step_started),
                          'prefix_sha256':hashlib.sha256(encoded['prefix'].tobytes()).hexdigest(),
                          'trajectory':poses.tolist(),'interval_s':self.action.interval}
        prediction=ModelPrediction.from_planar(poses[:,:2],poses[:,2])
        prediction.model_t0_us=at_us
        prediction.pose_local_to_rig_t0=reference
        prediction.waypoint_timestamps_us=at_us+INTERVAL_US*np.arange(1,9,dtype=np.uint64)
        return prediction


class CapturingDriver(server.EgoDriverService):
    def _run_batch(self,batch):
        job,=batch
        token=ACTIVE.set(job)
        try:
            return super()._run_batch(batch)
        finally:
            ACTIVE.reset(token)


def capture_policy(base,capture,arm):
    class Captured(base):
        def predict(self,observation):
            job=ACTIVE.get()
            at_us,image,history,_,status=native_input(observation)
            if at_us>job.timestamp_us:
                raise ValueError('Camera input is later than the driver request')
            started=perf_counter()
            prediction=super().predict(observation)
            record={'policy':arm,'seed':job.session.seed,'action_seed':observation.inference_seed,
                    'index':observation.inference_seed-job.session.seed,'camera_us':at_us,
                    'decision_us':job.timestamp_us,'image_shape':list(image.shape),
                    'observation_sha256':observation_hashes(image,history,status),
                    'actor_ms':1000*(perf_counter()-started),
                    'waypoints_us':[int(t) for t in prediction.waypoint_timestamps_us]}
            if arm=='action_head':
                record.update(self.last_action)
            with (capture/f'{job.session.uuid}.jsonl').open('a') as output:
                output.write(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')
            return prediction
    return Captured


def serve(args):
    capture=args.capture.resolve()
    capture.mkdir(parents=True,exist_ok=True)
    cfg=OmegaConf.structured(DriverConfig)
    OmegaConf.set_struct(cfg,False)
    cfg=OmegaConf.merge(cfg,OmegaConf.load(args.config),{'port':int(args.port.removeprefix('port='))})
    base=ReCogDriveModel if args.policy=='il_base' else CandidateReCogDrive
    models.get_available()['recogdrive']=capture_policy(base,capture,args.policy)
    server.EgoDriverService=CapturingDriver
    logging.basicConfig(level=logging.INFO)
    server.serve(cfg)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('policy',choices=('il_base','action_head'))
    p.add_argument('config',type=Path)
    p.add_argument('capture',type=Path)
    p.add_argument('port')
    serve(p.parse_args())
