"""Calibrate public observations. The planner and its token/trajectory generators are inherited untouched."""
from bisect import bisect_right
from dataclasses import replace

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
from alpasim_driver.models.base import CameraFrame
from alpasim_driver.schema import DriverConfig
from alpasim_grpc.v0.common_pb2 import PoseAtTime


class NavsimEdgeInputs(Alpamayo2EdgeModel):
    def _prepare_sample(self, prediction, t0_us):
        slots, captures = {}, []
        for camera in self.CAMERA_IDS:
            frames = prediction.camera_images[camera]
            times = [int(f.timestamp_us) for f in frames]
            if len(times)!=4 or times[-1]!=t0_us or any(a>=b for a,b in zip(times,times[1:])):
                raise ValueError('Expected exactly four observed frames ending at planning time')
            offsets=self.FRONT_OFFSETS_US if 'camera_front_' in camera else self.OTHER_OFFSETS_US
            slots[camera]=[]
            for offset in offsets:
                target=t0_us+offset
                if self.capture_rule=='nearest_observed':
                    idx=min(range(4),key=lambda i:(abs(times[i]-target),times[i]))
                else:
                    idx=max(0,bisect_right(times,target)-1)
                slots[camera].append(CameraFrame(target,frames[idx].image))
                captures.append(times[idx])
        result=super()._prepare_sample(replace(prediction,camera_images=slots),t0_us)
        result['sample']['absolute_timestamps']=torch.tensor(captures,dtype=torch.int64)
        return result


def load_native(actor, config):
    driver=OmegaConf.merge(OmegaConf.structured(DriverConfig),
                           OmegaConf.load(actor.TASK/'config/edge/driver-config.yaml'))
    driver.model.checkpoint_path=str(actor.PROJECT/'public/models/Alpamayo2-Edge')
    driver.model.force_determinism=True
    driver.model.num_trajectory_samples=1
    driver.model.trajectory_selection.strategy='ALWAYS_FIRST'
    cameras=actor.CAMERAS_BY_MODEL['edge-single']
    assert tuple(driver.inference.use_cameras)==cameras
    model=NavsimEdgeInputs.from_config(driver.model,torch.device('cuda'),list(cameras),driver.inference.context_length,10)
    model.capture_rule=config.get('capture_rule','previous')
    assert model.predict.__func__ is Alpamayo2EdgeModel.predict
    assert '_generate_with_shared_prefill' not in vars(model._model)
    return model


def curved_history(poses):
    # Express each measured segment as a constant planar body twist, preserving both endpoints.
    # The first measured segment supplies the short missing prehistory; the query is always causal.
    observed=poses[-4:]
    times=np.array([p.timestamp_us for p in observed],dtype=np.int64)
    if len(times)!=4 or np.any(np.diff(times)<=0):raise ValueError('Invalid ego history')
    xyz=np.array([[p.pose.vec.x,p.pose.vec.y,p.pose.vec.z] for p in observed])
    rotations=Rotation.from_quat([[p.pose.quat.x,p.pose.quat.y,p.pose.quat.z,p.pose.quat.w] for p in observed])
    yaws=np.unwrap(rotations.as_euler('ZYX')[:,0])
    targets=times[-1]+np.arange(-20,1,dtype=np.int64)*100000
    result=[]
    for t in targets:
        i=max(0,min(2,bisect_right(times,int(t))-1))
        u=(int(t)-times[i])/(times[i+1]-times[i]);angle=yaws[i+1]-yaws[i]
        # Complex SE(2) exponential; expm1 is stable in the small-angle limit.
        ratio=u if abs(angle)<1e-8 else np.expm1(1j*u*angle)/np.expm1(1j*angle)
        step=xyz[i+1]-xyz[i];xy=complex(*xyz[i,:2])+complex(*step[:2])*ratio
        rotation=rotations[i]*(Rotation.from_rotvec((rotations[i].inv()*rotations[i+1]).as_rotvec()*u))
        q=rotation.as_quat();p=PoseAtTime(timestamp_us=int(t))
        p.pose.vec.x,p.pose.vec.y,p.pose.vec.z=xy.real,xy.imag,xyz[i,2]+u*step[2]
        p.pose.quat.x,p.pose.quat.y,p.pose.quat.z,p.pose.quat.w=map(float,q)
        result.append(p)
    return result
