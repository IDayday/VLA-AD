"""Run the original driver and new head on one real NAVTRAIN image and causal state history."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from alpasim_driver.models.base import CameraFrame, DriveCommand, PredictionInput
from alpasim_grpc.v0.common_pb2 import PoseAtTime
from recog_model import CAMERA, INTERVAL_US, ReCogDriveModel
from vlm_extract import policy_inputs
from vlm_prefix import observations
from zero_alpa_actor import CandidateReCogDrive, native_input, prefix_state
from zero_alpa_protocol import IL_ORIGINAL, SEEDS, TASK, VLM, model_spec, read, write


def fixture(config,output):
    row=read(TASK/'cache/vlm-manifests/TRAIN.json')['rows'][0]
    path,states=policy_inputs(row)
    with Image.open(path) as source:
        image=np.asarray(source.convert('RGB'))
    history,command,aux=observations(states)
    stamps=[2_000_000 + INTERVAL_US*i for i in range(4)]
    dynamics=[]
    poses=[]
    for stamp,state,(x,y,yaw) in zip(stamps,states,history,strict=True):
        # The fixture transports the real NAVTRAIN planar observations across
        # AlpaSim's rig message boundary. Its closed loop receives true SE(3).
        poses.append(PoseAtTime(timestamp_us=stamp,pose={'vec':{'x':x,'y':y,'z':0.},
                    'quat':{'w':math.cos(yaw*.5),'x':0.,'y':0.,'z':math.sin(yaw*.5)}}))
        vx,vy,ax,ay=state['ego_dynamic_state']
        vector=lambda a,b: SimpleNamespace(x=a,y=b)
        dynamics.append((stamp,SimpleNamespace(linear_velocity=vector(vx,vy),linear_acceleration=vector(ax,ay))))
    observation=PredictionInput({CAMERA:[CameraFrame(stamps[-1],image)]},DriveCommand(int(command.argmax())),
                                float(np.linalg.norm(aux[16:18])),float(aux[18]),poses,SEEDS[0],
                                None,None,None,dynamics)
    at,_,pose_history,_,status=native_input(observation)
    np.testing.assert_allclose(pose_history,history,atol=1e-5,rtol=0)
    np.testing.assert_array_equal(status,aux[12:20])
    baseline=ReCogDriveModel(str(IL_ORIGINAL),str(VLM))
    hidden=[]
    callback=baseline.agent.backbone.register_forward_hook(
        lambda nn,io,out:hidden.append(out.hidden_states[-1][0].float().cpu().numpy()))
    first=baseline.predict(observation)
    callback.remove()
    second=baseline.predict(observation)
    np.testing.assert_array_equal(first.candidate_positions,second.candidate_positions)
    np.testing.assert_array_equal(first.candidate_rotations,second.candidate_rotations)
    del baseline
    torch.cuda.empty_cache()
    candidate=CandidateReCogDrive(model_spec(config),str(VLM),'cuda:0')
    raw=candidate.encoder.encode(image,prefix_state(pose_history,status),return_hidden=True)
    np.testing.assert_allclose(raw['aux'],aux,atol=1e-5,rtol=0)
    difference=float(np.abs(raw['hidden']-hidden[0]).max())
    if difference!=0:
        raise ValueError(f'Historical IL and new model use different ReCogDrive hidden states ({difference})')
    predicted=candidate.predict(observation)
    want=at+500_000*np.arange(1,9,dtype=np.uint64)
    np.testing.assert_array_equal(first.waypoint_timestamps_us,want)
    np.testing.assert_array_equal(predicted.waypoint_timestamps_us,want)
    write(output,{'status':'PASS_ALPASIM_DRIVER_NAVTRAIN_FIXTURE','token':row['token'],
        'both_backbones_hidden_max_abs_delta':difference,'seed':SEEDS[0],'il_replay_exact':True,
        'same_temporal_contract':True,'waypoints_us':want.tolist(),'new_head':candidate.last_action})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    fixture(a.model,a.output)
