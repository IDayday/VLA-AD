"""A standalone NAVSIM v2.2 AbstractAgent for one independent four-frame driving request."""
from pathlib import Path
import os
import sys
import numpy as np
import torch

from residual_panel import ROOT,read
from tracking_geometry import activate_runtime
from vlm_prefix import ReCogDrivePrefix,configure_runtime
from credit_inertia import Tracker
from credit_inertia_agentinput import FIXED_STRENGTH,OVERLAP_STEPS,model_inputs,tracker_state
from lazy_inertia import select
from policy_credit_features import encode
from spatial_synthetic_features import project_grid
from spatial_vlm_formal import FrozenSpatialPolicy
from spatial_vlm_head import SpatialFrame
from replan_latency import grid_layout

activate_runtime('v2.2',ROOT/'cache/standard-driving-agent/native')
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


class FourFrameDrivingAgent(AbstractAgent):
    """Use current and previous front images and the four official request-local ego statuses."""
    def __init__(self,device='cuda:0',beta=FIXED_STRENGTH,head_rows=16,runtime=None):
        super().__init__(TrajectorySampling(num_poses=40,interval_length=.1),requires_scene=False)
        if beta not in (0.,.005,.01):raise ValueError('Use one of the registered strength settings')
        if not 1<=head_rows<=16:raise ValueError('Head execution width must be between one and sixteen')
        self.device_name=str(device);self.beta=float(beta);self.head_rows=head_rows
        self.runtime=Path(runtime) if runtime else ROOT/'cache/standard-driving-agent'/f'process-{os.getpid()}'
        self.prefix=None

    def name(self):
        return type(self).__name__

    def get_sensor_config(self):
        cfg=SensorConfig.build_no_sensors();cfg.cam_f0=[2,3];return cfg

    def initialize(self):
        if self.prefix is not None:return
        sys.path.insert(0,str(ROOT/'cache/vlm-deps'))
        configure_runtime(self.runtime)
        self.actor=FrozenSpatialPolicy(read(ROOT/'deploy/spatial-policy.json'),self.device_name)
        self.tracker=Tracker()
        self.prefix=ReCogDrivePrefix(self.device_name)

    @torch.inference_mode()
    def emit(self,entry,prior=False):
        features=[]
        def retain_grid(_model,_inputs,output):
            h=output.last_hidden_state
            features.append(project_grid(h,grid_layout(entry.rgb,len(h))))
        hook=self.prefix.model.vision_model.register_forward_hook(retain_grid)
        try:language=self.prefix.encode(entry.rgb,entry.history)
        finally:hook.remove()
        if len(features)!=1:raise RuntimeError('Expected one visual backbone pass')
        def tensor(v):
            a=torch.as_tensor(v,device=self.device_name).unsqueeze(0)
            return a.expand((self.head_rows,*a.shape[1:])).contiguous()
        frame=SpatialFrame(tensor(language['prefix']),tensor(features[0]),tensor(entry.calibration))
        ego=tensor(language['aux'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if prior:
                action,_=self.actor.decide(frame,ego)
                return int(action[0])
            ids,scores,_,best=encode(self.actor,frame,ego)
        return int(best[0]),ids[0].cpu().numpy(),scores[0].cpu().numpy()

    @torch.inference_mode()
    def command(self,agent_input: AgentInput):
        self.initialize()
        now,prior,state=model_inputs(agent_input)
        best,ids,q=self.emit(now)
        if self.beta==0 or prior is None:return best
        earlier=None
        def compatibility(slots):
            nonlocal earlier
            if earlier is None:
                previous_id=self.emit(prior,prior=True)
                earlier=self.tracker.run(tracker_state(state[-2],prior=True),self.tracker.vocabulary[previous_id:previous_id+1])
            later=self.tracker.run(tracker_state(state[-1]),self.tracker.vocabulary[ids[slots]])
            return self.tracker.comfort_matrix(earlier,later,OVERLAP_STEPS)[0]
        slot,_=select(q,self.beta,compatibility,group=4)
        return int(ids[slot])

    def compute_trajectory(self,agent_input: AgentInput) -> Trajectory:
        action=self.command(agent_input)
        return Trajectory(self.tracker.vocabulary[action].astype(np.float32),self._trajectory_sampling)
