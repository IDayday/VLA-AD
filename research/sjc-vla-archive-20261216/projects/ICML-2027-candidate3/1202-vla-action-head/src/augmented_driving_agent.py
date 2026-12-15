"""Independent four-frame agent with the frozen perturbation-trained candidate readout."""
from pathlib import Path
import numpy as np
import torch

from augmented_memory_scores import registration
from policy_credit_features import encode
from policy_credit_train import CreditHead,motion_features
from replan_latency import grid_layout
from residual_panel import read,sha
from spatial_synthetic_features import project_grid
from spatial_vlm_head import SpatialFrame
from standard_driving_agent import FourFrameDrivingAgent
from vlm_prefix import observations


class UnknownAwarePrefix:
    """Render NAVSIM's fourth command with the existing UNKNOWN wording and preserve numeric input."""

    def __init__(self, original):
        self.original=original
        self.model=original.model

    def encode(self,image,history):
        _,command,aux=observations(history)
        if not np.array_equal(command,[0.,0.,0.,1.]):
            return self.original.encode(image,history)
        amended=(*history[:-1],{**history[-1],"driving_command":np.zeros_like(command)})
        features=self.original.encode(image,amended)
        features["aux"]=aux
        return features


class PerturbationFourFrameAgent(FourFrameDrivingAgent):
    """Each call consumes an individual official AgentInput and has no cross-call memory."""

    def __init__(self,device="cuda:0",runtime=None):
        super().__init__(device=device,beta=.005,head_rows=16,runtime=runtime)
        self.readouts=None

    def initialize(self):
        if self.readouts is not None:
            return
        super().initialize()
        if not isinstance(self.prefix,UnknownAwarePrefix):
            self.prefix=UnknownAwarePrefix(self.prefix)
        _,options=registration("full")
        model=options["joint-synthetic_both"]
        loaded=[]
        for seed,folder in zip(model["seeds"],model["checkpoints"],strict=True):
            ck=Path(folder)/"head.pt";record=read(ck.parent/"PASS.json")
            if record["identity"]["seed"]!=seed or record["weights_sha"]!=sha(ck):
                raise ValueError("Perturbation-trained readout identity has changed")
            net=CreditHead().to(self.device_name).eval()
            net.load_state_dict(torch.load(ck,weights_only=False,map_location="cpu")["model"])
            loaded.append(net)
        self.alpha=float(model["ensemble_alpha"])
        self.motion=torch.as_tensor(motion_features(),device=self.device_name)
        self.readouts=loaded

    @torch.inference_mode()
    def emit(self,entry,prior=False):
        # The independent reference is explicitly the preceding *original base*
        # head even when the current visual readout is perturbation-trained.
        if prior:
            return super().emit(entry,prior=True)
        grids=[]
        def store_grid(_model,_args,output):
            hidden=output.last_hidden_state
            grids.append(project_grid(hidden,grid_layout(entry.rgb,len(hidden))))
        hook=self.prefix.model.vision_model.register_forward_hook(store_grid)
        try:
            language=self.prefix.encode(entry.rgb,entry.history)
        finally:
            hook.remove()
        if len(grids)!=1:
            raise RuntimeError("Expected one image feature grid")
        def batch(array):
            x=torch.as_tensor(array,device=self.device_name).unsqueeze(0)
            return x.expand((self.head_rows,*x.shape[1:])).contiguous()
        frame=SpatialFrame(batch(language["prefix"]),batch(grids[0]),batch(entry.calibration))
        ids,scores,representation,_=encode(self.actor,frame,batch(language["aux"]))
        ids=ids[0];base=scores[0].cpu().numpy()
        # The registered heads used 64-row GEMMs. Repeating this request's
        # own features preserves that execution width without other examples.
        features=representation[0:1].to(torch.float16).expand(64,-1,-1).contiguous()
        geometry=self.motion[ids].unsqueeze(0).expand(64,-1,-1).contiguous()
        deltas=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for readout in self.readouts:
                delta,_=readout(features,geometry)
                deltas.append(delta[0].float().cpu().numpy())
        score=base+self.alpha*np.mean(deltas,axis=0)
        actions=ids.cpu().numpy()
        return int(actions[score.argmax()]),actions,score
