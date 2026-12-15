"""Keep the two MTGS TorchScript execution profiles local to one rollout."""
import torch
from worldengine.render.mtgs import mtgs
from worldengine.render.mtgs.gaussian_model import rigid_object,rigid_object_mirrored
from worldengine.render.mtgs.utils import gaussian_utils
def fresh():
    return {key:torch._C._create_function_from_graph(key,getattr(gaussian_utils,key).graph.copy()) for key in ('quat_to_rotmat','quat_mult')}
def activate(pair):
    for k,v in pair.items():
        for module in [mtgs,rigid_object,rigid_object_mirrored]:
            if hasattr(module,k):setattr(module,k,v)
