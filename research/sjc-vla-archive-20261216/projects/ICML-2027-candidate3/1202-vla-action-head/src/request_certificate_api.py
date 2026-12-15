"""Compute current-action invariance directly from one raw, official driving request."""
import torch
from credit_inertia_agentinput import ModelInput,camera_fields,prefix_states,states
from total_request_certificate import check_or_abstain


@torch.inference_mode()
def certify_request(agent,agent_input,betas=(.005,.01,.04)):
    """The result never consults the planner's remembered action or scheduler metadata."""
    agent.initialize()
    local=states(agent_input)
    cam=camera_fields(agent_input.cameras[-1].cam_f0)
    if cam is None:
        raise ValueError("A calibrated current image is required")
    entry=ModelInput(*cam,tuple(prefix_states(local)))
    current,ids,scores=agent.emit(entry)
    return current,check_or_abstain(agent.tracker,local,ids,scores,betas)
