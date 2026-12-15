"""Run the original validated observation tensors on an assigned inference device."""
import torch

from selected_actor import Actor


class DeviceActor(Actor):
    def __init__(self, configurations, device):
        super().__init__(configurations,device)
        observe=self.net.original.model.observations
        if self.device.type!='cpu':
            accelerator=self.device
            self.device=torch.device('cpu')
            self.net.original.model.observations=lambda *values: tuple(tensor.to(accelerator) for tensor in observe(*values))
