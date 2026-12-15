"""Deployment interface. A single image-conditioned decoder emits an eight-pose trajectory."""
from pathlib import Path
import torch
from direct_actor import DirectActor


class DrivingPolicy:
    def __init__(self,checkpoint,device='cuda'):
        self.device=torch.device(device);pack=torch.load(Path(checkpoint),map_location='cpu',weights_only=True)
        if pack['architecture'] != 'direct_actor':raise ValueError('Unrecognized action decoder')
        self.model=DirectActor(**pack['spec']);self.model.load_state_dict(pack['state_dict'],strict=True);self.model.to(self.device).eval()

    @torch.inference_mode()
    def from_features(self,z,mask,aux):
        z=torch.as_tensor(z,device=self.device).float().reshape(1,64,384)
        mask=torch.as_tensor(mask,device=self.device).bool().reshape(1,64)
        aux=torch.as_tensor(aux,device=self.device).float().reshape(1,24)
        with torch.autocast(device_type=self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            output=self.model(z,mask,aux)
        return output[0].float().cpu().numpy()
