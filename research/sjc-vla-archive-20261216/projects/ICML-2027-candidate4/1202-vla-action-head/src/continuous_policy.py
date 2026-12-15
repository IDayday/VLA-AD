"""Deploy a frozen raw-VLM direct actor using only current observations."""
import torch
from continuous import ContinuousActor


class DrivingPolicy:
    feature_width=1536

    def __init__(self,checkpoint,device='cuda'):
        self.device=torch.device(device)
        weight=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if weight['architecture']!='continuous_actor' or weight['spec']['input_width']!=self.feature_width:
            raise ValueError('Expected a direct raw-VLM checkpoint with 1536-wide inputs')
        self.model=ContinuousActor(**weight['spec']);self.model.load_state_dict(weight['state_dict'],strict=True);self.model.to(self.device).eval()

    @torch.inference_mode()
    def from_features(self,z,mask,aux):
        z=torch.as_tensor(z,device=self.device).float().reshape(1,64,self.feature_width)
        mask=torch.as_tensor(mask,device=self.device).bool().reshape(1,64)
        aux=torch.as_tensor(aux,device=self.device).float().reshape(1,24)
        with torch.autocast(device_type=self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            plan=self.model(z,mask,aux)
        return plan[0].float().cpu().numpy()
