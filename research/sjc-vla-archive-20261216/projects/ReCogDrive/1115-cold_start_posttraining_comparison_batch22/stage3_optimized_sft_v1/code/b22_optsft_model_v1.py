"""Native DDIM GT loss algebra, per-example reduction and original RNG order."""
import torch
from torch.nn import functional as F
from b22_model_v2 import Model as OriginalModel,Reader,digest

def scalar_order_randoms(head,GT):
    """Same (randn[1,8,3], randint[1]) order as four native scalar forwards."""
    noise=[];timesteps=[]
    for j in range(len(GT)):
        gt=head.norm_odo(GT[j:j+1])
        noise.append(torch.randn_like(gt))
        timesteps.append(head.sample_time(1,device=gt.device,dtype=gt.dtype))
    return torch.cat(noise),torch.cat(timesteps)

class Model(OriginalModel):
    def forward(self,item):
        assert self.cfg['kind']=='SFT' and self.head.config.sampling_method=='ddim'
        h=self.head;z=item['z'];aux=item['aux'];gt=h.norm_odo(item['GT'])
        noise=item['noise'];t=item['timesteps']
        with torch.autocast('cuda',dtype=torch.float16):
            vl=h.feature_encoder(z)
            hist=h.his_traj_encoder(aux[:,:12].unsqueeze(1)).repeat(1,h.config.action_horizon,1)
            ego=h.ego_status_encoder(aux[:,12:20])
            noisy=h.extract(h.ddpm_sqrt_alphas_cumprod,t,gt.shape)*gt+h.extract(h.ddpm_sqrt_one_minus_alphas_cumprod,t,gt.shape)*noise
            action=h.action_encoder(noisy,t)
            if hasattr(h,'position_embedding'):
                action=action+h.position_embedding(torch.arange(action.shape[1],device=z.device))
            mean=vl.mean(1).unsqueeze(1).repeat(1,h.config.action_horizon,1)
            fused=h.fusion_projector(torch.cat((hist,mean,action),dim=2))
            prediction=h.action_decoder(h.model(fused,vl,ego,t))
            losses=F.mse_loss(prediction,noise,reduction='none').flatten(1).mean(1)
        return losses
