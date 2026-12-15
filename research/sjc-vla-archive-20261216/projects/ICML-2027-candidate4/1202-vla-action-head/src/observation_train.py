"""Match actions and states exactly while ablating the informative visual observation during training."""
from copy import copy
import torch

from continuous_train import main
from level_train import step as full_step

class DonorArray:
    def __init__(self,array,donor):
        self.array=array
        self.donor=donor
    def __getitem__(self,rows):
        # full_step indexes only the same flattened receivers to fetch observations.
        return self.array[self.donor]

def step(model,critic,bank,batch,cfg,rng):
    if cfg.visual_source=='matched_donor':
        receiver=batch[0].flatten();partners=bank.partners[receiver]
        opt=torch.randint(partners.shape[1],(len(receiver),1),device=receiver.device,generator=rng)
        donor=partners.gather(1,opt).squeeze(1)
        donor=torch.where(donor>=0,donor,partners[:,0])
        obs=copy(bank)
        obs.z=DonorArray(bank.z,donor);obs.mask=DonorArray(bank.mask,donor)
        return full_step(model,critic,obs,batch,cfg,rng)
    if cfg.visual_source!='ego_only' or not model.ego_only:raise ValueError('Unexpected ablation')
    return full_step(model,critic,bank,batch,cfg,rng)

if __name__=='__main__':main(step_function=step,extra_sources=('observation_train.py','level_train.py','level_loss.py'))
