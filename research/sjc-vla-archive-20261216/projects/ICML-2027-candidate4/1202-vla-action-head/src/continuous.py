"""A direct action decoder with an optional training-only outcome prediction task."""
import torch
from torch import nn

from action_head import mlp, motion_features
from direct_actor import DirectActor


class ContinuousActor(DirectActor):
    def __init__(self, width=192, depth=2, input_width=1536, ego_only=False):
        super().__init__(width=width,depth=depth,ego_only=ego_only)
        if input_width != 384:
            self.image=nn.Sequential(nn.LayerNorm(input_width),nn.Linear(input_width,width))
        self.input_width=input_width

    def time_tokens(self,image,mask,aux):
        state=self.state((aux/self.state_scale).clamp(-8,8))
        tokens=state[:,None]+self.time
        if not self.ego_only:
            read=self.read(tokens,image,image,key_padding_mask=~mask[:,:52],need_weights=False)[0]
            tokens=self.read_norm(tokens+read)
        for layer in self.layers:
            tokens=layer(tokens)
        return tokens

    def from_encoded(self,visual,mask,aux):
        latent=self.time_tokens(visual,mask,aux)
        return self.integrate(aux,self.control(latent).float())

    def observe(self,z,mask,aux):
        image=self.image_tokens(z)
        latent=self.time_tokens(image,mask,aux)
        poses=self.integrate(aux,self.control(latent).float())
        return image,latent,poses


class TrainingOutcomeHead(nn.Module):
    """Train the policy's own latent representation with the ordinary outcome labels seen by all compared arms."""
    def __init__(self,width):
        super().__init__()
        self.motion=nn.Sequential(mlp(72,width,width),nn.LayerNorm(width))
        self.motion_query=nn.Linear(width,width,bias=False)
        self.context_key=nn.Linear(width,width,bias=False)
        self.score=mlp(3*width,2*width,14)
        self.scale=width**-.5

    def forward(self,latent,actions):
        motion=self.motion(motion_features(actions))
        attention=(self.motion_query(motion)@self.context_key(latent).transpose(-2,-1))*self.scale
        context=attention.softmax(-1)@latent
        return self.score(torch.cat((motion,context,motion*context),dim=-1))
