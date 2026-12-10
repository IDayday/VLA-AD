"""An information-controlled visual residual scorer over native64 proposals."""
from copy import deepcopy
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.qwen_drive_64.model import SceneAdapter
from tools.qwen_drive_64.dense_visual_prefix import dense_layout


SCHEMA='qwendrive64_fine_visual_scorer_inference_v1'


class FineVisualScorer(nn.Module):
    def __init__(self,coarse,use_information=True,fusion='residual_cross_ff'):
        super().__init__();self.use_information=bool(use_information);self.c=coarse.config
        if fusion not in ('residual_cross_ff','content_only_attention'):
            raise ValueError('unknown fine visual fusion')
        self.fusion=fusion
        self.scene=SceneAdapter(replace(self.c,prefix_dim=384))
        for name in ('camera','time','spatial','norm'):
            getattr(self.scene,name).load_state_dict(getattr(coarse.local_scene,name).state_dict())
        self.cross=deepcopy(coarse.local_block)
        nn.init.zeros_(self.cross.cross.out_proj.weight);nn.init.zeros_(self.cross.cross.out_proj.bias)
        nn.init.zeros_(self.cross.ff[-1].weight);nn.init.zeros_(self.cross.ff[-1].bias)
        if fusion=='content_only_attention':
            # The new residual must use image content. Avoid an independent
            # query FF correction or value/output biases that bypass it.
            self.cross.cross.in_proj_bias=None
            self.cross.cross.out_proj.bias=None
            del self.cross.ff
            del self.cross.norm_ff
        for target,source in [('norm','scorer_norm'),('total','total_head'),
                              ('components','component_head'),('risks','risk_head')]:
            setattr(self,target,deepcopy(getattr(coarse.heads,source)))
        for key,value in zip(('camera','time_index','xy'),dense_layout()):
            self.register_buffer(key,value,persistent=False)
        self.requires_grad_(True)

    def forward(self,batch):
        h=batch['coarse_hidden'].float();prefix=batch['fine_visual_prefix']
        if not self.use_information:prefix=torch.zeros_like(prefix)
        size=h.shape[0]
        if self.fusion=='content_only_attention':
            projected=self.scene.project(prefix.detach())
            origin=self.scene.project(torch.zeros_like(prefix))
            content=self.scene.norm(projected)-self.scene.norm(origin)
            position=(self.scene.camera(self.camera)+self.scene.time(self.time_index)
                      +self.scene.spatial(self.xy))
            position=F.layer_norm(position,(self.c.hidden_dim,))
            memory=self.cross.norm_scene(content+position[None])
            delta=self.cross.cross(self.cross.norm_q(h),memory,content,need_weights=False)[0]
            refined=h+self.cross.drop(delta)
        else:
            memory=self.scene(prefix,self.camera.expand(size,-1),self.time_index.expand(size,-1),
                              self.xy.expand(size,-1,-1))
            refined=self.cross(h,memory,torch.ones(memory.shape[:2],dtype=torch.bool,device=h.device))
        self.last_update_rms=(refined-h).detach().float().square().mean().sqrt()
        refined=self.norm(refined)
        with torch.autocast(h.device.type,enabled=False):
            logits=self.total(refined.float()).squeeze(-1)
        return dict(score_logits=logits,scores=logits.sigmoid(),
                    component_logits=self.components(refined),risk_logits=self.risks(refined))


class FineVisualPlannerHeads(nn.Module):
    def __init__(self,base,use_information=True,fusion='residual_cross_ff'):
        super().__init__();self.base=base;self.fine=FineVisualScorer(base,use_information,fusion)

    @property
    def config(self):return self.base.config

    def configuration(self):return self.base.configuration()

    def generate(self,batch):return self.base.generate(batch)

    def score_trajectories(self,batch,trajectories):
        coarse=self.base.score_trajectories(batch,trajectories,return_hidden=True)
        return self.fine(dict(batch,coarse_hidden=coarse['coarse_hidden']))

    def forward(self,batch,selection='scorer'):
        if selection=='imitation':return self.base(batch,selection)
        outputs=({'trajectories':batch['candidate_trajectories'].detach()}
                 if 'candidate_trajectories' in batch else self.generate(batch))
        outputs.update(self.score_trajectories(batch,outputs['trajectories']))
        index=outputs['scores'].argmax(-1);outputs['selected_index']=index
        outputs['trajectory']=outputs['trajectories'][torch.arange(len(index),device=index.device),index]
        return outputs
