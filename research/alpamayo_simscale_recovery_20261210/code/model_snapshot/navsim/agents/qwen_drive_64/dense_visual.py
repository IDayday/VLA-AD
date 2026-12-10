"""One native64 generator with a current-image visual scorer branch."""
from copy import deepcopy

import torch
from torch import nn

from navsim.agents.qwen_drive_64.model import IndependentCrossBlock
from tools.qwen_drive_64.dense_visual_prefix import dense_layout


class DenseVisualQwenDrive64Heads(nn.Module):
    def __init__(self, heads, branch_init='zero_gate_random_cross', visual_reading='global', generator_visual_fusion=False,
                 candidate_relation_top_k=0, history_visual_fusion=False, observed_ray_geometry=None,
                 current_agent_queries=0,current_agent_stop_memory_gradient=False,
                 waypoint_visual_mode=None,waypoint_geometry_mode=None):
        super().__init__()
        if branch_init not in ('zero_gate_random_cross', 'zero_output_trained_cross'):
            raise ValueError('unknown dense visual branch initialization')
        self.branch_init = branch_init
        if visual_reading not in ('global', 'candidate_corridor_blocks', 'global_then_candidate_corridor_blocks',
                                  'global_soft_candidate_corridor_bias'):
            raise ValueError('unknown scorer visual reading policy')
        self.visual_reading = visual_reading
        self.generator_visual_fusion = generator_visual_fusion
        self.history_visual_fusion = history_visual_fusion
        if not 0 <= candidate_relation_top_k <= heads.config.num_candidates:
            raise ValueError('candidate comparison budget exceeds native proposal count')
        self.candidate_relation_top_k = int(candidate_relation_top_k)
        self.heads = heads
        self.local_scene = deepcopy(heads.scorer_scene)
        if branch_init == 'zero_output_trained_cross':
            self.local_block = deepcopy(heads.scorer[-1])
            nn.init.zeros_(self.local_block.cross.out_proj.weight)
            nn.init.zeros_(self.local_block.cross.out_proj.bias)
            nn.init.zeros_(self.local_block.ff[-1].weight)
            nn.init.zeros_(self.local_block.ff[-1].bias)
            self.register_buffer('local_gate', torch.ones(()))
        else:
            self.local_block = IndependentCrossBlock(heads.config)
            self.local_gate = nn.Parameter(torch.zeros(()))
        if visual_reading == 'global_soft_candidate_corridor_bias':
            # Per-head soft geometric prior. Every visual token stays reachable;
            # zero starts with no prior, and the learned logit bias is bounded.
            self.soft_corridor_bias = nn.Parameter(torch.zeros(heads.config.num_heads))
        if visual_reading == 'global_then_candidate_corridor_blocks':
            # Retain the trained global reader. A second, initially zero
            # residual reads path-local evidence from the same visual memory.
            self.corridor_block = deepcopy(heads.scorer[-1])
            nn.init.zeros_(self.corridor_block.cross.out_proj.weight)
            nn.init.zeros_(self.corridor_block.cross.out_proj.bias)
            nn.init.zeros_(self.corridor_block.ff[-1].weight)
            nn.init.zeros_(self.corridor_block.ff[-1].bias)
        if generator_visual_fusion:
            self.generator_visual_scene = deepcopy(heads.generator_scene)
            self.generator_visual_block = deepcopy(heads.scorer[-1])
            self._zero_output(self.generator_visual_block)
        if candidate_relation_top_k:
            self.enable_candidate_relations(candidate_relation_top_k)
        if history_visual_fusion:
            self.history_scene = deepcopy(heads.scorer_scene)
            self.history_block = deepcopy(heads.scorer[-1])
            self._zero_output(self.history_block)
            self.history_motion_encoder = nn.Sequential(nn.Linear(5, heads.config.hidden_dim), nn.GELU(),
                     nn.Linear(heads.config.hidden_dim, heads.config.hidden_dim), nn.LayerNorm(heads.config.hidden_dim))
            yy, xx = torch.meshgrid(torch.linspace(-1,1,8), torch.linspace(-1,1,12), indexing='ij')
            self.register_buffer('history_camera', torch.arange(3).repeat_interleave(96), persistent=False)
            self.register_buffer('history_time', torch.full((288,),2,dtype=torch.long), persistent=False)
            self.register_buffer('history_xy',torch.stack([xx,yy],-1).reshape(-1,2).repeat(3,1),persistent=False)
        for key, value in zip(('dense_camera', 'dense_time', 'dense_xy'), dense_layout()):
            self.register_buffer(key, value, persistent=False)
        self.observed_ray_geometry = None
        if observed_ray_geometry is not None:
            self.enable_observed_ray_geometry(observed_ray_geometry)
        self.current_agent_tokens = None
        if current_agent_queries:
            self.enable_current_agents(current_agent_queries,current_agent_stop_memory_gradient)
        self.waypoint_visual = None
        if waypoint_visual_mode is not None:
            self.enable_waypoint_visual(waypoint_visual_mode,waypoint_geometry_mode)

    def enable_waypoint_visual(self, mode,geometry_mode=None):
        if self.waypoint_visual is not None:
            raise ValueError('Preserve the existing waypoint visual scorer branch')
        from .waypoint_visual_refinement import WaypointVisualRefinement
        self.waypoint_visual = WaypointVisualRefinement(self.config, self.local_block, mode,geometry_mode)

    def enable_current_agents(self, queries,stop_memory_gradient=False):
        if self.current_agent_tokens is not None:
            raise ValueError('Preserve the existing current-agent scorer branch')
        from .current_agent_scorer import CurrentAgentTokens
        self.current_agent_tokens = CurrentAgentTokens(self.config,self.heads.scorer[-1],queries,stop_memory_gradient)

    def enable_observed_ray_geometry(self, mode):
        if mode not in ('zero', 'actual'):
            raise ValueError('observed ray geometry must be actual or the matched zero-information control')
        if self.observed_ray_geometry is not None:
            raise ValueError('observed ray adapter is already installed')
        from tools.qwen_drive_64.observed_ray_geometry import DIM
        self.observed_ray_geometry = mode
        self.ray_geometry_adapter = nn.Sequential(
            nn.Linear(DIM, 128), nn.GELU(), nn.Linear(128, self.config.hidden_dim))
        nn.init.zeros_(self.ray_geometry_adapter[-1].weight)
        nn.init.zeros_(self.ray_geometry_adapter[-1].bias)

    def configuration(self): return self.heads.configuration()

    @property
    def config(self): return self.heads.config

    @staticmethod
    def _zero_output(block):
        nn.init.zeros_(block.cross.out_proj.weight); nn.init.zeros_(block.cross.out_proj.bias)
        nn.init.zeros_(block.ff[-1].weight); nn.init.zeros_(block.ff[-1].bias)

    def enable_candidate_relations(self, top_k):
        """Add a zero-output comparison branch to an already trained scorer."""
        if not 1 <= top_k <= self.config.num_candidates:
            raise ValueError('candidate comparison budget exceeds native proposal count')
        if hasattr(self, 'candidate_set_block'):
            if self.candidate_relation_top_k != top_k:
                raise ValueError('preserve an already trained candidate comparison scope')
            return
        self.candidate_set_block = deepcopy(self.heads.scorer[-1])
        self._zero_output(self.candidate_set_block)
        self.candidate_relation_top_k = int(top_k)

    def initialize_generator_visual_from_scorer(self):
        self.generator_visual_scene.load_state_dict(self.local_scene.state_dict())
        self.generator_visual_block.load_state_dict(self.local_block.state_dict())
        self._zero_output(self.generator_visual_block)

    def initialize_history_from_current_scorer(self):
        self.history_scene.load_state_dict(self.local_scene.state_dict())
        with torch.no_grad():
            self.history_scene.time.weight[2].copy_(self.local_scene.time.weight[3])
        self.history_block.load_state_dict(self.local_block.state_dict())
        self._zero_output(self.history_block)

    def set_generator_training(self):
        self.eval(); self.requires_grad_(False); self.heads.set_phase('generator')
        if self.generator_visual_fusion:
            self.generator_visual_scene.train().requires_grad_(True)
            self.generator_visual_block.train().requires_grad_(True)

    def _generator_visual_update(self, h, batch):
        size = h.shape[0]
        memory = self.generator_visual_scene(batch['dense_prefix'], self.dense_camera.expand(size, -1),
                                             self.dense_time.expand(size, -1), self.dense_xy.expand(size, -1, -1))
        block = self.generator_visual_block; memory = block.norm_scene(memory)
        delta = block.drop(block.cross(block.norm_q(h), memory, memory, need_weights=False)[0])
        delta = delta + block.drop(block.ff(block.norm_ff(h + delta)))
        self.last_generator_visual_update_rms = delta.detach().float().square().mean().sqrt()
        return h + delta

    def generate(self, batch, return_hidden=False):
        return self.heads.generate(batch, hidden_update=self._generator_visual_update
                                   if self.generator_visual_fusion else None, return_hidden=return_hidden)

    def set_scorer_training(self):
        self.train(); self.heads.set_phase('scorer')
        self.local_scene.requires_grad_(True); self.local_block.requires_grad_(True)
        if hasattr(self, 'corridor_block'): self.corridor_block.requires_grad_(True)
        if hasattr(self, 'candidate_set_block'): self.candidate_set_block.requires_grad_(True)
        if hasattr(self, 'soft_corridor_bias'): self.soft_corridor_bias.requires_grad_(True)
        if self.observed_ray_geometry is not None:
            self.ray_geometry_adapter.train().requires_grad_(True)
        if self.current_agent_tokens is not None:
            self.current_agent_tokens.train().requires_grad_(True)
        if self.waypoint_visual is not None:
            self.waypoint_visual.train().requires_grad_(True)
        if self.history_visual_fusion:
            for module in (self.history_scene,self.history_block,self.history_motion_encoder):
                module.requires_grad_(True)
        if self.generator_visual_fusion:
            self.generator_visual_scene.eval().requires_grad_(False)
            self.generator_visual_block.eval().requires_grad_(False)

    def local_residual_scale(self):
        return self.local_gate if self.branch_init == 'zero_output_trained_cross' else self.local_gate.tanh()

    def score_trajectories(self, batch, trajectories, return_hidden=False):
        memory, mask = self.heads._scene(self.heads.scorer_scene, batch)
        h = self.heads.coordinate_encoder(trajectories, batch['ego'])
        if 'scorer_query_residual' in batch:
            residual = batch['scorer_query_residual']
            if residual.shape != h.shape:
                raise ValueError('scorer query features must match the native candidate layout')
            h = h + residual
        for block in self.heads.scorer: h = block(h, memory, mask)
        size = h.shape[0]
        local = self.local_scene(batch['dense_prefix'], self.dense_camera.expand(size, -1),
                                 self.dense_time.expand(size, -1), self.dense_xy.expand(size, -1, -1))
        if self.observed_ray_geometry is not None:
            if self.observed_ray_geometry == 'zero':
                geometry = local.new_zeros((size, local.shape[1], 12))
            elif 'observed_ray_features' in batch:
                geometry = batch['observed_ray_features']
            else:
                import numpy as np
                from tools.qwen_drive_64.observed_ray_geometry import observed_ray_features
                geometry = torch.from_numpy(np.stack([observed_ray_features(calibration)
                               for calibration in batch['camera_calibrations']])).to(local.device)
            local = local + self.ray_geometry_adapter(geometry.to(local.dtype))
        visual_memory = local
        block = self.local_block; local = block.norm_scene(local)
        attention_mask = None; visible = None
        if self.visual_reading == 'global_soft_candidate_corridor_bias':
            if 'path_mask' in batch:
                allowed = batch['path_mask'].bool()
            else:
                from tools.qwen_drive_64.candidate_visual_geometry import batch_corridor_masks
                allowed = torch.from_numpy(batch_corridor_masks(
                    trajectories.detach().float().cpu().numpy(), batch['camera_calibrations'])).to(h.device)
            b, k, length = allowed.shape
            bias = 4 * self.soft_corridor_bias.tanh()
            attention_mask = (allowed[:,None].to(dtype=h.dtype) * bias[None,:,None,None]).reshape(
                b*self.heads.config.num_heads, k, length)
            self.last_soft_corridor_bias = bias.detach()
            self.last_visual_visible_fraction = allowed.any(-1).detach().float().mean()
            self.last_visual_tokens_per_candidate = allowed.detach().float().sum(-1).mean()
        if self.visual_reading == 'candidate_corridor_blocks':
            if 'path_mask' in batch:
                allowed = batch['path_mask'].bool()
            else:
                from tools.qwen_drive_64.candidate_visual_geometry import batch_corridor_masks
                allowed = torch.from_numpy(batch_corridor_masks(
                    trajectories.detach().float().cpu().numpy(), batch['camera_calibrations'])).to(h.device)
            visible = allowed.any(-1)
            self.last_visual_visible_fraction = visible.detach().float().mean()
            self.last_visual_tokens_per_candidate = allowed.detach().float().sum(-1).mean()
            # Keep masked softmax finite when a candidate leaves all cameras;
            # its complete visual residual is then zeroed below.
            allowed = allowed.clone(); allowed[..., 0] |= ~visible
            b, k, length = allowed.shape
            attention_mask = (~allowed)[:, None].expand(b, self.heads.config.num_heads, k, length).reshape(
                b * self.heads.config.num_heads, k, length)
        delta = block.drop(block.cross(block.norm_q(h), local, local, attn_mask=attention_mask, need_weights=False)[0])
        delta = delta + block.drop(block.ff(block.norm_ff(h + delta)))
        update = self.local_residual_scale() * delta
        if visible is not None: update = update * visible[..., None]
        self.last_branch_update_rms = update.detach().float().square().mean().sqrt()
        self.last_global_query_rms = h.detach().float().square().mean().sqrt()
        h = h + update
        if self.visual_reading == 'global_then_candidate_corridor_blocks':
            if 'path_mask' in batch:
                allowed = batch['path_mask'].bool()
            else:
                from tools.qwen_drive_64.candidate_visual_geometry import batch_corridor_masks
                allowed = torch.from_numpy(batch_corridor_masks(
                    trajectories.detach().float().cpu().numpy(), batch['camera_calibrations'])).to(h.device)
            visible = allowed.any(-1)
            self.last_visual_visible_fraction = visible.detach().float().mean()
            self.last_visual_tokens_per_candidate = allowed.detach().float().sum(-1).mean()
            allowed = allowed.clone(); allowed[..., 0] |= ~visible
            b, k, length = allowed.shape
            attention_mask = (~allowed)[:, None].expand(b, self.heads.config.num_heads, k, length).reshape(
                b * self.heads.config.num_heads, k, length)
            block = self.corridor_block; local = block.norm_scene(visual_memory)
            delta = block.drop(block.cross(block.norm_q(h), local, local,
                                           attn_mask=attention_mask, need_weights=False)[0])
            delta = delta + block.drop(block.ff(block.norm_ff(h + delta)))
            delta = delta * visible[..., None]
            self.last_corridor_update_rms = delta.detach().float().square().mean().sqrt()
            h = h + delta
        if self.history_visual_fusion:
            history = self.history_scene(batch['history_prefix'],self.history_camera.expand(size,-1),
                                         self.history_time.expand(size,-1),self.history_xy.expand(size,-1,-1))
            motion = self.history_motion_encoder(batch['history_motion'].float())[:,None]
            history = torch.cat([history,motion],dim=1)
            previous = h
            h = self.history_block(h,history,torch.ones(history.shape[:2],dtype=torch.bool,device=h.device))
            self.last_history_update_rms = (h-previous).detach().float().square().mean().sqrt()
        if self.candidate_relation_top_k:
            # Compare every native candidate with the current predicted topK.
            # Selection uses learned scores only; labels never enter inference.
            # No candidate slot embedding is added to this relation branch.
            if self.candidate_relation_top_k >= h.shape[1]:
                # All native candidates participate; no V1 score is needed to
                # order the memory of an EPDMS comparison branch.
                alternatives = h
                alternative_mask = torch.ones(h.shape[:2],device=h.device,dtype=torch.bool)
            else:
                with torch.no_grad():
                    normalized = self.heads.scorer_norm(h)
                    if self.heads.config.scorer_head_fp32:
                        with torch.autocast(device_type=h.device.type, enabled=False):
                            prior = self.heads.total_head(normalized.float()).squeeze(-1)
                    else:
                        prior = self.heads.total_head(normalized).squeeze(-1)
                    indices = prior.topk(self.candidate_relation_top_k, dim=-1).indices
                alternatives = h.gather(1, indices[..., None].expand(-1, -1, h.shape[-1]))
                alternative_mask = torch.ones(indices.shape,device=h.device,dtype=torch.bool)
            previous = h
            h = self.candidate_set_block(h, alternatives, alternative_mask)
            self.last_candidate_relation_update_rms = (h-previous).detach().float().square().mean().sqrt()
        agent_outputs = {}
        if self.current_agent_tokens is not None:
            previous = h
            h,agent_outputs = self.current_agent_tokens(h,memory,mask,visual_memory)
            self.last_current_agent_update_rms = (h-previous).detach().float().square().mean().sqrt()
        if self.waypoint_visual is not None:
            point_memory = visual_memory
            if self.waypoint_visual.mode == 'zero':
                # Keep native camera/time/spatial identities, and the same
                # query/FF capacity, while removing image content only from
                # the new reader. The existing visual path stays present.
                point_memory = self.local_scene(torch.zeros_like(batch['dense_prefix']),
                    self.dense_camera.expand(size, -1), self.dense_time.expand(size, -1),
                    self.dense_xy.expand(size, -1, -1))
            h = self.waypoint_visual(h, trajectories, batch['ego'], point_memory,
                                     batch.get('camera_calibrations'))
        coarse_hidden = h
        h = self.heads.scorer_norm(h)
        if self.heads.config.scorer_head_fp32:
            with torch.autocast(device_type=h.device.type, enabled=False):
                total = self.heads.total_head(h.float()).squeeze(-1)
        else:
            total = self.heads.total_head(h).squeeze(-1)
        result = dict(score_logits=total, scores=total.sigmoid(),
                      component_logits=self.heads.component_head(h), risk_logits=self.heads.risk_head(h))
        result.update(agent_outputs)
        if return_hidden: result['coarse_hidden'] = coarse_hidden
        return result

    def forward(self, batch, selection='scorer'):
        if selection not in ('scorer', 'imitation'): raise ValueError('unknown trajectory selector')
        outputs = ({'trajectories': batch['candidate_trajectories'].detach()}
                   if 'candidate_trajectories' in batch else self.generate(batch))
        if selection == 'imitation':
            if 'imitation_logits' not in outputs: raise ValueError('imitation selection requires generated candidates')
            index = outputs['imitation_logits'].argmax(-1); outputs['selected_index'] = index
            outputs['trajectory'] = outputs['trajectories'][torch.arange(len(index), device=index.device), index]
            return outputs
        outputs.update(self.score_trajectories(batch, outputs['trajectories']))
        index = outputs['scores'].argmax(-1); outputs['selected_index'] = index
        outputs['trajectory'] = outputs['trajectories'][torch.arange(len(index), device=index.device), index]
        return outputs
