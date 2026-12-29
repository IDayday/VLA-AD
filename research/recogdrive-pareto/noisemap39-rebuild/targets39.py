# SPDX-License-Identifier: Apache-2.0
# Native expert training adapted from NVIDIA Alpamayo recipes; see SOURCES.md.
"""Use the already fitted/resimulated controls for BOTH discrete CE and flow MSE."""
import torch
import torch.nn.functional as F

from alpamayo2_edge.models.utils import replace_pad_token, tokenize_history_trajectory
from alpamayo2edge_sft.models.expert_masking import noncausal_expert_mask
from alpamayo2edge_sft.models.geometry import CPUCholesky
from alpamayo2edge_sft.models.sft import Alpamayo2EdgeSFTOutput


class PreparedTargets:
    def _fuse_training_trajectories(self, input_ids, traj_data):
        action = traj_data.get("r39_action")
        if action is None:
            return super()._fuse_training_trajectories(input_ids, traj_data)
        ids = self.config.traj_ids
        with CPUCholesky():
            history = tokenize_history_trajectory(self.history_traj_tokenizer, traj_data, ids["history_id0"])
        result = replace_pad_token(input_ids, history, ids["history_pad"])
        tokenizer = self.future_traj_tokenizer
        low, high = (action.new_tensor(value) for value in (tokenizer.dims_min, tokenizer.dims_max))
        code = (((action.float() - low) / (high - low)) * (tokenizer.num_bins - 1)).round().long()
        code = code.clamp(0, tokenizer.num_bins - 1).flatten(1) + ids["future_id0"]
        return replace_pad_token(result, code, ids["future_pad"])

    def _run_expert_training(self, traj_data, vlm_outputs, cache_attention_mask, expert_start_positions=None):
        action = traj_data.get("r39_action")
        if action is None:
            return super()._run_expert_training(traj_data, vlm_outputs, cache_attention_mask,
                                                expert_start_positions)
        action = action.float()
        targets = self._flow_matching_targets(action)
        projection = self.expert.action_in_proj
        for encoder in (*projection.sinus, projection.timestep_fourier_encoder):
            encoder.freqs = encoder.freqs.to(device=action.device, dtype=torch.float32)
        embeds = projection(targets["noisy_x"], targets["timesteps"])
        n, steps = action.shape[:2]
        positions = torch.arange(steps, device=action.device).view(1, 1, -1).expand(3, n, -1)
        if expert_start_positions is None:
            delta = vlm_outputs.rope_deltas
            if cache_attention_mask is not None:
                delta = delta - cache_attention_mask.eq(0).sum(-1, keepdim=True)
            delta = delta + vlm_outputs.past_key_values.get_seq_length()
        else:
            delta = expert_start_positions[:, None]
        positions = positions + delta[None].to(action.device)
        mask = None
        if cache_attention_mask is not None:
            mask = torch.cat((cache_attention_mask, cache_attention_mask.new_ones((n, steps))), dim=1)
        noncausal = self.expert.config.expert_non_causal_attention
        with noncausal_expert_mask(self.expert.expert.config, enabled=noncausal):
            result = self.expert.expert(inputs_embeds=embeds, position_ids=positions,
                                       past_key_values=vlm_outputs.past_key_values,
                                       attention_mask=mask, use_cache=True,
                                       **({"is_causal": False} if noncausal else {}))
        prediction = self.expert.action_out_proj(result.last_hidden_state).reshape_as(action)
        loss = F.mse_loss(prediction.float(), targets["x"] - targets["noise"])
        return Alpamayo2EdgeSFTOutput(loss=loss, logits=prediction)
