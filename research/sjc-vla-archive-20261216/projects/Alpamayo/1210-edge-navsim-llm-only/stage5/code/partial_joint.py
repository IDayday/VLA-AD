"""Keep the original joint path for full targets and mask the short-target suffix."""

from copy import copy

import torch
import torch.nn.functional as F

from alpamayo2_edge.models.utils import replace_pad_token, tokenize_history_trajectory
from alpamayo2edge_sft.models.expert_masking import noncausal_expert_mask
from alpamayo2edge_sft.models.geometry import CPUCholesky
from alpamayo2edge_sft.models.sft import Alpamayo2EdgeSFTOutput
from joint import JointModel, usable


class PartialJointModel(JointModel):
    def forward(self, tokenized_data, traj_data=None, labels_mask=None, sample_weight=None, **kwargs):
        output = super().forward(tokenized_data, traj_data, labels_mask, **kwargs)
        if sample_weight is not None:
            # DDP plus accumulation averages the fixed batch size; compensate for
            # the zero-weight slots in the final update with the actual sample count.
            output.loss = output.loss * sample_weight
        return output

    def _forward_joint(self, tokenized_data, traj_data, labels_mask):
        steps = int(traj_data.get("valid_steps", 64))
        if steps == 64:
            return super()._forward_joint(tokenized_data, traj_data, labels_mask)
        if steps != 40 or labels_mask is None or tokenized_data["input_ids"].shape[0] != 1:
            raise ValueError("Short supervision requires one 40-step, trajectory-labelled sample")
        ids = tokenized_data["input_ids"]
        anchor = ids.eq(self.config.traj_ids["future_start"]).nonzero(as_tuple=True)[1]
        placeholders = ids.eq(self.config.traj_ids["future_pad"])
        columns = placeholders.nonzero(as_tuple=True)[1]
        if columns.numel() != 128 or not torch.equal(columns, anchor + torch.arange(1, 129, device=ids.device)):
            raise ValueError("Expected 128 contiguous future positions after future_start")
        prefix = torch.arange(ids.shape[1], device=ids.device) <= columns[79]
        tokenized_data = dict(tokenized_data)
        tokenized_data["attention_mask"] = tokenized_data["attention_mask"] & prefix
        labels_mask = labels_mask & placeholders & prefix
        if int(labels_mask.sum()) != 80:
            raise ValueError("The partial trajectory must have exactly 80 supervised token targets")
        action = self.short_actions(traj_data)
        return super()._forward_joint(tokenized_data, dict(traj_data, short_action=action), labels_mask)

    def short_actions(self, traj_data):
        space = copy(self.expert.action_space)
        space.n_waypoints = 40
        arguments = [traj_data[key].flatten(0, 1).float() for key in (
            "ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot")]
        arguments[2] = arguments[2][:, :40]
        arguments[3] = arguments[3][:, :40]
        with CPUCholesky(), torch.autocast(arguments[0].device.type, enabled=False):
            return space.traj_to_action(*arguments).reshape(-1, 40, 2).float()

    def _fuse_training_trajectories(self, input_ids, traj_data):
        short = traj_data.get("short_action")
        if short is None:
            return super()._fuse_training_trajectories(input_ids, traj_data)
        ids = self.config.traj_ids
        with CPUCholesky():
            history = tokenize_history_trajectory(self.history_traj_tokenizer, traj_data, ids["history_id0"])
        input_ids = replace_pad_token(input_ids, history, ids["history_pad"])
        tokenizer = self.future_traj_tokenizer
        low, high = (short.new_tensor(value) for value in (tokenizer.dims_min, tokenizer.dims_max))
        quantized = (((short - low) / (high - low)) * (tokenizer.num_bins - 1)).round().long()
        quantized = quantized.clamp(0, tokenizer.num_bins - 1).flatten(1) + ids["future_id0"]
        values = F.pad(quantized, (0, 48), value=ids["future_id0"])
        return replace_pad_token(input_ids, values, ids["future_pad"])

    def _run_expert_training(self, traj_data, vlm_outputs, cache_attention_mask, expert_start_positions=None):
        short = traj_data.get("short_action")
        if short is None:
            return super()._run_expert_training(
                traj_data, vlm_outputs, cache_attention_mask, expert_start_positions)
        action = F.pad(short, (0, 0, 0, 24))
        output = self.masked_expert(action, vlm_outputs, cache_attention_mask, expert_start_positions)
        if self.training and self.audit_isolation and self.isolation_receipt is None:
            params = dict(self.named_parameters())
            gradients = torch.autograd.grad(output.loss, [
                params["vlm.model.language_model.embed_tokens.weight"],
                params["vlm.lm_head.weight"],
                params["expert.action_out_proj.weight"],
            ], allow_unused=True, retain_graph=True)
            if gradients[0] is not None or gradients[1] is not None or not usable(gradients[2]):
                raise RuntimeError("Short expert backward crossed the language boundary")
            self.isolation_receipt = dict(llm_grad=False, lm_head_grad=False, expert_grad=True)
        return output

    def masked_expert(self, action, vlm_outputs, cache_attention_mask, expert_start_positions):
        targets = self._flow_matching_targets(action)
        projection = self.expert.action_in_proj
        for encoder in (*projection.sinus, projection.timestep_fourier_encoder):
            encoder.freqs = encoder.freqs.to(device=action.device, dtype=torch.float32)
        embeds = projection(targets["noisy_x"], targets["timesteps"])
        positions = torch.arange(64, device=action.device).view(1, 1, 64)
        position_ids = (positions + expert_start_positions.view(1, -1, 1)).expand(3, -1, -1)
        valid_keys = positions[0] < 40
        attention_mask = torch.cat((cache_attention_mask.bool(), valid_keys.expand(action.shape[0], -1)), dim=1)
        noncausal = self.expert.config.expert_non_causal_attention
        kwargs = {"is_causal": False} if noncausal else {}
        with noncausal_expert_mask(self.expert.expert.config, enabled=noncausal):
            hidden = self.expert.expert(
                inputs_embeds=embeds, position_ids=position_ids, attention_mask=attention_mask,
                past_key_values=vlm_outputs.past_key_values, use_cache=True, **kwargs,
            ).last_hidden_state
        pred = self.expert.action_out_proj(hidden).reshape_as(action)
        target = targets["x"][:, :40] - targets["noise"][:, :40]
        loss = F.mse_loss(pred[:, :40].float(), target)
        return Alpamayo2EdgeSFTOutput(loss=loss, logits=pred)
