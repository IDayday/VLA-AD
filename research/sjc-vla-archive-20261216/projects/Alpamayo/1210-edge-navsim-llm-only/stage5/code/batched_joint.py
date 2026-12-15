"""Batch two trajectories while retaining each sample's original supervision."""

import torch
import torch.nn.functional as F

from alpamayo2edge_sft.models.expert_masking import noncausal_expert_mask
from alpamayo2edge_sft.models.geometry import CPUCholesky
from alpamayo2edge_sft.models.sft import Alpamayo2EdgeSFTOutput, IGNORE_INDEX, future_traj_loss_mask
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator
from joint import JointModel
from partial_joint import PartialJointModel


class BatchedMixedCollator(Alpamayo2EdgeCollator):
    def __call__(self, samples):
        steps = tuple(sample["steps"] for sample in samples)
        padded = []
        for sample, length in zip(samples, steps, strict=True):
            if length not in (40, 64):
                raise ValueError(f"Unsupported future length: {length}")
            row = dict(sample)
            for key in ("ego_future_xyz", "ego_future_rot"):
                value = sample[key]
                if value.shape[1] != length:
                    raise ValueError(f"Unexpected future tensor shape for {key}: {value.shape}")
                padding = value.new_zeros((value.shape[0], 64 - length, *value.shape[2:]))
                row[key] = torch.cat((value, padding), dim=1)
            padded.append(row)
        batch = super().__call__(padded)
        batch["traj_data"]["valid_lengths"] = steps
        batch["sample_weight"] = torch.tensor([sample["sample_weight"] for sample in samples], dtype=torch.float32)
        return batch


def per_sample_mean(values, mask):
    return torch.where(mask, values, 0).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)


class BatchedJointModel(PartialJointModel):
    def forward(self, tokenized_data, traj_data, labels_mask, sample_weight, **kwargs):
        return JointModel.forward(self, tokenized_data, dict(traj_data, sample_weight=sample_weight),
                                  labels_mask, **kwargs)

    def _forward_joint(self, tokenized_data, traj_data, labels_mask):
        lengths = traj_data["valid_lengths"]
        ids = tokenized_data["input_ids"]
        valid_steps = torch.tensor(lengths, device=ids.device)
        short = valid_steps.eq(40)[:, None]
        anchors = ids.eq(self.config.traj_ids["future_start"]).to(torch.int64).argmax(dim=1, keepdim=True)
        distance = torch.arange(ids.shape[1], device=ids.device) - anchors
        placeholders = ids.eq(self.config.traj_ids["future_pad"])
        expected_placeholders = (distance >= 1) & (distance <= 128)
        if ((placeholders != expected_placeholders) & short).any():
            raise ValueError("Short rows must have 128 contiguous future placeholders")
        prefix = distance <= 80
        labels_mask = labels_mask & (~short | (placeholders & prefix))
        if (short[:, 0] & labels_mask.sum(dim=1).ne(80)).any():
            raise ValueError("Short rows must supervise exactly 80 trajectory tokens")
        tokenized_data = dict(tokenized_data, attention_mask=tokenized_data["attention_mask"] & (~short | prefix))

        rows = []
        for i, length in enumerate(lengths):
            row = {key: traj_data[key][i:i + 1] for key in (
                "ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot",
            )}
            if length == 40:
                row["short_action"] = self.short_actions(row)
            rows.append(row)
        weights = traj_data["sample_weight"]
        local = dict(rows=rows, valid_steps=valid_steps, sample_weight=weights)
        result = JointModel._forward_joint(self, tokenized_data, local, (labels_mask, weights))
        result.expert_diffusion = local["unweighted_expert_loss"] * self.config.loss_weights.get("future_traj", 1.0)
        return result

    def _fuse_training_trajectories(self, input_ids, traj_data):
        return torch.cat([super(BatchedJointModel, self)._fuse_training_trajectories(ids[None, :], row)
                          for ids, row in zip(input_ids, traj_data["rows"], strict=True)])

    def _vlm_loss(self, outputs, tokenized_data, labels_mask, *, joint=False):
        labels_mask, weights = labels_mask
        labels = torch.where(labels_mask, tokenized_data["input_ids"], IGNORE_INDEX)
        predictors = labels[:, 1:].ne(IGNORE_INDEX)
        if not tokenized_data["attention_mask"][:, :-1][predictors].all():
            raise ValueError("A supervised token was predicted from padding")
        logits = self.vlm.lm_head(outputs.last_hidden_state[:, :-1][predictors])
        cap = float(getattr(self.config, "logit_cap", 0.0))
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        target = labels[:, 1:][predictors].contiguous()
        trajectory = future_traj_loss_mask(labels, self.config.traj_ids, self.config.future_vocab_size,
                                           self.config.vlm_config.text_config.eos_token_id)[:, 1:][predictors]
        token_loss = F.cross_entropy(logits.float(), target, reduction="none")
        owner = predictors.nonzero(as_tuple=True)[0]
        by_sample = owner[None, :] == torch.arange(labels.shape[0], device=labels.device)[:, None]
        token_weights = getattr(self.config, "lm_token_loss_weights", None)
        objective = token_loss
        if token_weights:
            objective = objective * torch.where(trajectory, token_weights["future_traj"], token_weights["text"])
        scale = self.config.loss_weights.get("others", 1.0)
        rows = per_sample_mean(objective, by_sample) * scale
        with torch.no_grad():
            trajectory_loss = per_sample_mean(token_loss, by_sample & trajectory).mean() * scale
            other_loss = per_sample_mean(token_loss, by_sample & ~trajectory).mean() * scale
        return Alpamayo2EdgeSFTOutput(loss=(rows * weights).mean(), supervised_logits=logits,
                                     future_traj_ce=trajectory_loss, others_ce=other_loss, vlm_ce=rows.detach().mean())

    def _run_expert_training(self, traj_data, vlm_outputs, cache_attention_mask, expert_start_positions=None):
        rows = []
        with CPUCholesky(), torch.autocast(cache_attention_mask.device.type, enabled=False):
            for row in traj_data["rows"]:
                if "short_action" in row:
                    action = F.pad(row["short_action"], (0, 0, 0, 24))
                else:
                    action = self.expert.action_space.traj_to_action(
                        row["ego_history_xyz"].float(), row["ego_history_rot"].float(),
                        row["ego_future_xyz"].float(), row["ego_future_rot"].float(),
                    ).reshape(1, 64, 2).float()
                rows.append(action)
            action = torch.cat(rows)
            targets = self._flow_matching_targets(action)
        projection = self.expert.action_in_proj
        for encoder in (*projection.sinus, projection.timestep_fourier_encoder):
            encoder.freqs = encoder.freqs.to(device=action.device, dtype=torch.float32)
        embeds = projection(targets["noisy_x"], targets["timesteps"])
        positions = torch.arange(64, device=action.device)
        position_ids = (positions[None, :] + expert_start_positions[:, None])[None, :, :].expand(3, -1, -1)
        valid = positions[None, :] < traj_data["valid_steps"][:, None]
        attention_mask = torch.cat((cache_attention_mask.bool(), valid), dim=1)
        noncausal = self.expert.config.expert_non_causal_attention
        kwargs = {"is_causal": False} if noncausal else {}
        with noncausal_expert_mask(self.expert.expert.config, enabled=noncausal):
            hidden = self.expert.expert(
                inputs_embeds=embeds, position_ids=position_ids, attention_mask=attention_mask,
                past_key_values=vlm_outputs.past_key_values, use_cache=True, **kwargs,
            ).last_hidden_state
        pred = self.expert.action_out_proj(hidden).reshape_as(action)
        target = targets["x"] - targets["noise"]
        losses = per_sample_mean((pred.float() - target).square().mean(dim=-1), valid)
        traj_data["unweighted_expert_loss"] = losses.detach().mean()
        return Alpamayo2EdgeSFTOutput(loss=(losses * traj_data["sample_weight"]).mean(), logits=pred)
