# SPDX-License-Identifier: Apache-2.0
# Adapted from NVIDIA Alpamayo recipes joint SFT; see SOURCES.md.
"""End-to-end Edge SFT: preserve prefix gradients into vision and language.

The released recipe forcibly detaches expert prefix KV. This independent
subclass overrides that behavior; shared source and checkpoints stay read-only.
Actual distributed training and gradient propagation have not yet been run.
"""
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache
from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge
from alpamayo2edge_sft.models.sft import Alpamayo2EdgeSFTOutput


class EndToEndEdge(TrainableAlpamayo2Edge):
    def set_training_stage(self, training_stage):
        super().set_training_stage(training_stage)
        if training_stage == "joint":
            self.config.cotrain_detach_expert_kv = False
            self.vlm.requires_grad_(True)
            self.expert.requires_grad_(True)

    def _forward_joint(self, tokenized_data, traj_data, labels_mask):
        tokenized_data = self._prepare_vlm_inputs(tokenized_data)
        tokenized_data["input_ids"] = self._fuse_training_trajectories(tokenized_data["input_ids"], traj_data)
        ids = tokenized_data["input_ids"]
        valid = tokenized_data.get("attention_mask", torch.ones_like(ids)).bool()
        anchors = ids.eq(self.config.traj_ids["future_start"]) & valid
        if not torch.all(anchors.sum(1) == 1):
            raise ValueError("Each training sample needs one future-start boundary.")
        columns = anchors.long().argmax(1)
        positions = tokenized_data.get("position_ids")
        if positions is None:
            positions, delta = self.vlm.model.get_rope_index(
                input_ids=ids, mm_token_type_ids=tokenized_data.get("mm_token_type_ids", torch.zeros_like(ids)),
                image_grid_thw=tokenized_data.get("image_grid_thw"),
                video_grid_thw=tokenized_data.get("video_grid_thw"), attention_mask=valid)
            self.vlm.model.rope_deltas = delta
        if positions.ndim == 2:
            positions = positions[None].expand(3, -1, -1)
        tokenized_data["position_ids"] = positions
        outputs = self.vlm.model(**tokenized_data, use_cache=True)
        language = self._vlm_loss(outputs, tokenized_data, labels_mask, joint=True)
        length = int(columns.max().item()) + 1
        # A separate cache object avoids expert append mutating the CE cache;
        # tensor views keep the action loss connected to the causal VLM prefix.
        cache = DynamicCache([(layer.keys[..., :length, :], layer.values[..., :length, :])
                              for layer in outputs.past_key_values.layers])
        visible = valid[:, :length] & (torch.arange(length, device=ids.device)[None] <= columns[:, None])
        rows = torch.arange(ids.shape[0], device=ids.device)
        start = positions[:, rows, columns].amax(0) + 1
        expert = self._run_expert_training(traj_data, SimpleNamespace(past_key_values=cache), visible,
                                          expert_start_positions=start)
        action_loss = expert.loss * self.config.loss_weights.get("future_traj", 1.)
        return Alpamayo2EdgeSFTOutput(
            loss=language.loss + action_loss, logits=expert.logits,
            supervised_logits=language.supervised_logits, future_traj_ce=language.future_traj_ce,
            others_ce=language.others_ce, expert_diffusion=action_loss.detach(), vlm_ce=language.vlm_ce)


def set_four_second_horizon(model):
    """Set BOTH continuous/discrete native spaces to 40 genuine .1 s controls.

Call after loading released weights, before building the data processor. The
per-waypoint learned projections have no horizon-sized learned parameter.
No frozen/extrapolated 4-to-6.4-second labels are manufactured.
"""
    model.expert.action_space.n_waypoints = 40
    model.future_traj_tokenizer.action_space.n_waypoints = 40
    model.config.expert_config.action_space_cfg["n_waypoints"] = 40
    model.config.future_traj_tokenizer_cfg["action_space_cfg"]["n_waypoints"] = 40
    model.config.tokens_per_future_traj = 80
    model.expert.diffusion.x_dims = (40, 2)
