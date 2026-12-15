"""Four training architectures sharing the Edge backbone and DrivoR blocks."""
from contextlib import contextmanager, nullcontext
import sys
import types

import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.cosmos3_edge.modeling_cosmos3_edge import apply_rotary_pos_emb
from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge
from alpamayo2_edge.models.utils import fuse_traj_tokens

from assets import CHECKPOINT, DRIVOR, V2_GROUPS

reference = types.ModuleType("drivor_reference")
reference.__path__ = [str(DRIVOR / "navsim/agents/drivoR")]
sys.modules[reference.__name__] = reference
from drivor_reference.transformer_decoder import Block
from drivor_reference.layers.utils.mlp import MLP

V1 = ("NC", "DAC", "DDC", "TTC", "EP", "Comfort")
V2 = ("NC", "DAC", "DDC", "TTC", "EP", "TLC", "LK", "HC")
KV_LAYERS = (6, 13, 20, 27)


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 32, bias=False)
        self.b = nn.Linear(32, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


class ActionBlock(Block):
    def __init__(self, kv):
        super().__init__(dim=256, num_heads=1, proj_drop=0.1, drop_path=0.2)
        self.kv = kv
        if kv:
            del self.cross_attn, self.cross_attn_norm_kv
            self.query = nn.Linear(256, 2048, bias=False)
            self.output = nn.Linear(2048, 256, bias=False)

    def forward(self, x, context, valid, rotary):
        x = x + self.self_attn_drop_path(self.self_attn_ls(self.self_attn(self.self_attn_norm(x))))
        query = self.cross_attn_norm_q(x)
        if self.kv:
            key, value = context
            query = self.query(query).reshape(x.shape[0], x.shape[1], 16, 128).transpose(1, 2)
            cos, sin = rotary
            # The cached keys are already rotated. Rotate only the action query.
            query, _ = apply_rotary_pos_emb(query, query, cos, sin)
            result = F.scaled_dot_product_attention(query, key.repeat_interleave(2, dim=1),
                                                    value.repeat_interleave(2, dim=1),
                                                    attn_mask=valid[:, None, None, :])
            cross = F.dropout(self.output(result.transpose(1, 2).reshape_as(
                query.transpose(1, 2).flatten(-2))), 0.1, self.training)
        else:
            memory = self.cross_attn_norm_kv(context)
            cross = self.cross_attn.proj_drop(self.cross_attn.attn(
                query, memory, memory, key_padding_mask=~valid, need_weights=False)[0])
        x = x + self.cross_attn_drop_path(self.cross_attn_ls(cross))
        return x + self.mlp_drop_path(self.mlp_ls(self.mlp(self.mlp_norm(x))))


class Decoder(nn.Module):
    def __init__(self, kv):
        super().__init__()
        self.layers = nn.ModuleList(ActionBlock(kv) for _ in range(4))

    def forward(self, x, context, valid, rotary=None):
        for index, layer in enumerate(self.layers):
            x = layer(x, context[index] if layer.kv else context, valid, rotary)
        return x


class CandidateScorer(nn.Module):
    def __init__(self, kv, metrics):
        super().__init__()
        self.geometry = nn.Sequential(nn.Linear(24, 1024), nn.ReLU(), nn.Linear(1024, 256))
        self.decoder = Decoder(kv)
        # Keep shared metric initializations identical in G1 and G5.
        self.heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 1))
            for name in sorted(set(V1) | set(V2))
        })
        for name in set(self.heads) - set(metrics):
            del self.heads[name]
        self.metrics = metrics

    def forward(self, proposals, ego, context, mask, rotary=None):
        features = self.decoder(self.geometry(proposals.detach().flatten(-2)), context, mask, rotary)
        features = features + ego[:, None]
        return torch.cat([self.heads[name](features) for name in self.metrics], dim=-1)


@contextmanager
def vision_registers(vision, registers, lengths):
    """Read detached image keys and values without affecting image queries."""
    hooks = []
    state = registers
    captured = {}
    # Group frames with the same size for batched register attention.
    groups = {}
    offsets = [0]
    for index, count in enumerate(lengths):
        offsets.append(offsets[-1] + count)
        groups.setdefault(count, []).append(index)
    grouped = []
    for count, indices in groups.items():
        frame_ids = torch.tensor(indices, device=registers.device)
        patch_ids = torch.tensor([offsets[i] for i in indices], device=registers.device)[:, None]
        grouped.append((frame_ids, patch_ids + torch.arange(count, device=registers.device)))

    def capture(name):
        def store(_module, _inputs, output):
            captured[name] = output.detach()
        return store

    def update(layer, _inputs, _output):
        nonlocal state
        # The upstream image tower is frozen. Track only the state of the registers.
        with torch.set_grad_enabled(registers.requires_grad):
            attn = layer.self_attn
            image_key, image_value = captured["k"], captured["v"]
            nhead, width = attn.num_heads, attn.head_dim

            def split(x):
                return x.reshape(x.shape[0], x.shape[1], nhead, width).transpose(1, 2)

            normalized = layer.layer_norm1(state)
            q = split(attn.q_proj(normalized))
            reg_k = split(attn.k_proj(normalized))
            reg_v = split(attn.v_proj(normalized))
            updates = []
            indices = []
            for frame_ids, patch_ids in grouped:
                key = torch.cat([split(image_key[patch_ids]), reg_k[frame_ids]], dim=2)
                value = torch.cat([split(image_value[patch_ids]), reg_v[frame_ids]], dim=2)
                result = F.scaled_dot_product_attention(q[frame_ids], key, value)
                updates.append(result.transpose(1, 2).reshape(len(frame_ids), 16, nhead * width))
                indices.append(frame_ids)
            patch_read = torch.cat(updates)[torch.cat(indices).argsort()]
            state = state + attn.out_proj(patch_read)
            state = state + layer.mlp(layer.layer_norm2(state))
            captured.clear()

    for layer in vision.encoder.layers:
        hooks.extend((layer.self_attn.k_proj.register_forward_hook(capture("k")),
                      layer.self_attn.v_proj.register_forward_hook(capture("v")),
                      layer.register_forward_hook(update)))
    try:
        yield lambda: vision.post_layernorm(state)
    finally:
        for hook in hooks:
            hook.remove()


class Planner(nn.Module):
    def __init__(self, group):
        super().__init__()
        self.group = group
        self.kv = group in ("g2", "g2v2")
        self.edge = TrainableAlpamayo2Edge.from_pretrained(
            str(CHECKPOINT), dtype=torch.float32, attn_implementation="sdpa", require_complete_weights=True)
        del self.edge.vlm.lm_head, self.edge.expert
        self.edge.requires_grad_(False)
        vision = self.edge.vlm.model.visual
        assert len(vision.encoder.layers) == 27
        for index, layer in enumerate(self.edge.vlm.model.language_model.layers):
            attention = layer.self_attn
            attention.v_proj = LoRA(attention.v_proj)
            if not self.kv or index != 27:
                attention.q_proj = LoRA(attention.q_proj)
        self.generator_ego = nn.Linear(11, 256)
        self.scene_projection = nn.Linear(2048, 256) if not self.kv else None
        self.queries = nn.Embedding(64, 256)
        self.generator = Decoder(self.kv)
        self.trajectory = MLP(256, 1024, 24)
        if group == "g34":
            self.scorers = nn.ModuleDict({key: CandidateScorer(False, V1) for key in ("g3", "g4")})
            self.scorer_ego = nn.ModuleDict({key: nn.Linear(11, 256) for key in self.scorers})
            self.visual_projection = nn.Linear(2048, 256)
            self.register_projection = nn.Linear(1152, 256)
            self.camera_embed = nn.Embedding(6, 256)
            self.visual_time = nn.Embedding(4, 256)
            self.register_time = nn.Embedding(4, 256)
            self.registers = nn.Parameter(torch.empty(6, 16, 1152))
            nn.init.normal_(self.registers, std=0.02)
        else:
            self.scorers = nn.ModuleDict({group: CandidateScorer(self.kv, V2 if group in V2_GROUPS else V1)})
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.edge.vlm.model.visual.eval()
        self.edge.vlm.model.projector.eval()
        return self

    def forward(self, batch, use_registers=True):
        vlm = self.edge.vlm.model
        tok = batch["tokenized"]
        ids = tok["input_ids"]
        valid = tok["attention_mask"].bool()
        config = self.edge.config
        ids = fuse_traj_tokens(self.edge.history_traj_tokenizer, self.edge.future_traj_tokenizer,
                              ids, batch["history"], config.traj_ids)
        grid = tok["image_grid_thw"]
        types = tok.get("mm_token_type_ids", ids.eq(vlm.config.image_token_id).long())
        lengths = grid.prod(-1).tolist()
        do_registers = self.group == "g34" and use_registers
        registers = self.registers[batch["cameras"]] if do_registers else None
        ctx = vision_registers(vlm.visual, registers, lengths) if do_registers else nullcontext()
        with ctx as read_registers:
            with torch.no_grad():
                visual = vlm.get_image_features(tok["pixel_values"], grid).pooler_output
            register_features = read_registers() if do_registers else None
        image_features = torch.cat(visual)
        embeds = vlm.get_input_embeddings()(ids)
        place, _ = vlm.get_placeholder_mask(ids, embeds, image_features=image_features)
        embeds = embeds.masked_scatter(place, image_features.to(embeds))
        positions, _ = vlm.get_rope_index(ids, mm_token_type_ids=types, image_grid_thw=grid,
                                          attention_mask=valid)
        outputs = vlm.language_model(inputs_embeds=embeds, attention_mask=valid,
                                     position_ids=positions, use_cache=self.kv)
        rotary = None
        if self.kv:
            layers = outputs.past_key_values.layers
            context = [(layers[i].keys, layers[i].values) for i in KV_LAYERS]
            # The action prefix starts one position after the existing anchor.
            rotary = vlm.language_model.rotary_emb(embeds, positions[:, :, -1:] + 1)
        else:
            context = self.scene_projection(outputs.last_hidden_state)
        ego = self.generator_ego(batch["ego"])
        proposals = self.trajectory(self.generator(self.queries.weight[None] + ego[:, None],
                                                    context, valid, rotary)).reshape(-1, 64, 8, 3)
        if self.group != "g34":
            return proposals, {self.group: self.scorers[self.group](proposals, ego, context, valid, rotary)}
        # Microbatch size one uses the raw packed order. Every frame belongs to this sample.
        if ids.shape[0] != 1:
            raise ValueError("G3/G4 expect a single packed scene per rank")
        camera_time = self.camera_embed(batch["cameras"]) + self.visual_time(batch["times"])
        dense = self.visual_projection(image_features) + camera_time.repeat_interleave(
            torch.tensor([x.shape[0] for x in visual], device=ids.device), dim=0)
        scores = {}
        for key, features in (("g3", dense), ("g4", register_features)):
            if features is None:
                continue
            if key == "g4":
                features = (self.register_projection(features) + self.register_time(batch["times"])[:, None]).flatten(0, 1)
            mask = torch.ones((1, features.shape[0]), dtype=torch.bool, device=ids.device)
            scores[key] = self.scorers[key](proposals, self.scorer_ego[key](batch["ego"]), features[None], mask)
        return proposals, scores


def ranking(logits, v2):
    metrics = dict(zip(V2 if v2 else V1, logits.float().sigmoid().unbind(-1), strict=True))
    score = 5*metrics["EP"] + 5*metrics["TTC"]
    if v2:
        return metrics["NC"]*metrics["DAC"]*metrics["DDC"]*metrics["TLC"] * (
            score + 2*metrics["LK"] + 2*metrics["HC"]) / 14
    return metrics["NC"]*metrics["DAC"]*(score + 2*metrics["Comfort"]) / 12
