"""Observe the released inference path and replay exact generated token IDs."""

from contextlib import ExitStack
import hashlib
from unittest.mock import patch

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from batch_contract import MAIN_SEED, SEEDS
from policy import HEADS, MODEL_ROOT, Policy

MODE = "reasoning_planning"


def signature(*tensors):
    digest = hashlib.sha256()
    for value in tensors:
        value = value.detach().cpu().contiguous()
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def input_signature(inputs):
    return signature(*(inputs[key] for key in sorted(inputs) if torch.is_tensor(inputs[key])))


class ForceTokens(LogitsProcessor):
    def __init__(self, prompt_length, generated_ids):
        self.prompt_length = prompt_length
        self.generated_ids = generated_ids

    def __call__(self, input_ids, scores):
        index = input_ids.shape[-1] - self.prompt_length
        forced = torch.full_like(scores, -torch.inf)
        forced[:, self.generated_ids[index]] = 0
        return forced


class CaptureTurn:
    """Tap generate and decoder blocks. Forward hooks return None."""

    def __init__(self, model, inputs, *, locations=(), force=None, max_new_tokens=None):
        self.model = model
        self.inputs = inputs
        self.locations = tuple(locations)
        self.force = force
        self.limit = max_new_tokens or model.config.max_reasoning_tokens
        if force is not None and not 0 < len(force) <= self.limit:
            raise ValueError("Replay IDs are incompatible with the generation limit")
        self.positions = {}
        self.vectors = {}
        self.turn = None

    def _generate(self, **kwargs):
        prompt = kwargs["input_ids"].shape[-1]
        if self.force is not None:
            kwargs["logits_processor"] = LogitsProcessorList([ForceTokens(prompt, self.force)])
        generated = self.generate(**kwargs)
        ids = generated.sequences[0, prompt:].tolist()
        if self.force is not None and ids != list(self.force):
            raise RuntimeError("Forced replay diverged from the original token sequence")
        terminators = kwargs["eos_token_id"]
        ends = [i for i, token in enumerate(ids) if token in terminators]
        content = ids[:ends[0]] if ends else ids
        processor = self.model.processor
        ending = [processor.im_end_id, *processor.newline_ids]
        self.cache = generated.past_key_values
        length_before_close = int(self.cache.get_seq_length())
        self.turn = {
            "generated_token_ids": ids,
            "assistant_text": processor.tokenizer.decode(
                content, skip_special_tokens=False, clean_up_tokenization_spaces=False),
            "closed_assistant_token_ids": content + ending,
            "turn_ending_token_ids": ending,
            "appended_to_cache_token_ids": (content + ending)[length_before_close - prompt:],
            "last_valid_token_index": prompt + len(content) + len(ending) - 1,
            "generation_stop": "eos" if ends else "length" if len(ids) == self.limit else "other",
            "stop_token_id": ids[ends[0]] if ends else None,
            "hit_length_limit": len(ids) == self.limit,
            "generation_token_limit": self.limit,
            "prompt_token_count": prompt,
        }
        return generated

    def _forward_positions(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None:
            raise RuntimeError("Expected input IDs at VLM entry")
        requested = kwargs.get("cache_position")
        if requested is None:
            cache = kwargs.get("past_key_values")
            start = int(cache.get_seq_length()) if cache is not None else 0
            positions = range(start, start + ids.shape[-1])
        else:
            start = int(requested.reshape(-1)[0])
            positions = range(start, start + ids.shape[-1])
        self.positions = {}
        for layer, absolute_token in self.locations:
            if absolute_token == "last":
                if self.turn is None:
                    continue
                absolute_token = self.turn["last_valid_token_index"]
            if absolute_token in positions:
                self.positions.setdefault(layer, []).append((absolute_token, absolute_token - positions.start))

    def _save(self, layer, name, values):
        for token, index in self.positions.get(layer, ()):
            self.vectors.setdefault((layer, token), {})[name] = values[0, index].detach().clone()

    def prefill(self):
        vlm = self.model.vlm
        layers = vlm.model.language_model.layers
        if any(not -len(layers) <= layer < len(layers) for layer, _ in self.locations):
            raise ValueError(f"Requested a layer outside the {len(layers)} decoder blocks")
        self.locations = tuple((layer % len(layers), token) for layer, token in self.locations)
        self.generate = vlm.generate
        with ExitStack() as stack:
            stack.enter_context(patch.object(vlm, "generate", self._generate))
            if self.locations:
                stack.callback(vlm.register_forward_pre_hook(self._forward_positions, with_kwargs=True).remove)
            for layer in {layer for layer, _ in self.locations}:
                def hidden(module, args, output, i=layer):
                    self._save(i, "h_post_block", output)

                def activation(module, args, i=layer):
                    self._save(i, "a_down_proj", args[0])

                stack.callback(layers[layer].register_forward_hook(hidden).remove)
                stack.callback(layers[layer].mlp.down_proj.register_forward_pre_hook(activation).remove)
            cache, anchor, reasoning = self.model._prefill_with_reasoning(self.inputs, self.limit)
        length = int(self.cache.get_seq_length())
        if length - 1 != self.turn["last_valid_token_index"] or any(
                pair[0].shape[1] != length for pair in cache):
            raise RuntimeError("Actual expert cache length disagrees with the native assistant turn")
        self.turn.update(cache_length=length, mrope_anchor=anchor[:, 0].tolist(), reasoning=reasoning)
        expected = {(layer, self.turn["last_valid_token_index"] if token == "last" else token)
                    for layer, token in self.locations}
        if expected != self.vectors.keys() or any(len(tensors) != 2 for tensors in self.vectors.values()):
            raise RuntimeError(f"Unavailable layer/token positions: {expected - self.vectors.keys()}")
        return cache, anchor


class RecordedPolicy(Policy):
    def __init__(self, head, *, both=False, weights=MODEL_ROOT, device="cuda"):
        super().__init__(head, weights=weights, mode=MODE, device=device)
        self.experts = {head: self.model.planning_expert}
        if both:
            from qwen_drive.planning_expert import PlanningExpert

            other, = HEADS.keys() - {head}
            cfg = self.model.config
            self.model.planning_expert = PlanningExpert(
                cfg.expert_config, num_future_points=cfg.num_future_points,
                num_history_points=cfg.num_history_points, trajectory_point_dim=cfg.trajectory_point_dim,
                attn_implementation=cfg._attn_implementation,
            ).to(device=self.model.device, dtype=torch.bfloat16).eval()
            self.model.load_planner(weights / HEADS[other])
            self.experts[other] = self.model.planning_expert
            self.model.planning_expert = self.experts[head]

    @torch.no_grad()
    def prepare(self, scene):
        return self.model.processor(scene, with_reasoning=True, device="cpu")

    @torch.no_grad()
    def recorded(self, scene, seeds, *, inputs=None, locations=(), force=None, max_new_tokens=None, force_noise=None):
        if inputs is None:
            inputs = self.prepare(scene)
        identity = input_signature(inputs)
        inputs = {key: value.to(self.model.device) if torch.is_tensor(value) else value
                  for key, value in inputs.items()}
        capture = CaptureTurn(self.model, inputs, locations=locations, force=force, max_new_tokens=max_new_tokens)
        cache, anchor = capture.prefill()
        turn = {**capture.turn, "processed_input_sha256": identity}
        initial_noise = self.model._initial_noise
        answers = {}
        base_expert = self.model.planning_expert
        try:
            for head, expert in self.experts.items():
                self.model.planning_expert = expert
                sample = expert.sample
                for seed in seeds:
                    evidence = {"action_seed": seed}

                    def sampled(**kwargs):
                        noise = kwargs["noise"]
                        if force_noise is not None:
                            noise = torch.as_tensor(force_noise, dtype=noise.dtype, device=noise.device)
                            if noise.shape != kwargs["noise"].shape:
                                raise ValueError("Replay noise shape differs from the expert input")
                            kwargs["noise"] = noise
                        evidence["expert_noise_sha256"] = signature(noise)
                        reference = self.model.config.noise_init_std * initial_noise(
                            1, self.model.config.num_future_points, seed, noise.device)
                        # Compare tensor bytes, including the sign of zero.
                        if not torch.equal(noise.view(torch.int32), reference.view(torch.int32)):
                            evidence["expert_noise"] = noise.tolist()
                        return sample(**kwargs)

                    with patch.object(expert, "sample", sampled):
                        output = self.model._plan_from_cache(
                            cache, anchor, inputs, 1, self.model.config.num_inference_steps, seed)
                    if output.shape != (1, 50, 3) or not np.isfinite(output).all():
                        raise RuntimeError(f"Invalid single-candidate trajectory for {scene.token}")
                    answers[head, seed] = (output[0], {**turn, **evidence})
        finally:
            self.model.planning_expert = base_expert
        return answers, capture.vectors


def cache_identity(turn, vlm_revision):
    return hashlib.sha256(
        f"{vlm_revision}:{turn['processed_input_sha256']}:{turn['closed_assistant_token_ids']}".encode()
    ).hexdigest()
