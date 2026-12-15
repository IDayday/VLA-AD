"""Run the released single-candidate action path with frozen or corrected tokens."""
import re

import numpy as np
import torch

from common import INTEGRATION, original
import sys

sys.path.insert(0, str(INTEGRATION / "code"))
from audit import RecordedPolicy
from nav_input import load_scene


class Inference:
    def __init__(self):
        torch.set_num_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Bind the inference process to one PPU")
        self.policy = RecordedPolicy("rl")

    def __call__(self, case, seed, text=None):
        base = original(case, seed)
        scene, index = load_scene(case["query"])
        assert index == base["input"]
        policy = self.policy
        processor = policy.model.processor
        ids = base["generated_token_ids"]
        limit = base["generation_token_limit"]
        if text is not None:
            raw = base["assistant_text"]
            if text == raw or re.findall(r"<\|[^<>]*\|>|</?think>", text) != re.findall(r"<\|[^<>]*\|>|</?think>", raw):
                raise ValueError("Corrected text must edit the content and preserve special markers")
            tokenizer = processor.tokenizer
            ids = tokenizer.encode(text, add_special_tokens=False)
            if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
                raise ValueError("Corrected assistant text failed round-trip tokenization")
            terminators = {processor.im_end_id, policy.model.config.vlm_config.text_config.eos_token_id}
            if terminators.intersection(ids) or len(ids) + 1 > limit:
                raise ValueError("Corrected content contains a terminator or exceeds the generation budget")
            ids = [*ids, processor.im_end_id]

        result, _ = policy.recorded(scene, (seed,), force=ids, max_new_tokens=limit,
                                    force_noise=base.get("expert_noise"))
        plan, turn = result["rl", seed]
        for key in ("processed_input_sha256", "expert_noise_sha256", "turn_ending_token_ids"):
            if turn[key] != base[key]:
                raise RuntimeError(f"Frozen inference input diverged at {key}")
        parity = None
        if text is None:
            keys = ("assistant_text", "reasoning", "generated_token_ids", "closed_assistant_token_ids",
                    "cache_length", "last_valid_token_index", "mrope_anchor")
            if any(turn[key] != base[key] for key in keys):
                raise RuntimeError("Original token replay context diverged")
            delta = float(np.max(np.abs(plan - base["native_trajectory"])))
            parity = {"exact": delta == 0, "max_abs_delta": delta}
        elif turn["assistant_text"] != text:
            raise RuntimeError("Executed assistant content differs from the correction")
        return {**turn, "native_trajectory": plan.tolist(), "submitted_trajectory": plan[4:40:5].tolist(),
                "source_sample_id": base["sample_id"], "parity": parity,
                "natural_content_end_index": turn["last_valid_token_index"] - len(turn["turn_ending_token_ids"])}
