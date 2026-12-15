"""Fixed spatial pooling of the final hidden state from native Qwen direct prefill."""
import hashlib
from time import perf_counter

import numpy as np
import torch

from features_online import STATE_KEYS, prompt_and_aux
from qwen_native import CAMERAS, NativeVLM

SLOTS, WIDTH, VISUAL = 64, 2560, 48
MASK = np.r_[np.ones(VISUAL, dtype=bool), np.zeros(4, dtype=bool), np.ones(12, dtype=bool)]
LAYOUT = "qwen-drive-4b-native-direct-3x4-grid2x2-v1"


def span_layout(ids, grids, *, start_id, image_id, end_id, merge, patch_rows):
    """Bind placeholders to the 12 official processor grids in their input order."""
    starts = np.flatnonzero(ids == start_id)
    ends = np.flatnonzero(ids == end_id)
    if len(starts) != 12 or len(ends) != 12 or grids.shape != (12, 3):
        raise ValueError("Native prompt requires exactly twelve delimited image spans")
    spans, seen, expected_patch_rows = [], 0, 0
    for start, end, (times, raw_h, raw_w) in zip(starts, ends, grids, strict=True):
        if start <= seen or end <= start + 1 or times != 1 or raw_h % merge or raw_w % merge:
            raise ValueError("Invalid native Qwen single-image span or grid")
        h, w = int(raw_h // merge), int(raw_w // merge)
        if min(h, w) < 2 or end - start - 1 != h * w or not np.all(ids[start + 1:end] == image_id):
            raise ValueError("Native Qwen image placeholders do not match the merged grid")
        spans.append((int(start + 1), int(end), h, w))
        seen = end
        expected_patch_rows += int(times * raw_h * raw_w)
    if (sum(end - start for start, end, _, _ in spans) != np.count_nonzero(ids == image_id)
            or expected_patch_rows != patch_rows or len(ids) - seen < 13):
        raise ValueError("Native processor emitted unexpected image patches or no usable text tail")
    return spans, int(seen + 1)


def pool_hidden(hidden, spans, suffix):
    """Average every image patch once within a contiguous grid quadrant."""
    pooled = []
    for start, end, h, w in spans:
        image = hidden[start:end].float().reshape(h, w, -1)
        for band in (image[:h // 2], image[h // 2:]):
            for tile in (band[:, :w // 2], band[:, w // 2:]):
                pooled.append(tile.mean((0, 1)))
    visual = torch.stack(pooled)
    text = hidden[suffix:].float()
    bands = torch.tensor_split(text[:-1], 11)
    return torch.cat((visual, visual.new_zeros((4, hidden.shape[-1])),
                      torch.stack([band.mean(0) for band in bands]), text[-1:])).bfloat16()


class NativeFeatures:
    def __init__(self, cache, device, references):
        self.base = NativeVLM(cache, device)
        self.base.model.eval().requires_grad_(False)
        self.processor = self.base.processor
        self.references = references
        self.model = self.base.model
        self.device = self.base.device
        self.width = self.base.bare.width
        if self.width != WIDTH:
            raise ValueError("Release hidden width changed")

    def observation(self, case):
        scene, meta = self.references.load_scene(case)
        history, times, paths, selected, _ = self.references.observations(case)
        if (scene.token != case["token"] or meta["camera_paths"] != paths
                or selected[-1] != 3 or any(not 0 <= index < 4 for index in selected)
                or np.any(times[selected] > times[-1])):
            raise ValueError("Original direct input is outside the released observed window")
        raw_states = [{key: frame[key] for key in STATE_KEYS} for frame in history]
        _, aux = prompt_and_aux({"raw_states": raw_states, "token": case["token"]})
        if "task_navhard_state" in case:
            expected = case["task_navhard_state"]
            _, expected_aux = prompt_and_aux({"raw_states": expected["raw_states"], "token": case["token"]})
            current = paths[self.references.CAMERA_VIEWS[0]][-1]
            if not np.array_equal(aux, expected_aux) or [current] != expected["images"]:
                raise ValueError(f"Native auxiliary input disagrees with the raw evaluation scene {case['token']}")
        return scene, aux

    @torch.inference_mode()
    def one(self, case):
        start = perf_counter()
        scene, aux = self.observation(case)
        delivered = perf_counter()
        cpu = self.base.inputs(scene)
        ids = cpu["input_ids"].numpy()[0]
        grids = cpu["image_grid_thw"].numpy()
        spans, suffix = span_layout(
            ids, grids, start_id=self.processor.vision_start_id, image_id=self.processor.image_token_id,
            end_id=self.processor.vision_end_id, merge=self.model.config.vision_config.spatial_merge_size,
            patch_rows=len(cpu["pixel_values"]),
        )
        prepared = perf_counter()
        gpu = {name: value.to(self.device) for name, value in cpu.items()}
        modality = gpu["input_ids"].eq(self.model.config.image_token_id).long()
        output = self.model(**gpu, mm_token_type_ids=modality, use_cache=True)
        hidden = output.last_hidden_state
        if hidden.shape != (1, len(ids), WIDTH) or hidden.dtype != torch.bfloat16:
            raise ValueError("Unexpected released prefill final-layer hidden state")
        z = pool_hidden(hidden[0], spans, suffix)
        if z.shape != (SLOTS, WIDTH):
            raise ValueError("Invalid Native Qwen pooled feature shape")
        z = z.cpu()
        if not torch.isfinite(z).all():
            raise ValueError(f"Nonfinite native feature {case['token']}")
        return {"z": z.view(torch.uint16).numpy(), "mask": MASK.copy(), "aux": aux,
                "grid": grids.astype(np.int16), "spans": np.asarray(spans, dtype=np.int32),
                "suffix_start": np.int32(suffix), "total_tokens": np.int32(len(ids)),
                "prompt_digest": np.frombuffer(hashlib.sha256(ids.tobytes()).digest(), dtype=np.uint8),
                "seconds": [delivered - start, prepared - delivered, perf_counter() - prepared]}


def check_pool():
    # A coordinate ramp checks odd-size splits and row/column order independently
    # from the mean implementation. Text and padding use separate positions.
    image = torch.tensor([10*y + x for y in range(3) for x in range(5)], dtype=torch.float32)
    text = torch.arange(100, 113, dtype=torch.float32)
    z = pool_hidden(torch.cat([image.repeat(12), text])[:, None],
                    [(offset, offset + 15, 3, 5) for offset in range(0, 180, 15)], 180)
    assert torch.equal(z[:48, 0].float(), torch.tensor([.5, 3, 15.5, 18]).repeat(12))
    assert torch.equal(z[48:52, 0], torch.zeros(4))
    assert z[-1, 0].item() == 112 and z.shape == (64, 1)
