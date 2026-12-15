"""Reuse identical resized observations and prompt templates in the nCoC input path."""
from collections import OrderedDict

import numpy as np
import torch
from torchvision.transforms.functional import InterpolationMode, resize
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from alpamayo2edge_sft.processor import normalize_image_patches
from navsim_data import RAW, image_at, observation, resample


class FastObservation:
    def __init__(self, processor, bounds, options):
        self.processor = processor
        self.bounds = bounds
        self.options = options
        self.templates = {}
        self.recent = OrderedDict()

    def __call__(self, root, log, indices, views, history, command):
        im = self.processor.processor.image_processor
        factors = im.patch_size * im.merge_size
        images = []
        decoded = {}
        for cam in RAW:
            frame_slots = (0, 1, 2, 2, 3) if cam in (1, 6) else (1, 2, 3)
            for slot in frame_slots:
                key = (log, indices[slot], cam)
                prepared = self.recent.get(key)
                if prepared is None:
                    # A front frame may be consumed by the crop and full-view slots.
                    rgb = image_at(root, views[slot], cam, False, decoded.setdefault(slot, {}))
                    frame = torch.from_numpy(rgb).permute(2, 0, 1)
                    shape = smart_resize(*frame.shape[-2:], factor=factors,
                                         min_pixels=self.bounds[cam][0], max_pixels=self.bounds[cam][1])
                    prepared = resize(frame, shape, interpolation=InterpolationMode.BICUBIC).contiguous()
                    self.recent[key] = prepared
                    if len(self.recent) > 40:
                        self.recent.popitem(last=False)
                else:
                    self.recent.move_to_end(key)
                images.append(prepared)
        template_key = (command, tuple(tuple(frame.shape[-2:]) for frame in images))
        if template_key not in self.templates:
            full_sample = observation(root, views, history, command, False, self.bounds)
            official = self.processor.preprocess(full_sample, **self.options)
            self.templates[template_key] = {k:v for k,v in official.items() if k != "pixel_values"}
            return full_sample["ego_history_xyz"], full_sample["ego_history_rot"], official
        packed = im(images=images, do_resize=False, do_rescale=False, do_normalize=False, return_tensors="pt")
        tokens = dict(self.templates[template_key])
        if not torch.equal(packed["image_grid_thw"], tokens["image_grid_thw"]):
            raise ValueError("Image grids disagree with the nCoC prompt template")
        tokens["pixel_values"] = normalize_image_patches(packed["pixel_values"], im)
        xyz, rot = resample(np.arange(-3,1)*500000, history, np.arange(-19,1)*100000)
        return xyz, rot, tokens
