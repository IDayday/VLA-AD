"""Measure the local preparation stages on fixed real examples from the training roster."""

from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from alpamayo2_edge.config import Alpamayo2EdgeConfig
import mixed_data
from screen import STAGE, read, write


def wrap(function, clock, name):
    def timed(*args, **kwargs):
        start = perf_counter()
        out = function(*args, **kwargs)
        clock[name] += perf_counter() - start
        return out
    return timed


def main():
    run = STAGE / "runs/40-40-20"
    cfg = OmegaConf.load(run / "config/formal.yaml")
    checkpoint = STAGE / "runs/dsw-smoke/checkpoint-4"
    model_cfg = Alpamayo2EdgeConfig.from_pretrained(checkpoint)
    model_cfg.name_or_path = str(checkpoint)
    dataset = instantiate(cfg.data.train_dataset, _partial_=True, _convert_="partial")(model_config=model_cfg)
    clock = defaultdict(float)
    mixed_data.frames_at = wrap(mixed_data.frames_at, clock, "raw_metadata")
    mixed_data.load = wrap(mixed_data.load, clock, "original_index")
    mixed_data.observation = wrap(mixed_data.observation, clock, "image_load_decode")
    dataset.preprocess = wrap(dataset.preprocess, clock, "tokenizer_image_preprocess")
    groups = defaultdict(list)
    for index in np.random.default_rng(26).permutation(len(dataset.order)):
        row, _ = dataset.row_at(int(index))
        family = "PDM" if row[0] == "simscale4" and "_pdm_" in row[1] else (
            "Recovery" if row[0] == "simscale4" else row[0])
        if len(groups[family]) < 12:
            groups[family].append(int(index))
        if len(groups) == 4 and min(map(len, groups.values())) >= 12:
            break
    rows = {}
    for family, indices in groups.items():
        measurements = []
        for index in indices:
            clock.clear()
            start = perf_counter()
            sample = dataset[index]
            measurements.append(dict(clip=sample["clip_id"], elapsed=perf_counter() - start, **clock))
        fields = ("raw_metadata", "original_index", "image_load_decode", "tokenizer_image_preprocess", "elapsed")
        rows[family] = dict(samples=measurements, median_seconds={
            name: median(item.get(name, 0.0) for item in measurements) for name in fields})
        print(family, rows[family]["median_seconds"], flush=True)
    write(STAGE / "records/performance/dsw-input-timing.json", dict(status="PASS", evidence="DSW single worker", sources=rows))


if __name__ == "__main__":
    main()
