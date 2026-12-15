"""Test source-keyed CPU image resize independently of accelerator availability."""

from pathlib import Path
import statistics
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from real_probe import ResizeCache, snapshots
from audit_streams import OUT, ROOT, TASK
from common import bind, once
from policy import fingerprint

sys.path.insert(0, str(TASK / "src/edge_backbone"))
from sft_contract import BATCH, CHECKPOINT, EDGE, OPTICS, RECIPE

sys.path[:0] = [str(BATCH / "selection/code"), str(BATCH / "cache_opt/code"), str(BATCH / "code"),
                str(RECIPE / "recipes"), str(RECIPE / "src"), str(EDGE / "src"), str(OPTICS)]
from alpamayo2_edge.config import Alpamayo2EdgeConfig
from alpamayo2_edge.sample import canonical_frame_order
from alpamayo2edge_sft import processor
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator, Alpamayo2EdgeProcessor
from cache_format import BOUNDS
from generation import OPTIONS
from sft import SFTFeatures


def prepare(model, sample):
    start = perf_counter()
    packed, _, _ = model.prepare_sample({**sample, "camera_pixel_bounds": BOUNDS}, 0)
    elapsed = perf_counter() - start
    return elapsed, {key: fingerprint(value) for key, value in packed["tokenized_data"].items()}


def run():
    torch.set_num_threads(1)
    config = Alpamayo2EdgeConfig.from_pretrained(str(CHECKPOINT))
    config.name_or_path = str(CHECKPOINT)
    frontend = object.__new__(SFTFeatures)
    frontend.model = SimpleNamespace(config=config)
    frontend.agent = SimpleNamespace(processor=Alpamayo2EdgeProcessor(config),
                                     collator=Alpamayo2EdgeCollator(config, 8192, False))
    frontend.canonical_frame_order = canonical_frame_order
    frontend.options = OPTIONS
    source, = (ROOT / "dsw-v2/rank-00/native-soft-mix/receipts").glob("*.json")
    samples = list(snapshots(source))
    prepare(frontend, samples[0][0])
    plain = [prepare(frontend, sample[0]) for sample in samples]
    timings = {"plain_first": [row[0] for row in plain]}
    counts = {}
    for mode in ("raw_rgb_sha", "transport_sha"):
        cache = ResizeCache(processor.resize, use_transport=mode=="transport_sha")
        with patch.object(processor, "resize", cache):
            result = []
            for sample, _, row in samples:
                cache.bind(row)
                result.append(prepare(frontend, sample))
                cache.check()
        if [v for _,v in result] != [v for _,v in plain]:
            raise ValueError(f"{mode} changed native image patch and token outputs")
        timings[mode] = [row[0] for row in result]
        counts[mode] = {"hits": cache.hits, "misses": cache.misses, "key_seconds": cache.key_seconds}
    plain_last = [prepare(frontend, sample[0]) for sample in samples]
    timings["plain_last"] = [row[0] for row in plain_last]
    if [v for _, v in plain_last] != [v for _, v in plain]:
        raise ValueError("Control repeated processor is not bitwise identical")
    if plain[0][1] != samples[0][2]["observation"]["tokens_sha256"]:
        raise ValueError("CPU replay processor differs from real AlpaSim trace at anchor")
    median = {k: statistics.median(v[1:]) for k,v in timings.items()}
    result = {"status": "EXACT_REAL_ALPASIM_PROCESSOR_REPLAY_ACCEPTED", "source": bind(source),
              "num_frames": len(samples), "code": bind(Path(__file__)), "median_warm_s": median,
              "times_s": timings, "cache": counts}
    once(OUT / "cpu-probe.json", result)
    print(result["status"], median, counts, flush=True)


if __name__ == "__main__":
    run()
