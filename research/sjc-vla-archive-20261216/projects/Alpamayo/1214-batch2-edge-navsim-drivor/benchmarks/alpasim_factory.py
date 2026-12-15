"""Construct a team single-eval driver process using the selected action head."""

from pathlib import Path


def make_driver(model, environment, cache, decode, vision_cache_frames):
    if decode != "eager" or vision_cache_frames:
        raise ValueError("The cross-benchmark Edge actor expects eager inference")
    actor = Path(__file__).resolve().with_name("alpasim_actor.sh")
    return ["/bin/bash", str(actor)], dict(environment, EDGE_BENCH_CACHE=str(cache))
