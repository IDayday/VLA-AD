"""Point the team driver factory at the inertial actor."""

from pathlib import Path


def make_driver(model, environment, cache, decode, vision_cache_frames):
    if decode != "eager" or vision_cache_frames:
        raise ValueError("The inertial Edge actor expects eager inference")
    return ["/bin/bash", str(Path(__file__).with_name("alpasim_actor.sh"))], dict(environment, EDGE_BENCH_CACHE=str(cache))
