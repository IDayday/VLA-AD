"""Run the same anchored nCoC policy used for the previous AlpaSim baseline."""
from pathlib import Path


def make_driver(model, environment, cache, decode, vision_cache_frames):
    if decode != "eager" or vision_cache_frames:
        raise ValueError("Expected the original eager Edge policy")
    return ["/bin/bash", str(Path(__file__).resolve().with_name("alpa_actor.sh"))], dict(
        environment, EDGE_E07_DRIVER_CACHE=str(cache))
