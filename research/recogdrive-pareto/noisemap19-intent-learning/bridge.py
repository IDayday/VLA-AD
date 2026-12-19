"""Server-side C2 and V1 bridge for the archived multi-solution archive.

Imports of the private model and maps are lazy. Use the prior research
environment with LAST pointing at the *original* intent run. Single process
per device, no process group. The simulator is stateful and not thread-safe.
"""

from functools import lru_cache
import os
from pathlib import Path
import sys




@lru_cache(maxsize=1)
def _environment():
    if not __debug__:
        raise RuntimeError("Historical runtime checks require Python without -O")
    p = Path(__file__).resolve().parent.parent
    dirs = [
        "noisemap19-grpo-results/src", "noisemap19-grpo",
        "noisemap19-intent-results/src", "noisemap19-intent",
        "noisemap19-icml-results/src", "noisemap19-icml",
        "noisemap19-results/src", "noisemap19-followup",
        "code/noisemap19", "code/b14", "code",
    ]
    sys.path[:0] = [str(p / name) for name in dirs]
    os.environ["K"] = str(p / "noisemap19-followup")
    os.environ.setdefault("SLOT", "B")
    last = Path(os.environ["LAST"]).resolve()
    if last == Path(os.environ["RUN_ROOT"]).resolve():
        raise ValueError("Choose a different RUN_ROOT for the new experiment")
    return last


def create():
    """Return the frozen C2 planner and a loader preserving order and duplicates."""
    _environment()
    import engine19 as e

    torch = e.torch
    model = e.create().eval().requires_grad_(False)
    if model.config.sampling_method != "ddim" or model.ddim_t.tolist() != [80, 60, 40, 20, 0]:
        raise ValueError("Expected five-step DDIM from the frozen C2 experiment")

    # Equivalent to core.batch for observation fields. Never even read r["gt"].
    # Cache CPU tensors only, at roughly 17 MB per scene with FP32 features.
    @lru_cache(maxsize=int(os.environ.get("INTENT_CACHE_ROWS", "32")))
    def load(token):
        path = e.c.CACHE / token[:2] / (token + ".pt")
        obj = e.c.retry(lambda: torch.load(path, map_location="cpu", weights_only=True))
        if obj["token"] != token:
            raise ValueError("Frozen feature cache token mismatch")
        x = obj["features"]
        return x["last_hidden_state"], x["history_trajectory"], x["status_feature"]

    @torch.no_grad()
    def getctx(rows):
        batch = [load(r["token"]) for r in rows]
        h, his, status = [
            torch.stack(values).to(e.dev, dtype=torch.float32)
            for values in zip(*batch)
        ]
        if h.shape != (len(batch), 2800, 1536):
            raise ValueError(f"Unexpected frozen feature shape {tuple(h.shape)}")
        action_input = e.c.BatchFeature(data={
            "his_traj": his.flatten(1), "status_feature": status,
        })
        return {"vl_features": h, "action_input": action_input}

    return model, getctx
