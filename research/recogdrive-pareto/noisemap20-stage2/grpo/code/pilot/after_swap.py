"""Evaluation-only transplant of the trained high-subset router on the frozen post-RL planner."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from swap_router import combine, ROUTER, digest
from export_bridge import checkpoint
import pilot_eval


def run(root):
    folder = root / "swap"
    folder.mkdir(exist_ok=True)
    donor, donor_sha = checkpoint("High", 50)
    high = torch.load(donor, map_location="cpu", weights_only=False)["state_dict"]
    for step in (0, 128, 192):
        source, src_sha = pilot_eval.resolve(root, "D0", step)
        state = torch.load(source, map_location="cpu", weights_only=False)["state_dict"]
        applied = combine(state, high)
        assert all(
            v is (high[k] if k in ROUTER else state[k]) for k, v in applied.items()
        )
        output = folder / f"swapped-{step}.ckpt"
        if not output.is_file():
            torch.save(
                dict(state_dict=applied, source=src_sha, donor=donor_sha),
                output.with_suffix(".tmp"),
            )
            output.with_suffix(".tmp").replace(output)
        reload = torch.load(output, weights_only=True, map_location="cpu")
        assert reload["source"] == src_sha and reload["donor"] == donor_sha
        assert all(torch.equal(v, reload["state_dict"][k]) for k, v in applied.items())
        proof = dict(
            source=src_sha,
            donor=donor_sha,
            step=step,
            weights=digest(output),
            tensors=sorted(ROUTER),
        )
        (folder / f"audit-{step}.json").write_text(json.dumps(proof, indent=2) + "\n")
        del state, applied, reload
        with patch.object(
            pilot_eval, "resolve", return_value=(output, proof["weights"])
        ):
            pilot_eval.produce(root, "HR", step)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
