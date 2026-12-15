"""Release queued training and evaluation when the two smoke checks pass."""
import json
import math
from pathlib import Path

from dispatch import DATA, GROUPS, ROOT, publish, read, result


def release_training():
    gate = DATA / "training-accepted.json"
    if gate.is_file():
        return
    proofs = {}
    for group in GROUPS:
        outcome = result(f"loopvla-b1-smoke-g{group}")
        if outcome is None:
            return
        if outcome["status"] != "COMPLETE":
            raise RuntimeError(f"Training smoke g{group}: {outcome}")
        proof = ROOT / "work/train-smoke" / f"g{group}" / "end-002.json"
        record = read(proof)
        if not record:
            raise RuntimeError(f"Training smoke g{group} exited without an acceptance record")
        loss = record["metrics"]["train_loss"]
        if record["step"] != 2 or record["status"] != "PASS" or not math.isfinite(loss) or loss <= 0:
            raise RuntimeError(f"Training smoke g{group}: {record}")
        proofs[group] = {"node": outcome["node"], "receipt": str(proof), "train_loss": loss}
    publish(gate, {"status": "PASS", "groups": proofs})
    print("ACCEPTED 16-card training", json.dumps(proofs), flush=True)


def release_evaluation():
    gate = DATA / "evaluation-accepted.json"
    if gate.is_file():
        return
    outcome = result("loopvla-b1-eval-smoke")
    if outcome is None:
        return
    if outcome["status"] != "COMPLETE":
        raise RuntimeError(f"Evaluation smoke: {outcome}")
    import numpy as np

    dlc = ROOT / "work/dlc-eval-smoke"
    dsw = ROOT / "work/dsw-eval-g3"
    rec = read(dlc / "accepted.json")
    if rec["gpu_processes_per_card"] != 4 or rec["cpu_scorers_total"] != 32:
        raise RuntimeError("Evaluation smoke used different concurrency")
    if any(rec[k]["coverage"] != 512 for k in ("v1", "v2")):
        raise RuntimeError("Incomplete evaluation smoke")
    with np.load(dlc / "pred/00000.npz") as multi, np.load(dsw / "pred/00000.npz") as single:
        size = len(single["token"])
        np.testing.assert_array_equal(multi["token"][:size], single["token"])
        np.testing.assert_array_equal(multi["plan"][:size], single["plan"])
    publish(gate, {
        "status": "PASS", "receipt": str(dlc / "accepted.json"), "node": outcome["node"],
        "trajectory_parity_samples": size, "scoring_overlap": rec["observed_scoring_overlap"],
    })
    print("ACCEPTED concurrent evaluation", flush=True)
