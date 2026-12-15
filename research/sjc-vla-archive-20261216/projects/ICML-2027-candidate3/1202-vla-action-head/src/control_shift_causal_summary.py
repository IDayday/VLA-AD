"""Verify the original pilot replay and summarize the additional 128 TRAIN scenes."""

from io import BytesIO

from clean_bank import score
from control_shift import EVIDENCE
from control_shift_causal import descriptive
import numpy as np


def load(directory):
    path = directory / "diagnostic.npz"
    meta = score.read(directory / "summary.json")
    payload = score.retry(path.read_bytes)
    if meta["status"] != "PASS" or score.sha256(payload).hexdigest() != meta["label_artifact_sha256"]:
        raise ValueError("Changed causal panel evidence")
    return np.load(BytesIO(payload), allow_pickle=False)


def main():
    extended = EVIDENCE / "causal-train-148"
    with load(EVIDENCE / "causal-train-20") as pilot, load(extended) as full:
        for field in ("token", "session", "candidate_ids", "metrics", "reference", "human_override", "ranking"):
            np.testing.assert_array_equal(pilot[field], full[field][:20])
        if len(full["token"]) != 148 or len(set(full["token"].tolist())) != 148:
            raise ValueError("The held-instrumentation panel must add 128 disjoint labels")
        _, _, records, by_mode = descriptive(full["metrics"][20:], full["reference"][20:], full["human_override"][20:])
        for row in records:
            row.pop("per_scene")
        summary = {"status": "PASS", "scenes": 128, "recordings": len(set(full["session"][20:].tolist())),
                   "original20_bitwise_reproduced": True, "combination_note": "held scenarios exclude all 20 debugging scenarios",
                   "comparisons": records, "reference_and_human_by_mode": by_mode,
                   "source_sha256": score.digest(extended / "diagnostic.npz")}
    score.dump(extended / "additional128.json", summary)


if __name__ == "__main__":
    main()
