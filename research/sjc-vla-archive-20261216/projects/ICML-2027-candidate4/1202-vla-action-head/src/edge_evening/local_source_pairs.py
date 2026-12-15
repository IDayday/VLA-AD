"""Pair the source-frozen local-consensus policies on the full held-out C recordings."""

import numpy as np
import pandas as pd

from transfer_local import SOURCE
from transfer_new import digest, read, unchanged


def summarize():
    freeze = SOURCE / "frozen-policy.json"
    policy = read(freeze)
    home = SOURCE / "evaluations/confirm"
    path = home / "exports.json"
    exported = read(path)
    roster = home / "tokens.npz"
    if exported["bound"] != digest(freeze) or exported["panel"] != digest(roster):
        raise ValueError("The C prediction population changed after source B")
    with np.load(roster, allow_pickle=False) as stored:
        tokens = np.sort(stored["tokens"].astype(str))
    if len(tokens) != 6895 or len(set(tokens)) != len(tokens) or exported["rows"] != len(tokens):
        raise ValueError("Expected the complete C recording projection")

    compared = (policy["single_nomination"], policy["transfer_nomination"])
    controls = ("hard-behavior", "drivor-mean", "six-components")
    protocols = {}
    for version in ("v2", "v1"):
        verified = home / f"{version}-verified.json"
        folder = home / f"native-{version}"
        score_receipt = folder / "complete.json"
        signed, receipt = read(verified), read(score_receipt)
        if (signed["native"] != digest(score_receipt) or signed["rows"] != len(tokens)
                or {k: v["sha256"] for k, v in receipt["predictions"].items()} != exported["files"]):
            raise ValueError(f"The accepted C evaluation changed under {version}")
        values = {}
        for name in (*compared, *controls):
            method = exported["aliases"][name]
            info = receipt["models"][method]
            leaf = folder / method / "per-scene.csv.gz"
            if digest(leaf) != info["files_sha256"][leaf.name]:
                raise ValueError(f"Changed C per-scene receipt for {name}")
            rows = pd.read_csv(leaf, dtype={"token": str}).set_index("token").sort_index()
            score = 100 * rows["score"].to_numpy()
            if not np.array_equal(rows.index.to_numpy(), tokens) or not np.isclose(score.mean(), signed["means"][name], atol=1e-8, rtol=0):
                raise ValueError(f"Mismatching C per-scene coverage or mean for {name}")
            if version == "v2":
                if rows["two_frame_extended_comfort"].notna().sum() != 5750 or signed["extended_comfort"] != 5750:
                    raise ValueError("The C extended-comfort coverage changed")
                recording = rows["log_name"].str.rsplit("_", n=2).str[0]
                if name == compared[0]:
                    recording_order = recording
                elif not recording.equals(recording_order):
                    raise ValueError(f"The recorded C inputs differ for {name}")
            values[name] = score
        groups, indices, counts = np.unique(recording_order, return_inverse=True, return_counts=True)
        if len(groups) != 23:
            raise ValueError("Expected the 23 independent held-out C recordings")
        draws = np.random.default_rng(271106).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
        denominators = draws @ counts
        paired = {}
        for name in compared:
            for other in (*controls, *compared):
                if name == other:
                    continue
                delta = values[name] - values[other]
                sums = np.bincount(indices, weights=delta)
                paired[f"{name} minus {other}"] = {
                    "diff": float(delta.mean()), "ci95": np.quantile(draws @ sums / denominators, [0.025, 0.975]).tolist()
                }
        protocols[version] = {"means": {k: float(v.mean()) for k, v in values.items()}, "paired": paired,
                              "native": digest(score_receipt), "valid_extended_comfort": signed["extended_comfort"]}
    unchanged(SOURCE / "confirm-paired.json", {"status": "C_LOCAL_CONSENSUS_PAIRED_ACCEPTED", "rows": len(tokens),
              "recordings": len(groups), "frozen": digest(freeze), "exports": digest(path), "protocols": protocols})


if __name__ == "__main__":
    summarize()
