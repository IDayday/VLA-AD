"""Reconcile the expanded and original policies on the exact external populations."""
import csv
import sys

import numpy as np

from capture import digest
from recording_stats import grouped
from source import HOME, ORIGINAL, read, write


NAME = {"a": "human-six-e10-a00", "b": "proposal-ensemble-se2-mean"}
NS = ORIGINAL / "runtime/edge-external/navsafe"
WAYMO = {
    "a": ORIGINAL / "runtime/edge-waymo/extensions",
    "b": ORIGINAL / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD",
}


def arm(mode, role):
    return f"c4-scale-{mode}-{role}-p6-r3"


def checked(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"External score evidence changed at {path}")
    return path


def csv_table(path, index):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row[index]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate scored case at {path}")
    return indexed


def first_navsafe(batches, model):
    first = {}
    for batch in batches:
        for path in batch.glob(f"episodes/*/{model}/accepted.json"):
            row = read(path)
            if row["token"] in first:
                raise ValueError(f"Duplicate NavSafe initial observation at {path}")
            first[row["token"]] = row["observed"]["first"]
    return first


def navsafe():
    expanded = HOME / "runtime/edge-external/navsafe/synthetic"
    new_receipt = expanded / "aggregate/complete.json"
    if not new_receipt.is_file():
        return None
    original = NS / "human-final-a/matched-with-b/complete.json"
    new, old = read(new_receipt), read(original)
    old_scores = csv_table(checked(original.with_name("paired-scenes.csv"), old["csv"]["sha256"]), "case")
    new_scores = csv_table(checked(new_receipt.with_name("paired-scenes.csv"), new["paired_scenes_sha256"]), "token")
    if not old["first_camera_history_and_state_verified_on_each_case"] or set(old_scores) != set(new_scores):
        raise ValueError("Team NavSafe evaluation populations differ")
    original_root = NS / "human-final-a"
    original_first = first_navsafe((original_root / "paired-gate-v1", *original_root.glob("balanced-shard-*")), NAME["a"])
    if set(original_first) != set(old_scores):
        raise ValueError("Original NavSafe initial observations are incomplete")
    result = {}
    for role, original_name in NAME.items():
        model = arm("synthetic", role)
        start = first_navsafe((expanded / "gate", *expanded.glob("shard-*")), model)
        if start != original_first:
            raise ValueError("NavSafe initial observations differ from the original A and B")
        original_valid = {token: float(row[original_name]) for token, row in old_scores.items() if row[original_name]}
        synthetic_valid = {token: float(row[model]) for token, row in new_scores.items() if row[model]}
        original_mean, synthetic_mean = old["aggregate"][original_name]["DS"], new["native"][model]["score"]
        if (len(original_valid) != old["aggregate"][original_name]["scored"]
                or len(synthetic_valid) != new["native"][model]["valid"]
                or not np.allclose([np.mean(list(original_valid.values())), np.mean(list(synthetic_valid.values()))],
                                   [original_mean, synthetic_mean], rtol=0, atol=1e-8)):
            raise ValueError("Native NavSafe score or coverage disagrees with its case ledger")
        shared = sorted(set(original_valid) & set(synthetic_valid))
        if not shared:
            raise ValueError("No common eligible NavSafe score pairs")
        delta = [synthetic_valid[t] - original_valid[t] for t in shared]
        labels = [old_scores[t]["source_recording"] for t in shared]
        if len(shared) == 280 and len(set(labels)) != 43:
            raise ValueError("Native NavSafe recordings changed")
        effect = grouped(delta, labels, len(set(labels)))
        effect.update(pairs=len(shared), score=synthetic_mean, original=original_mean,
                      original_valid=len(original_valid), synthetic_valid=len(synthetic_valid))
        result[role] = effect
    return result


def alpasim():
    def roster(mode):
        root = HOME / "results/alpasim" / mode / "aggregate"
        proof = root / "complete.json"
        if not proof.is_file():
            return None
        evidence = read(proof)
        if evidence["status"] != "ALPASIM_EVAL875_G2_OFFICIAL_COMPLETE" or evidence["scenes"] != 875:
            raise ValueError(f"Invalid AlpaSim 875 assessment {proof}")
        scores = csv_table(checked(root / "clips.csv", evidence["clips_sha256"]), "clip")
        native = read(checked(root / "first-and-native.json", evidence["trace_and_receipt_sha256"]))
        if set(scores) != set(native) or len(scores) != 875:
            raise ValueError("Unexpected AlpaSim rollout roster")
        return evidence["scores"], scores, native

    old = roster("original")
    new = roster("synthetic")
    if old is None or new is None:
        return None
    old_summary, old_scores, old_native = old
    new_summary, new_scores, new_native = new
    if set(old_scores) != set(new_scores) or any(old_native[k]["first"] != new_native[k]["first"] for k in old_scores):
        raise ValueError("AlpaSim evaluation population or initial observations differ")
    clips = sorted(old_scores)
    result = {}
    for role in NAME:
        old_arm, new_arm = arm("original", role), arm("synthetic", role)
        delta = [float(new_scores[k][new_arm]) - float(old_scores[k][old_arm]) for k in clips]
        effect = grouped(delta, clips, 875)
        del effect["recordings"]
        effect.update(pairs=len(clips), score=new_summary[new_arm], original=old_summary[old_arm])
        if not np.isclose(effect["difference"], effect["score"] - effect["original"], rtol=0, atol=1e-8):
            raise ValueError("Native AlpaSim score and case level mean disagree")
        result[role] = effect
    return result


def waymo():
    result = {}
    for role, original_name in NAME.items():
        folder = HOME / "results/waymo/synthetic/heads" / arm("synthetic", role) / "dlc"
        path = folder / "accepted.json"
        if not path.is_file():
            continue
        sys.path.insert(0, str(ORIGINAL / "src/edge_waymo"))
        from score_validation import combine, paired_intervals

        old = WAYMO[role] / "heads" / original_name / "dlc"

        def scores(root):
            receipt = read(root / "accepted.json")
            filename = root / "row-scores.json"
            checked(filename, receipt["row_scores"]["sha256"])
            return receipt["results"]["paired"], read(filename)["rfs"]

        prior, old_rows = scores(old)
        latest, new_rows = scores(folder)
        keys = sorted(old_rows)
        if len(keys) != 479 or set(keys) != set(new_rows):
            raise ValueError("Waymo frame population changed")
        categories = {}
        for key in keys:
            category = old_rows[key]["category"]
            if new_rows[key]["category"] != category:
                raise ValueError("Waymo frame class changed")
            categories.setdefault(category, []).append(key)
        for values, expected in ((old_rows, prior), (new_rows, latest)):
            if not np.isclose(combine(values, categories)["rfs_overall"], expected["rfs_overall"], rtol=0, atol=1e-8):
                raise ValueError("Official Waymo score and class macro mean disagree")
        effect = paired_intervals({"native-soft-mix": new_rows, "original": old_rows}, categories, True)["original"]
        result[role] = {"pairs": len(keys), "difference": effect["main_minus_comparator"], "ci95": effect["ci95"],
                        "score": latest["rfs_overall"], "original": prior["rfs_overall"],
                        "geometry": {"original": prior["common_4s"], "synthetic": latest["common_4s"]}}
    return result or None


def summarize():
    outputs = {name: value for name, value in (("navsafe", navsafe()), ("alpasim", alpasim()), ("waymo", waymo())) if value}
    if outputs:
        target = HOME / "results/external-paired-differences.json"
        write(target, outputs)
        print(target, flush=True)


if __name__ == "__main__":
    summarize()
