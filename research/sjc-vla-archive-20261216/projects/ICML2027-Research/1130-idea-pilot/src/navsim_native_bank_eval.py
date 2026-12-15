"""Open official TUNE PDMS only after immutable choices and hashes are frozen."""

from pathlib import Path

import numpy as np

from motion_price import grouped_interval
from navsim_native_bank import K, MANIFEST, ROOT, check_bank
from navsim_native_bank_rank import PRIMARY, PROTOCOL, verify_protocol
from qwen_cohort import digest, read, write_local


def summarize(rows, names, bootstrap):
    raw = np.asarray([row["scores_0_100"] for row in rows], dtype=float)
    groups = np.asarray([row["session"] for row in rows])
    n = len(set(groups))
    weights = np.random.default_rng(bootstrap["seed"]).multinomial(n, np.full(n, 1 / n), size=bootstrap["draws"])

    def interval(values):
        return grouped_interval(groups, values, weights)

    actual, selected = {}, {}
    for method in names:
        j = np.asarray([row["choice"][method] for row in rows])
        selected[method] = j
        actual[method] = raw[np.arange(len(rows)), j]
    metrics = {}
    medoid = actual["medoid"]
    for method, values in actual.items():
        gain = values - medoid
        metrics[method] = {"pdms": interval(values), "minus_medoid_pp": interval(gain),
                           "minus_first_seed_pp": interval(values - actual["first_seed"]),
                           "changed_medoid": int((selected[method] != selected["medoid"]).sum()),
                           "higher_same_lower_than_medoid": [int(np.sum(gain > 0)), int(np.sum(gain == 0)), int(np.sum(gain < 0))],
                           "zero_pdms": int((values == 0).sum())}
    random = {suffix: np.mean([actual[f"random{i}_{suffix}"] for i in range(8)], axis=0)
              for suffix in ("front", "all")}
    comparisons = {"complete_front_minus_four_front_pp": interval(actual[PRIMARY] - actual["four_front"]),
                   "complete_front_minus_random_mean_front_pp": interval(actual[PRIMARY] - random["front"]),
                   "complete_all_minus_random_mean_all_pp": interval(actual["complete_all"] - random["all"]),
                   "complete_front_minus_complete_all_pp": interval(actual[PRIMARY] - actual["complete_all"])}
    random_means = {suffix: {"pdms": interval(value), "minus_medoid_pp": interval(value - medoid)}
                    for suffix, value in random.items()}
    return {"scenes": len(rows), "drives": n, "front_domain_n": sum(row["front_domain"] for row in rows),
            "methods": metrics, "random_mean_selector_performance": random_means, "direct_comparisons": comparisons}


def main():
    protocol = verify_protocol()
    manifest_sha = digest(MANIFEST)
    cases = read(MANIFEST)["cases"]
    lock_path = ROOT / "choices-lock.json"
    lock = read(lock_path)
    if (lock["manifest_sha256"] != manifest_sha or lock["preregistration_sha256"] != digest(PROTOCOL)
            or lock["official_scores_read"] or len(lock["choices_sha256"]) != len(cases)):
        raise ValueError("Candidate choice lock missing or incomplete")
    coverage = read(ROOT / "tune-coverage.json")
    bank_path = ROOT / "tune-bank.npz"
    if (coverage["expected"] != coverage["complete"] or coverage["complete"] != len(cases)
            or coverage["manifest_sha256"] != manifest_sha or coverage["bank_sha256"] != digest(bank_path)):
        raise ValueError("The fixed official bank is incomplete")
    with np.load(bank_path, allow_pickle=False) as loaded:
        bank = {key: loaded[key] for key in ("trajectories", "scores_0_1", "valid", "token", "session", "action_seed")}
    check_bank(bank, cases, expected_k=K)
    if not bank["valid"].all():
        raise ValueError("Primary readout needs the complete frozen roster")
    names = protocol["comparisons"]
    rows = []
    for i, case in enumerate(cases):
        token = case["query"]["token"]
        path = ROOT / "choices" / f"{token}.json"
        if digest(path) != lock["choices_sha256"][token]:
            raise ValueError(f"Locked method choices changed after evaluation was frozen: {token}")
        picked = read(path)
        choices = picked["choices"]
        if (picked["prediction_sha256"] != coverage["cases"][i]["prediction_sha256"]
                or picked["perception_sha256"] != digest(ROOT / "perception" / f"{token}.json")
                or choices["first_seed"] != 0 or set(choices) != set(names) - {"oracle"}
                or any(not 0 <= j < K for j in choices.values())):
            raise ValueError(f"Incorrect source action mapping or method set: {token}")
        front = picked["physical_applicability"]
        if any(j != choices["medoid"] for key, j in choices.items() if key.endswith("_front") and not front):
            raise ValueError(f"Out-of-domain student did not fall back: {token}")
        scores = bank["scores_0_1"][i] * 100.0
        choices["oracle"] = int(scores.argmax())
        rows.append({"token": token, "session": case["session"], "front_domain": front,
                     "score_binding_sha256": coverage["cases"][i]["score_sha256"],
                     "choice": choices, "scores_0_100": scores.tolist()})
    front = [row for row in rows if row["front_domain"]]
    outside = [row for row in rows if not row["front_domain"]]
    groups = {"full": rows, "front_domain": front, "outside_domain": outside}
    selected_path = ROOT / "scored-choices.json"
    write_local(selected_path, {"choices_lock_sha256": digest(lock_path), "ordered_cases": rows})
    result = {"primary": protocol["primary"], "score_scale": [0, 100], "protocol_sha256": digest(PROTOCOL),
              "tune_bank_sha256": digest(bank_path), "choices_lock_sha256": digest(lock_path),
              "scored_choices_sha256": digest(selected_path), "denominator": len(cases),
              "populations": {name: summarize(pop, names, protocol["bootstrap"]) for name, pop in groups.items() if pop}}
    write_local(ROOT / "summary.json", result)
    print(f"Read out {len(cases)} locked-scene PDMS sets with {len(front)} front-domain cases.", flush=True)


if __name__ == "__main__":
    main()
