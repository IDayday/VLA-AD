"""Audit finite-history reference proxies against the actually issued TRAIN baseline plan."""

import argparse
from pathlib import Path

import numpy as np

from credit_inertia import (CACHE, EVIDENCE, GRID, SOURCE, Tracker, choose, ctra_reference, identity, load_menu,
                            metadata, publish, read, shift, visible_history)
from credit_inertia_history import target_tokens


def audit(folder, scope):
    artifact = folder / "previous.npz"
    info = read(folder / "PASS.json")
    with np.load(artifact, allow_pickle=False) as src:
        predicted = {key: src[key] for key in ("token", "previous_token", "action_id")}
    if (info["status"] != "PASS" or info["scope"] != scope or info["sha256"] != identity(artifact) or
            info["uses_older_than_current_history"] or predicted["token"].tolist() != target_tokens(scope)):
        raise ValueError("The historical proxy differs from its causal proof")
    data = metadata("TRAIN")
    menu = load_menu(SOURCE / ("fixture" if scope == "TRAIN-fixture" else "TRAIN"), scope == "TRAIN-fixture")
    take = {k: i for i, k in enumerate(menu["token"])}
    tracker = Tracker()
    details = []
    for token, sealed_prev, prediction in zip(predicted["token"], predicted["previous_token"],
                                              predicted["action_id"], strict=True):
        frames = visible_history(data[token])
        previous, now = frames[-2:]
        older = shift(previous, now)
        if previous.token != sealed_prev:
            raise ValueError("Invalid previous token in the reconstructed policy")
        if prediction < 0 or not older or previous.token not in take:
            continue
        first, second = take[previous.token], take[token]
        commands = tracker.vocabulary[menu["ids"][second]]
        available = tracker.run(now, commands)
        prior_goal = menu["chosen"][first]
        prev_plans = tracker.run(previous, np.stack((tracker.vocabulary[prior_goal],
                                                    ctra_reference(frames), tracker.vocabulary[prediction])))
        decisions = tracker.comfort_matrix(prev_plans, available, older)
        gold = decisions[0]
        pairs = np.stack((gold, decisions[1], decisions[2]))
        try_choice = np.array([[choose(menu["base"][second], mask, beta) for beta in GRID] for mask in pairs])
        details.append((str(token), previous.recording, int(prediction) == int(prior_goal), pairs, try_choice))
    if not details:
        raise ValueError("No valid same-log TRAIN comparisons")
    passes = np.stack([row[3] for row in details])
    choices = np.stack([row[4] for row in details])
    gold = passes[:, 0]
    metrics = {}
    for j, name in ((1, "history-ctra"), (2, "history-previous-vla")):
        proxy = passes[:, j]
        tp, fp, fn, tn = (int(mask.sum()) for mask in (proxy & gold, proxy & ~gold, ~proxy & gold, ~proxy & ~gold))
        metrics[name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "precision": tp / (tp + fp) if tp + fp else None,
                         "recall": tp / (tp + fn) if tp + fn else None,
                         "same_reranked_action_by_beta": np.mean(choices[:, j] == choices[:, 0], axis=0).tolist()}
    publish(EVIDENCE / f"{scope}-reference-audit.json", {
        "status": "PASS", "scope": scope, "rows": len(details), "recordings": len({r[1] for r in details}),
        "proxy_previous_action_match": float(np.mean([r[2] for r in details])), "beta": list(GRID),
        "online_reference": "unmodified prior model action from its true previously observed input, beta zero",
        "reports": metrics, "compared_tokens": [r[0] for r in details], "reference_predictions_sha256": identity(artifact),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--scope", required=True, choices=("TRAIN-fixture", "TRAIN-audit"))
    args = parser.parse_args()
    audit(args.input.resolve(), args.scope)
