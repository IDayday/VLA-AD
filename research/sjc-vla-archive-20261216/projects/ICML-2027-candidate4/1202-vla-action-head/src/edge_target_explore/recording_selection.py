"""Audit selection among the fixed NAVTEST readouts using the original recording as the unit."""

from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


TASK = Path(__file__).resolve().parents[2]
GRID = TASK / "runtime/edge-target-explore/NAVTEST"
REFERENCE = TASK / "runtime/edge-local-consensus/control-audit/official/TEST"
REFERENCE_ARM = "same-epsilon-ungated"
SEED = 271128


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def per_scene(directory, receipt, arm):
    path = directory / arm / "per-scene.csv.gz"
    model = receipt["models"][arm]
    if digest(path) != model["files_sha256"][path.name]:
        raise ValueError(f"Changed native scene scores for {arm}")
    result = pd.read_csv(path, dtype={"token": str}).set_index("token", verify_integrity=True).sort_index()
    if len(result) != 12146 or not np.isclose(100 * result.score.mean(), model["value"], atol=1e-8, rtol=0):
        raise ValueError(f"Inconsistent native aggregate for {arm}")
    return result


def read_protocol(protocol, tokens):
    directory = GRID / protocol
    receipt_path = directory / "complete.json"
    native = json.loads(receipt_path.read_bytes())
    ledger_path = GRID / f"{protocol}-ledger.json"
    ledger = json.loads(ledger_path.read_bytes())
    prior = REFERENCE / f"native-{protocol}"
    prior_path = prior / "complete.json"
    if (digest(receipt_path) != ledger["native_receipt"] or
            digest(prior_path) != ledger["fixed_reference"][REFERENCE_ARM]["receipt_sha256"]):
        raise ValueError("A native receipt no longer matches the exploration ledger")
    baseline = per_scene(prior, json.loads(prior_path.read_bytes()), REFERENCE_ARM)
    names = sorted(ledger["target_search"])
    columns = []
    for arm in names:
        frame = per_scene(directory, native, arm)
        if not frame.index.equals(tokens):
            raise ValueError(f"Changed token order or coverage for {arm}")
        if protocol == "v2" and frame.two_frame_extended_comfort.notna().sum() != 10040:
            raise ValueError(f"Incomplete v2 cross-frame rows for {arm}")
        columns.append(100 * frame.score.to_numpy())
    if len(names) != 11 or not baseline.index.equals(tokens):
        raise ValueError("Fixed comparison requires the 11 registered readouts and identical tokens")
    return names, np.column_stack(columns), 100 * baseline.score.to_numpy(), digest(ledger_path)


def summarize():
    location = GRID / "v2"
    receipt = json.loads((location / "complete.json").read_bytes())
    frame = per_scene(location, receipt, "joint-a50")
    recordings = frame.log_name.str.rsplit("_", n=2).str[0]
    groups, group_id, counts = np.unique(recordings, return_inverse=True, return_counts=True)
    if len(groups) != 44:
        raise ValueError("Expected all 44 original NAVTEST recordings")
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    denominators = draws @ counts
    summaries = {}
    centered_distributions = []
    for protocol in ("v1", "v2"):
        names, values, baseline, ledger_hash = read_protocol(protocol, frame.index)
        deltas = values - baseline[:, None]
        sums = np.zeros((len(groups), len(names)))
        np.add.at(sums, group_id, deltas)
        # The same baseline is subtracted for every candidate, so ranks are preserved.
        selected = (sums.sum(0) - sums).argmax(axis=1)
        held_delta = sums[np.arange(len(groups)), selected].sum() / len(values)
        boot = draws @ sums / denominators[:, None]
        observed = deltas.mean(0)
        centered_distributions.append(boot - observed)
        arms = {}
        for i, name in enumerate(names):
            arms[name] = {
                "score": float(values[:, i].mean()),
                "paired_difference": float(observed[i]),
                "pointwise_recording_ci95": np.quantile(boot[:, i], [.025, .975]).tolist(),
            }
        summaries[protocol] = {
            "ledger_sha256": ledger_hash,
            "reference_score": float(baseline.mean()),
            "best": names[int(observed.argmax())],
            "leave_one_recording_out_score": float(baseline.mean() + held_delta),
            "leave_one_recording_out_difference": float(held_delta),
            "selections_on_other_43_recordings": dict(Counter(names[i] for i in selected)),
            "arms": arms,
        }
    half_width = float(np.quantile(np.abs(np.column_stack(centered_distributions)).max(1), .95))
    for result in summaries.values():
        for arm in result["arms"].values():
            delta = arm["paired_difference"]
            arm["simultaneous_recording_ci95"] = [delta - half_width, delta + half_width]
    report = {
        "scope": "First fixed target-selected readout grid, conditional on fitted heads and observed benchmarks",
        "reference": "Frozen joint ungated 1/3, epsilon=.008",
        "rows": len(frame), "recordings": len(groups), "draws": len(draws), "seed": SEED,
        "simultaneous_contrasts": 22, "simultaneous_max_abs_deviation": half_width,
        "protocols": summaries,
    }
    path = GRID / "recording-selection.json"
    raw = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if path.is_file() and json.loads(path.read_bytes()) != report:
        raise ValueError("Recomputation disagrees with existing recording selection audit")
    path.write_text(raw)
    for protocol, item in summaries.items():
        print(protocol, item["best"], item["arms"][item["best"]], item["leave_one_recording_out_score"],
              item["selections_on_other_43_recordings"])


if __name__ == "__main__":
    summarize()
