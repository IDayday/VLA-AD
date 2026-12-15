"""Fit Qwen RL horizon bias independently of simulator scores or future labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from policy import CONSTRAINT, DT, KNOTS, corrected_speeds, fit_coefficients, interval_weights, step_speeds


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inputs_v1 import BINDING, QWEN_BASE, digest, file_bytes, qwen_rows, selected_rows, source_groups

QUERIES = QWEN_BASE / "resources/nav-queries.json"
SEED = 20261122
GAP_US = 500_000
TOLERANCE_US = 25_000


def inspect_log(item):
    (path, log), rows = item
    frames = pickle.loads(file_bytes(path))
    known = {}
    for index, token in rows:
        frame = frames[index]
        if frame["token"] != token or index in known:
            raise ValueError(f"Mismatched or duplicate observed frame binding at {log}/{index}")
        known[index] = (token, int(frame["timestamp"]))
    pairs = []
    for index, (token, timestamp) in known.items():
        past = known.get(index - 1)
        if past is None:
            continue
        previous, earlier = past
        pairs.append({"current": token, "prior": previous, "log": log, "current_us": timestamp,
                      "past_us": earlier, "gap_us": timestamp - earlier, "current_index": index})
    return pairs


def fit(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    final = output / "fit.json"
    if final.exists():
        raise FileExistsError(f"A calibration fit already exists at {final}")
    rows, binding_hash = selected_rows("TUNE")
    query_data = file_bytes(QUERIES)
    queries = json.loads(query_data)
    logs = {}
    for row in rows:
        query = queries[row["query"]]
        if (query["token"], query["log_name"]) != (row["token"], row["log_name"]) or "TUNE" not in query["splits"]:
            raise ValueError(f"Unexpected training observation {row['token']}")
        if not isinstance(query["frame_index"], int) or query["frame_index"] < 1:
            raise ValueError(f"Missing observed frame index at {row['token']}")
        logs.setdefault((query["raw_path"], row["log_name"]), []).append((query["frame_index"], row["token"]))
    candidates = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for entries in pool.map(inspect_log, sorted(logs.items())):
            candidates.extend(entries)
    pairs = [p for p in candidates if abs(p["gap_us"] - GAP_US) <= TOLERANCE_US]
    exact_count = sum(p["gap_us"] == GAP_US for p in pairs)
    lognames = {row["log_name"] for row in rows}
    sessions = {log.rsplit("_", 2)[0] for log in lognames}
    print(f"TUNE nominal adjacent pairs {len(pairs)} of {len(candidates)} consecutive observations; {exact_count} exact gaps", flush=True)
    if not pairs or len({r["current"] for r in pairs}) != len(pairs):
        raise ValueError("Missing or ambiguous adjacent pairs")
    pairs.sort(key=lambda p: (p["log"], p["current_index"]))

    predicted, sources = {}, {}
    for group in source_groups("TUNE", rows, ["rl"], 64):
        for (token, model), (plan, _, _) in qwen_rows(group, ["rl"], SEED).items():
            if token in predicted or model != "rl":
                raise ValueError(f"Repeated or mismatched RL checkpoint {token}")
            predicted[token] = plan
        sources[group["id"]] = group["qwen_sha256"]
    tokens = [row["token"] for row in rows]
    if set(tokens) != set(predicted):
        raise ValueError("TUNE prediction coverage changed")
    speeds = step_speeds(np.stack([predicted[token] for token in tokens]))
    index = {token: i for i, token in enumerate(tokens)}
    current = np.array([index[p["current"]] for p in pairs])
    previous = np.array([index[p["prior"]] for p in pairs])
    gaps = np.array([p["gap_us"] for p in pairs])
    exact = gaps == GAP_US
    weights = interval_weights(gaps * 1e-6)
    blocks, diagnostics = fit_coefficients(speeds, current, previous)
    exact_fit, exact_diagnostics = fit_coefficients(speeds, current[exact], previous[exact])
    actual_fit, actual_diagnostics = fit_coefficients(speeds, current, previous, weights)
    blocks.update(exact=exact_fit["phase"], actual=actual_fit["phase"])
    diagnostics.update(exact=exact_diagnostics["phase"], actual=actual_diagnostics["phase"])
    original_rms = float(np.sqrt(np.mean((speeds[current, :-1] - speeds[previous, 1:]) ** 2)))
    for name, block in blocks.items():
        if not np.allclose(block @ CONSTRAINT.T, 0, atol=1e-9, rtol=0):
            raise ValueError(f"{name} fit violates level and trend constraints")
        adjusted, gain = corrected_speeds(speeds, block)
        now, past = adjusted[current], adjusted[previous]
        diagnostics.setdefault(name, {}).update(
            tune_overlap_rms_speed=float(np.sqrt(np.mean((now[:, :-1] - past[:, 1:]) ** 2))),
            tune_timestamp_weighted_rms_speed=float(np.sqrt(np.mean((now[:, :-1] - np.einsum("pij,pj->pi", weights, past)) ** 2))),
            gain_reduced=int(np.sum(gain < 1-1e-12)), gain_zero=int(np.sum(gain <= 1e-12)),
            max_distance_error_m=float(np.max(np.abs((adjusted-speeds).sum(axis=1) * DT))))

    provenance = output / "pairs.jsonl"
    payload = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in pairs)
    with provenance.open("xb") as out:
        out.write(payload)
    quantiles = (0, .01, .05, .5, .95, .99, 1)
    raw_gaps = [p["gap_us"] for p in candidates]
    receipt = {"status": "accepted", "type": "label-free overlap horizon calibration",
               "input_model": "Qwen-Drive RL", "split": "TUNE", "seed": SEED,
               "scenes": len(rows), "pairs": len(pairs), "nominal_gap_us": GAP_US,
               "tolerance_us": TOLERANCE_US, "exact_pairs": int(exact.sum()),
               "consecutive_gaps_excluded": len(candidates)-len(pairs), "acquisition_sessions": len(sessions),
               "gap_quantiles_us": dict(zip(map(str, quantiles), np.quantile(raw_gaps, quantiles).tolist())),
               "driving_logs": len(lognames), "knots": KNOTS, "dt_seconds": DT,
               "tune_unadjusted_overlap_rms_speed": original_rms, "coefficients": {k: v.tolist() for k, v in blocks.items()},
               "parameters_tune_only": True, "hypothesis_exploratory_after_test_speed_profile": True,
               "diagnostics": diagnostics, "pairs_sha256": digest(payload), "binding": str(BINDING),
               "bindings_sha256": binding_hash, "queries_sha256": digest(query_data), "prediction_shards": sources,
               "fit_sha256": digest(file_bytes(Path(__file__))), "policy_sha256": digest(file_bytes(Path(__file__).with_name("policy.py"))),
               "fit_completed_utc": datetime.now(timezone.utc).isoformat()}
    with final.open("x") as out:
        json.dump(receipt, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: receipt[k] for k in ("status", "scenes", "pairs", "tune_unadjusted_overlap_rms_speed", "diagnostics")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / "results/calibration"):
        parser.error("Use a task-local calibration results directory")
    fit(args.output.resolve(), args.workers)
