"""Validate archived score parity and estimate paired session-cluster intervals."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_il import (ARMS, MOTION, N_PAIRS, N_SCENES, ORIGINAL, REPLICATION, ROOT,
                      SMOKE_LOG, SOURCE_FILES, V2_FIELDS, WORKSPACE, atomic, digest, encode, retry)


SCORE_FIELDS = ("score", *V2_FIELDS)
REPORT_FIELDS = (*SCORE_FIELDS, *MOTION)
RESAMPLES = 4000
SEED = 20261202
CI = (0.025, 0.975)
HISTORICAL_ARMS = {"supervised": "aa", "reinforced": "bb", "measured_speed_cubic": "anchored",
                   "free_clock": "free_clock", "retime": "retime"}
HISTORICAL = {"qwen": ORIGINAL / "results/projection/clock-v2-test",
              "recog_camera": ORIGINAL / "results/public_recog/dlc-raw-score-v2"}
NATIVE_CONFIRM = {
    "qwen": WORKSPACE / "Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-score/v2-single/v2-TEST/summary/il-20261122.csv.gz",
    "recog_camera": ORIGINAL / "results/public_recog/dlc-raw-native-pace-v2/aa.csv.gz",
}
OUTCOME_ARCHIVES = {"qwen": "qwen_navtest_v2.csv.gz", "recog_camera": "recog_camera_navtest_v2.csv.gz"}


def read_json(path):
    return json.loads(retry(path.read_bytes))


def read_table(path):
    return retry(lambda: pd.read_csv(path, dtype={"token": str, "previous_token": str}))


def compare(actual, expected, fields):
    a, b = actual[list(fields)].to_numpy(dtype=float), expected[list(fields)].to_numpy(dtype=float)
    if not np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-12):
        raise ValueError(f"Inconsistent archived scores; maximum error {np.nanmax(np.abs(a - b))}")
    return dict(zip(fields, np.nanmax(np.abs(a - b), axis=0).tolist(), strict=True))


def previous_result(model, native, log, smoke):
    source = HISTORICAL[model]
    mark = read_json(source / "acceptance.json")
    if (mark["status"], mark["scenes"]) != ("accepted", N_SCENES):
        raise ValueError(f"Previous experiment is not accepted at {source}")
    published = read_table(REPLICATION / "outcomes" / OUTCOME_ARCHIVES[model]).set_index("token")
    if len(published) != N_SCENES or not published.index.is_unique:
        raise ValueError(f"Invalid portable outcomes for {model}")
    keep = native.index
    if not smoke and set(published.index) != set(keep):
        raise ValueError(f"Portable outcomes have different NAVTEST observations for {model}")
    sessions = log.str.replace(r"_\d+_\d+$", "", regex=True)
    if not sessions.equals(published.loc[keep, "recording"]):
        raise ValueError(f"Portable outcomes use differing acquisition sessions for {model}")
    full = {}
    archival_checks = {}
    for archived, original in HISTORICAL_ARMS.items():
        filename = source / f"{original}.csv.gz"
        historical = read_table(filename).set_index("token")
        if not historical.index.is_unique or set(historical.index) != set(published.index):
            raise ValueError(f"Previous arm has differing NAVTEST observations at {filename}")
        if not historical.loc[keep, "log_name"].equals(log):
            raise ValueError(f"Previous arm has differing log identities at {filename}")
        panel_match = compare(historical.rename(columns={"score": archived}), published.loc[historical.index], (archived,))
        rollup = (mark.get("arm_metrics") or mark["cells"])[original]
        if not np.isclose(100 * historical["score"].mean(), rollup["value"], rtol=0, atol=1e-10):
            raise ValueError(f"Previous arm mean differs from its acceptance receipt at {filename}")
        archival_checks[archived] = {"path": str(filename), "sha256": digest(filename),
                                     "portable_max_error": panel_match[archived]}
        full[archived] = {"epdms": float(rollup["value"]), "metric_values": rollup["metric_values"],
                          "metric_counts": rollup["metric_counts"]}
        if original == "aa":
            acceptance_native = compare(native, historical.loc[keep], SCORE_FIELDS)
    independent = read_table(NATIVE_CONFIRM[model]).set_index("token")
    if not independent.index.is_unique or set(independent.index) != set(published.index):
        raise ValueError(f"Independent native panel has differing membership for {model}")
    if not independent.loc[keep, "log_name"].equals(log):
        raise ValueError(f"Independent native panel log identities differ for {model}")
    checks = dict(original_method_panel={"max_error": acceptance_native, **archival_checks["supervised"]},
                  independent_native_panel={"max_error": compare(native, independent.loc[keep], SCORE_FIELDS),
                                            "path": str(NATIVE_CONFIRM[model]), "sha256": digest(NATIVE_CONFIRM[model])},
                  verified_scenes=len(keep))
    archives = {"portable_outcomes": str(REPLICATION / "outcomes" / OUTCOME_ARCHIVES[model]),
                "replication_panels": archival_checks, "full_previous_panel": full}
    return checks, archives


def score_summary(parts, sessions, samples):
    comparisons = [(arm, "native") for arm in ARMS[1:]] + [("measured_speed_cubic", arm) for arm in ARMS[2:]]
    session_codes, _ = pd.factorize(sessions, sort=True)
    arm_means = {arm: {} for arm in ARMS}
    paired = {f"{treatment}_minus_{comparison}": {} for treatment, comparison in comparisons}
    for field in REPORT_FIELDS:
        values = {arm: rows[field].to_numpy(dtype=float) for arm, rows in parts.items()}
        valid = {arm: np.isfinite(v) for arm, v in values.items()}
        mask = valid["native"]
        if not all(np.array_equal(mask, x) for x in valid.values()):
            raise ValueError(f"Differing available anchor set for {field}")
        count = int(mask.sum())
        scale = 100 if field in SCORE_FIELDS else 1
        for arm, value in values.items():
            arm_means[arm][field] = dict(mean=float(value[mask].mean() * scale), n=count)
        scene_counts = np.bincount(session_codes[mask], minlength=samples.shape[1])
        replicate_n = samples @ scene_counts
        for treatment, comparison in comparisons:
            key = f"{treatment}_minus_{comparison}"
            delta = (values[treatment][mask] - values[comparison][mask]) * scale
            session_sum = np.bincount(session_codes[mask], weights=delta, minlength=samples.shape[1])
            draws = (samples @ session_sum)[replicate_n > 0] / replicate_n[replicate_n > 0]
            lower, upper = np.quantile(draws, CI)
            paired[key][field] = dict(mean=float(delta.mean()), lo=float(lower), hi=float(upper), n=count,
                                       sessions=int(np.count_nonzero(scene_counts)))
    return dict(arm_means=arm_means, paired_session_deltas=paired)


def load_scores(output):
    completion = read_json(output / "score-complete.json")
    protocol = read_json(output / "protocol.json")
    if completion["status"] != "scored" or completion["protocol_sha256"] != digest(output / "protocol.json"):
        raise ValueError("Invalid scoring completion receipt")
    smoke = protocol["smoke"]
    count = 8 if smoke else N_SCENES
    pairs = 7 if smoke else N_PAIRS
    if (completion["scenarios"], completion["pair_count_per_arm"]) != (count, pairs):
        raise ValueError("Invalid complete cohort size")
    tables = []
    for record in completion["records"]:
        log_name = record["log_name"]
        receipt = output / "segments" / f"{log_name}.csv.json"
        table = output / "segments" / f"{log_name}.csv.gz"
        if read_json(receipt) != record or digest(table) != record["sha256"]:
            raise ValueError(f"Could not verify completed segment {table}")
        tables.append(read_table(table))
    data = pd.concat(tables, ignore_index=True).sort_values(["model", "arm", "token"])
    if len(data) != count * len(ARMS) * len(SOURCE_FILES) or data.duplicated(["model", "arm", "token"]).any():
        raise ValueError("Incorrect total row coverage")
    with np.load(REPLICATION / "qwen-navtest-pairs.npz", allow_pickle=False) as archive:
        manifest = pd.Series(archive["log"], index=pd.Index(archive["token"], name="token"), name="log_name").sort_index()
    if smoke:
        manifest = manifest[manifest == SMOKE_LOG]
    for _, part in data.groupby(["model", "arm"]):
        rows = part.set_index("token")
        if not rows.log_name.equals(manifest) or rows.previous_token.notna().sum() != pairs:
            raise ValueError("Mismatch in expected anchor identity or paired neighbor count")
    return completion, data, manifest, smoke


def summarize(output):
    completed, data, log, smoke = load_scores(output)
    metadata_cols = ["log_name", "start_time", "previous_token"]
    coordinates = data[(data.model == "qwen") & (data.arm == "native")].set_index("token")[metadata_cols]
    previous = coordinates["previous_token"].dropna()
    if not np.array_equal(log.loc[previous.index].to_numpy(), log.loc[previous].to_numpy()):
        raise ValueError("Adjacent scores cross log segments")
    times = coordinates["start_time"]
    gaps = times.loc[previous.index].to_numpy() - times.loc[previous].to_numpy()
    if not ((gaps > 0) & (gaps <= 0.55)).all():
        raise ValueError("Nonadjacent plans in the EC mapping")
    sessions = log.str.replace(r"_\d+_\d+$", "", regex=True)
    n_sessions = sessions.nunique()
    if (log.nunique(), n_sessions) != ((1, 1) if smoke else (136, 44)):
        raise ValueError("Unexpected number of acquisition sessions")
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n_sessions, np.full(n_sessions, 1 / n_sessions), size=RESAMPLES)
    main, parity, previous_results, geometry = {}, {}, {}, {}
    for model in SOURCE_FILES:
        parts = {arm: data[(data.model == model) & (data.arm == arm)].set_index("token") for arm in ARMS}
        if not all(rows[metadata_cols].equals(coordinates) for rows in parts.values()):
            raise ValueError(f"Adjacency changed by policy at {model}")
        parity[model], previous_results[model] = previous_result(model, parts["native"], log, smoke)
        main[model] = score_summary(parts, sessions, draws)
        main[model]["score_transitions"] = {}
        for arm in ARMS[1:]:
            difference = parts[arm].score - parts["native"].score
            main[model]["score_transitions"][arm] = dict(improved=int((difference > 1e-12).sum()),
                   declined=int((difference < -1e-12).sum()), unchanged=int((abs(difference) <= 1e-12).sum()))
        records = completed["records"]
        geometry[model] = {"speed_constraint_clamped": sum(r["n_speed_clamped"][model] for r in records), "arms": {}}
        for arm in ARMS:
            peak = max(records, key=lambda r: r["max_endpoint_heading_rad"][model][arm])
            geometry[model]["arms"][arm] = dict(
                 max_xy_m=max(r["max_endpoint_xy_m"][model][arm] for r in records),
                 changed_heading_rows=sum(r["heading_changed_count"][model][arm] for r in records),
                 max_heading_rad=peak["max_endpoint_heading_rad"][model][arm],
                 max_heading_token=peak["largest_endpoint_heading_case"][model][arm])
    data["acquisition_session"] = data["log_name"].str.replace(r"_\d+_\d+$", "", regex=True)
    table = output / "scene-scores.csv.gz"
    atomic(table, gzip.compress(data.to_csv(index=False).encode(), compresslevel=3, mtime=0))
    summary = dict(status="accepted", at_utc=datetime.now(timezone.utc).isoformat(), split="NAVTEST", navsim="v2.2",
                   navtest_scenes=len(log), log_segments=log.nunique(), acquisition_sessions=n_sessions,
                   ec_neighbor_pairs_per_arm=len(previous), score_unit="0–100 points",
                   singleton_calls=sum(r["singleton_calls"] for r in completed["records"]),
                   scoring_seconds=completed["elapsed_s"],
                   bootstrap=dict(replicates=RESAMPLES, seed=SEED, interval="95% percentile", sampling="equal-probability acquisition sessions", estimate="scene-equally weighted paired effects"),
                   protocol_sha256=completed["protocol_sha256"], smoke=smoke, models=main,
                   scene_scores_sha256=digest(table), native_parity=parity,
                   previous_reinforced_results=previous_results, endpoint_validation=geometry)
    atomic(output / "acceptance.json", encode(summary))
    for model in SOURCE_FILES:
        print(model, {arm: round(main[model]["arm_means"][arm]["score"]["mean"], 6) for arm in ARMS},
              main[model]["paired_session_deltas"]["measured_speed_cubic_minus_native"]["score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / "results"):
        parser.error("The output must be within this task package")
    summarize(args.output.resolve())
