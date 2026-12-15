"""Paired comparisons of frozen clock and whole-pose alternatives on NAVTEST and NAVHARD."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from analyze import summarize
from path_preservation import OUTPUT as PATH_RESULTS, RECOG, ROOT, StateIndex, read, sha, snapshot

DEST = ROOT / "results/paired-choices/summary.json"
PROJECTION = ROOT / "results/projection"
RECOG_HOME = ROOT / "results/public_recog"
MAPPING = Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/resources/navhard-mapping.json")
METHODS = ("anchored", "free_rl", "free_clock")
CONTRASTS = ("anchored_minus_free_rl", "anchored_minus_free_clock")
DRAWS = 4000
SEED = 20261202


def recording(log_names):
    return log_names.str.replace(r"_\d+_\d+$", "", regex=True)


def accepted(path, n, version, split):
    source = (path / "protocol.json").read_bytes()
    h = sha(source)
    acceptance = read(path / "acceptance.json")
    protocol = json.loads(source)
    assert (acceptance["status"], acceptance["scenes"], acceptance["protocol_sha256"]) == ("accepted", n, h)
    assert (protocol["version"], protocol["split"]) == (version, split)
    return protocol, acceptance


def score_rows(path, arm, receipt, weights=False):
    file = path / f"{arm}.csv.gz"
    rows = pd.read_csv(file, dtype={"token": str}).set_index("token", verify_integrity=True).sort_index()
    if "log_name" not in rows:
        rows = rows.rename(columns={"log_id": "log_name"})
    assert len(rows) == receipt["scenes"]
    return rows[["score", "log_name"] + (["weight"] if weights else [])], {
        "file": str(file.relative_to(ROOT)), "file_sha256": sha(file.read_bytes()),
        "protocol_sha256": receipt["protocol_sha256"],
        "official_value": (receipt.get("arm_metrics") or receipt["cells"])[arm]["value"],
    }


def group_hard(frame, mapping):
    output = []
    for a, b, children in mapping:
        sessions = recording(frame.loc[[a, b, *[t for pair in children for t in pair]], "log_name"])
        assert sessions.nunique() == 1
        products = []
        for branch, orig in enumerate((a, b)):
            tokens = [pair[branch] for pair in children]
            sub = frame.loc[tokens]
            products.append(frame.at[orig, "score"] * np.average(sub["score"], weights=sub["weight"]))
        output.append((a, frame.at[a, "log_name"], np.mean(products)))
    return pd.DataFrame(output, columns=["token", "log_name", "score"]).set_index("token", verify_integrity=True).sort_index()


def contrasts(tab):
    for control in METHODS[1:]:
        tab[f"anchored_minus_{control}"] = tab.anchored - tab[control]
    return tab


def scored(paths, version, split):
    n = 5912 if split == "NAVHARD" else 12146
    is_hard = split == "NAVHARD"
    mapping = list(read(MAPPING).values()) if is_hard else None
    sources = {}
    values = {}
    first = None
    for arm, path in paths.items():
        proto, rec = accepted(path, n, version, split)
        rows, sources[arm] = score_rows(path, arm, rec, weights=is_hard)
        if is_hard:
            assert next(v for k, v in proto["files_sha256"].items() if k.endswith("navhard-mapping.json")) == sha(MAPPING.read_bytes())
            rows = group_hard(rows, mapping)
            assert len(rows) == 225
        if first is not None:
            assert rows.index.equals(first.index) and rows.log_name.equals(first.log_name)
        first = rows
        values[arm] = rows.score * 100
        np.testing.assert_allclose(values[arm].mean(), sources[arm]["official_value"], rtol=0, atol=1e-10)
    sessions = recording(first.log_name)
    count = 34 if is_hard else 44
    assert sessions.nunique() == count
    data = contrasts(pd.DataFrame(values))
    result = {"n": len(data), "raw_observations_per_arm": n, "recordings": count,
              "units": "ePDMS points" if version == 2 else "PDMS points",
              "paired": summarize(data, sessions), "sources": sources}
    if mapping:
        result["navhard_mapping_sha256"] = sha(MAPPING.read_bytes())
        result["weighting"] = ("Official per-arm endpoint weights within each synthetic branch, multiplied by "
                               "parent original score, average of the two branches. Bootstrap whole recordings "
                               "of the 225 equally weighted group-level scores.")
    return result, first.log_name


def median_cluster(tab, sessions):
    session_codes, labels = pd.factorize(sessions)
    indices = [np.flatnonzero(session_codes == k) for k in range(len(labels))]
    draws = np.random.default_rng(SEED).integers(0, len(indices), size=(DRAWS, len(indices)))
    data = tab.to_numpy()
    bootstrap = np.stack([np.median(data[np.concatenate([indices[i] for i in draw])], axis=0)
                          for draw in draws])
    lo, hi = np.quantile(bootstrap, [.025, .975], axis=0)
    return {key: {"median": float(point), "lo": float(l), "hi": float(h)}
            for key, point, l, h in zip(tab, np.median(data, axis=0), lo, hi, strict=True)}


def turning_paths(family, logs):
    summary = read(PATH_RESULTS / f"{family}-summary.json")
    source = PATH_RESULTS / summary["scene_table"]
    assert sha(source.read_bytes()) == summary["scene_table_sha256"] and summary["status"] == "accepted"
    rows = pd.read_csv(source, dtype={"token": str}).set_index("token", verify_integrity=True)
    assert rows.index.equals(logs.index) and rows.log_name.equals(logs)
    turn = rows[rows.turning_subset]
    assert len(turn) == summary["groups"]["turning"]["n"]
    tab = contrasts(pd.DataFrame({arm: turn[f"{arm}_tracked_max_m"] for arm in METHODS}))
    sessions = recording(turn.log_name)
    return {"n": len(turn), "recordings": int(sessions.nunique()), "units": "meters",
            "estimand": "Median of paired per-observation differences in maximum normalized-arc separation to native RL.",
            "individual_medians": {arm: float(tab[arm].median()) for arm in METHODS},
            "paired_medians": median_cluster(tab[list(CONTRASTS)], sessions),
            "sources": {"file": str(source.relative_to(ROOT)), "sha256": summary["scene_table_sha256"]}}


def jerk_shard(job):
    path, protocol_hash = job
    receipt = read(path)
    payload = path.with_suffix(".gz").read_bytes()
    assert receipt["run_hash"] == protocol_hash and sha(payload) == receipt["sha256"]
    values = []
    for item in pickle.loads(gzip.decompress(payload)):
        arm = item["cell"]
        if arm in ("bb", *METHODS):
            states = item["ego_simulated_states"]
            assert states.shape == (41, 11) and np.isfinite(states).all()
            jerk = np.diff(states[1:, StateIndex.ACCELERATION_X]) / .1
            values.append((item["token"], item["log_name"], arm, float(np.quantile(np.abs(jerk), .95))))
    assert len(values) == receipt["scenes"] * (1 + len(METHODS))
    return values


def physical_jerk(workers, logs):
    _, h = snapshot(RECOG)
    jobs = [(path, h) for path in sorted((RECOG / "raw").glob("*.pkl.json"))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = [r for shard in pool.map(jerk_shard, jobs) for r in shard]
    frame = pd.DataFrame(entries, columns=["token", "log_name", "arm", "p95"])
    assert not frame.duplicated(["token", "arm"]).any()
    for arm in ("bb", *METHODS):
        assert frame[frame.arm == arm].set_index("token").sort_index().log_name.equals(logs)
    values = contrasts(frame.pivot(index="token", columns="arm", values="p95"))
    result = summarize(values, recording(logs))
    reference = read(ROOT / "results/motion-quality/public-recog-raw/summary.json")["jerk95"]
    for arm in ("bb", "anchored", "free_clock"):
        np.testing.assert_allclose(result[arm]["mean"], reference[arm]["mean"], rtol=0, atol=1e-10)
    return {"n": len(values), "recordings": int(recording(logs).nunique()), "units": "m/s^3",
            "estimand": "Mean across observations of per-observation P95 absolute finite-difference longitudinal acceleration at 10 Hz; omit shared initial state before differencing.",
            "paired": result, "raw_shards_validated": len(jobs), "source_protocol_sha256": h}


def run(workers, include_jerk):
    qwen = lambda split, v: {arm: PROJECTION / f"{'projection' if arm == 'free_rl' else 'clock'}-v{v}-{split.lower()}"
                             for arm in METHODS}
    recog = lambda v: {arm: RECOG_HOME / f"dlc-raw-score-v{v}" for arm in METHODS}
    result = {"status": "accepted", "seed_bootstrap": SEED, "replicates": DRAWS,
              "interval": "95% paired percentile bootstrap that resamples whole acquisition recordings and keeps every observation in sampled recordings.",
              "scores": {}, "turning_tracked_path": {}}
    for family, paths in (("qwen", lambda v: qwen("TEST", v)), ("recog-raw", recog)):
        for version in (1, 2):
            scores, logs = scored(paths(version), version, "TEST")
            result["scores"][f"{family}-navtest-v{version}"] = scores
        result["turning_tracked_path"][family] = turning_paths(family, logs)
    result["scores"]["qwen-navhard-v2"], _ = scored(qwen("NAVHARD", 2), 2, "NAVHARD")
    result["sources_sha256"] = {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__).read_bytes())}
    for k,v in result["scores"].items():
        print(k, [(arm,tuple(round(v["paired"][arm][s],5) for s in ("mean","lo","hi"))) for arm in CONTRASTS],flush=True)
    for k,v in result["turning_tracked_path"].items():
        print(k, v["n"], v["recordings"], v["paired_medians"], flush=True)
    if include_jerk:
        _, logs = scored(recog(2),2,"TEST")
        result["recog_raw_tracker_jerk"] = physical_jerk(workers, logs)
        print("recog raw jerk", result["recog_raw_tracker_jerk"]["paired"], flush=True)
    temp = DEST.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(DEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-jerk", action="store_true")
    args = parser.parse_args()
    run(args.workers, args.include_jerk)
