"""Score the frozen proposal experiment on allowed native TRAIN and development inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np

import clean_bank_score as native
from clean_bank import score
from credit_inertia import identity as digest, publish, read
from credit_inertia_agentinput_export import load_arrays, pack, requests
from memory_proposal_screen import K, M, OUT, SIZES, identity
from tracking_geometry import load_vocabulary


VERSIONS = ("v1.1", "v2.2")


def init(version, split, runtime):
    score.initialize(version, split, .1, runtime)
    native.poses = load_vocabulary().astype(np.float64)
    if version == "v2.2":
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
        weights = score.scorer._config.weighted_metrics_array
        if weights.sum() != 16 or weights[WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT] != 2:
            raise ValueError("Pinned conditional score composition changed")


def one(job):
    index, token, log, path, menu, selected, version, split, dense = job
    cache = score.load_cache(path)
    score.verify_cache_identity(cache, version, log, token)
    positions = {int(k): j for j, k in enumerate(menu)}
    selected_idx = np.array([positions[int(k)] for k in selected])
    cols = len(score.V1_FIELDS) if version == "v1.1" else len(native.V2_FIELDS)
    metrics = np.full((len(menu), cols), np.nan)
    audit_error = 0.
    if dense:
        metrics = native.vectorized_labels(cache, menu, version)
        check_idx = np.union1d(selected_idx, [0, 63, 64, 191])
    else:
        check_idx = np.unique(selected_idx)
    for k in check_idx:
        true_value = native.native_labels(cache, int(menu[k]), version, split, log, token)
        if dense:
            audit_error = max(audit_error, float(np.abs(true_value - metrics[k]).max()))
        else:
            metrics[k] = true_value
    scored = np.ones(len(menu), dtype=bool) if dense else np.isin(np.arange(M), check_idx)
    if audit_error > 1e-9 or not np.isfinite(metrics[scored]).all() or (
            (metrics[scored] < 0) | (metrics[scored] > 1)).any():
        raise ValueError(f"Native singleton parity failure for {version} token {token}: {audit_error:.3g}")
    return index, metrics, scored, len(check_idx), audit_error


def run(scope, version, workers):
    start = monotonic()
    root = OUT / scope
    path = root / "predictions.npz"
    proof = read(root / "PASS.json")
    if (proof["status"] != "PASS" or proof["rows"] != SIZES[scope] or proof["identity"] != identity(scope)
            or proof["generator_sha256"] != digest(Path(__file__).with_name("memory_proposal_screen.py"))
            or proof["predictions_sha256"] != digest(path)):
        raise ValueError("Unverified frozen proposal output")
    data = load_arrays(path)
    rows = requests(scope)
    if data["token"].tolist() != [r["token"] for r in rows]:
        raise ValueError("Proposal output and frozen scorer panel differ")
    split = "TRAIN" if scope.startswith("TRAIN") else "TUNE"
    locations, _, source = score.population(split, version)
    jobs = []
    for i, token in enumerate(data["token"]):
        log, cache = locations[token]
        if not cache.is_file() or log != rows[i]["log_name"]:
            raise ValueError(f"Missing or wrong native cache for {token}")
        selected = np.r_[data["selected"][i].ravel(), data["base"][i]]
        jobs.append((i, token, log, cache, data["pool"][i], selected, version, split, split == "TRAIN"))
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs)), initializer=init,
                             initargs=(version,split,root/f"runtime-{version}"),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        collected = list(pool.map(one, jobs, chunksize=1))
    if [row[0] for row in collected] != list(range(len(rows))):
        raise ValueError("Native scorer omitted an official request")
    metrics, scored, calls, errors = zip(*(row[1:] for row in collected), strict=True)
    out = root / f"native-{version}.npz"
    pack(out, token=data["token"], ids=data["pool"], values=np.stack(metrics), scored=np.stack(scored))
    publish(root / f"native-{version}-PASS.json", {
        "status":"PASS","version":version,"scope":scope,
        "predictions_sha256":digest(path),"population_sha256":digest(source),
        "archive_sha256":digest(out),"rows":len(rows),"candidate_scores":int(np.sum(scored)),
        "independent_singletons":int(np.sum(calls)),"max_singleton_parity_error":max(errors),
        "fields":list(score.V1_FIELDS if version=="v1.1" else native.V2_FIELDS),
        "wall_seconds":monotonic()-start})
    print(f"{scope} {version}: {len(rows)} requests, {np.sum(scored)} candidates, parity error {max(errors):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",required=True,choices=SIZES)
    parser.add_argument("--version",required=True,choices=VERSIONS)
    parser.add_argument("--workers",type=int,required=True)
    a=parser.parse_args()
    if not 1<=a.workers<=48:
        parser.error("Use up to 48 CPU workers on the bound node")
    run(a.scope,a.version,a.workers)
