"""Score ego-relative 4-second trajectories with the pinned NAVSIM implementations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from time import monotonic


TASK = Path(__file__).resolve().parents[1]
WORKSPACE = TASK.parents[1]
RESOURCES = WORKSPACE / "Qwen-Drive/1126-batch1-baseline/resources"
BINDING = RESOURCES / "nav-scoring.json"
HARD_MAPPING = RESOURCES / "navhard-mapping.json"
PDM_WRAPPER = WORKSPACE / "Alpamayo/1121-first-baselines/code/navsim_r2"
RECOG = WORKSPACE / "ReCogDrive"
V1_BINDING = RECOG / "1015-query_fp32_baseline/inputs/binding.json"
V2_ROOT = RECOG / "1102-navsim_v2_epdms_evaluation"
COUNT = {"TRAIN": 85813, "TUNE": 17475, "TEST": 12146, "NAVHARD": 5912}
VERSION = {"v1": 1, "v2": 2, "navhard": 2}
EVALUATOR = {"v1": "NAVSIM v1.1", "v2": "NAVSIM v2.2 one-stage", "navhard": "NAVSIM v2.2 two-stage"}


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha256(path.read_bytes())


def load_cohort(binding_data, split):
    rows = json.loads(binding_data)[split]
    cohort = {row["token"]: row for row in rows}
    if len(rows) != COUNT[split] or len(cohort) != len(rows):
        raise ValueError(f"Unexpected binding membership for {split}")
    return cohort


def load_mapping(data, predictions, cohort):
    mapping = {(a, b): [tuple(pair) for pair in pairs] for a, b, pairs in json.loads(data).values()}
    selected = {}
    all_tokens = set()
    for (a, b), pairs in mapping.items():
        tokens = {a, b, *(token for pair in pairs for token in pair)}
        if len(tokens) != 2 + 2 * len(pairs) or all_tokens & tokens:
            raise ValueError("Overlapping tokens in NAVHARD scene groups")
        all_tokens |= tokens
        overlap = predictions.keys() & tokens
        if overlap:
            if overlap != tokens:
                raise ValueError(f"Incomplete NAVHARD group {a}/{b}, with {len(tokens - overlap)} missing tokens")
            selected[a, b] = pairs
    if len(mapping) != 225 or all_tokens != cohort.keys():
        raise ValueError("Frozen NAVHARD mapping membership changed")
    return selected


def runtime(output, version, navhard):
    global score_case, retry, settings
    cache = TASK / "runtime" / "score-navsim" / output.name
    for key, child in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "xdg"),
                       ("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl")):
        directory = cache / child
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PDM_WRAPPER))
    from contract import retry
    from score import runtime as official_runtime, score_case, scoring

    official_runtime(version)
    os.environ["NAVSIM_EXP_ROOT"] = str(cache)
    if version == 1:
        import numpy as np

        if np.__version__.startswith("1."):
            sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    settings = scoring(version, navhard=navhard)


def score_one(job):
    version, navhard, case, plan = job
    token = case["token"]
    expected = Path(case["cache_v1"] if version == 1 else case["cache_v2"])
    if version == 2:
        cache_name = "metric_cache_navhard_v2" if navhard else "metric_cache_v2"
        native = V2_ROOT / cache_name / case["log_name"] / "unknown" / token / "metric_cache.pkl"
        if expected != native:
            raise ValueError(f"v2 cache binding disagrees with evaluator at {token}")
    try:
        row, = retry(lambda: score_case(version, dict(case, metric_cache=str(expected), navhard=navhard),
                                        {"token": token, "candidate_count": 1, "model": "provided",
                                         "seeds": (0,), "plans": (plan,)}, settings))
    except Exception as error:
        raise RuntimeError(f"NAVSIM v{version} rejected {token} with cache {expected}") from error
    if version == 2 and row["log_name"] != case["log_name"]:
        raise ValueError(f"Unexpected v2 source log at {token}")
    return row


def evaluate(args):
    import numpy as np
    import pandas as pd

    begin = monotonic()
    output = args.output.resolve()
    if not output.is_relative_to(TASK) or output == TASK:
        raise ValueError("Use an output directory within this task")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    navhard = args.protocol == "navhard"
    version = VERSION[args.protocol]
    prediction_data = args.predictions.read_bytes()
    predictions = json.loads(prediction_data, object_pairs_hook=unique_object)
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("Predictions must be a nonempty JSON object keyed by scene token")
    binding_data = BINDING.read_bytes()
    cohort = load_cohort(binding_data, args.split)
    unknown = predictions.keys() - cohort.keys()
    missing = cohort.keys() - predictions.keys()
    if unknown or (missing and not args.smoke):
        raise ValueError(f"{args.split} coverage mismatch: {len(unknown)} unexpected, {len(missing)} missing")
    for token, poses in predictions.items():
        plan = np.asarray(poses)
        if plan.shape != (8, 3) or plan.dtype.kind not in "iuf" or not np.isfinite(plan).all():
            raise ValueError(f"Expected finite [8,3] numeric poses at {token}")
        predictions[token] = plan.astype(np.float64, copy=False)

    mapping_data = HARD_MAPPING.read_bytes() if navhard else None
    mapping = load_mapping(mapping_data, predictions, cohort) if navhard else None
    runtime(output, version, navhard)
    jobs = ((version, navhard, cohort[token], predictions[token]) for token in sorted(predictions))
    if args.workers == 1:
        rows = list(map(score_one, jobs))
    else:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as executor:
            rows = list(executor.map(score_one, jobs, chunksize=8))
    raw = pd.DataFrame(rows)
    if raw["token"].duplicated().any() or set(raw["token"]) != predictions.keys():
        raise ValueError("Incomplete output from evaluator")
    from aggregate import V1_FIELDS, V2_FIELDS, reduce_seed

    components = V1_FIELDS if version == 1 else V2_FIELDS
    final, report = reduce_seed(raw, version, mapping)
    if navhard and not np.isfinite(final["weight"]).all():
        raise ValueError("NAVHARD weighting contains nonfinite values")
    if any(not final[field].dropna().between(0, 1).all() for field in components):
        raise ValueError("Evaluator returned components outside [0,1]")
    if set(final["token"]) != predictions.keys() or len(final) != len(predictions):
        raise ValueError("Aggregation changed scene coverage")
    columns = ["token", "score", *components]
    if version == 2:
        columns += ["pdm_score", "log_name", "start_time"]
    if navhard:
        columns += ["weight"]

    files = [Path(__file__), PDM_WRAPPER / "contract.py", PDM_WRAPPER / "score.py", PDM_WRAPPER / "aggregate.py"]
    if version == 1:
        vendor = V1_BINDING.parent.parent / "runtime/navsim"
        files.append(V1_BINDING)
    else:
        vendor = V2_ROOT / "vendor/navsim_v2/navsim"
        files += [vendor / "planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml",
                  vendor / "planning/script" / ("run_pdm_score.py" if navhard else "run_pdm_score_one_stage.py")]
        if navhard:
            files.append(vendor / "planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml")
        else:
            files.append(V2_ROOT / "frozen_code/r035/nv2_fast_ec.py")
    engine = vendor / "planning/simulation/planner/pdm_planner"
    files += [vendor / "evaluate/pdm_score.py", engine / "simulation/pdm_simulator.py", engine / "scoring/pdm_scorer.py"]

    summary = {
        "status": "smoke" if args.smoke else "complete",
        "evaluator": EVALUATOR[args.protocol], "split": args.split,
        "protocol": args.protocol, "summary_unit": "percentage_points", "per_scene_unit": "0_to_1",
        "predictions": len(predictions), "expected_full_split": len(cohort), "missing_from_full_split": len(missing),
        "groups": None if mapping is None else len(mapping), **report,
        "input_sha256": sha256(prediction_data), "binding_sha256": sha256(binding_data),
        "hard_mapping_sha256": sha256(mapping_data) if mapping_data is not None else None,
        "evaluator_files_sha256": {str(path): digest(path) for path in files},
        "workers": args.workers, "elapsed_s": monotonic() - begin,
    }
    output.mkdir(parents=True, exist_ok=False)
    scene_path = output / "per-scene.csv.gz"
    final[columns].sort_values("token").to_csv(scene_path, index=False)
    summary["scene_scores_sha256"] = digest(scene_path)
    receipt = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    summary_path = output / ".summary.pending"
    summary_path.write_text(receipt)
    summary_path.replace(output / "summary.json")
    print(receipt, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=VERSION)
    parser.add_argument("--split", required=True, choices=COUNT)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Allow an explicitly partial diagnostic cohort")
    args = parser.parse_args()
    if (args.protocol == "navhard") != (args.split == "NAVHARD"):
        parser.error("Use navhard with the NAVHARD split, or v1/v2 with TRAIN, TUNE or TEST")
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("Workers must fit the assigned CPU allocation")
    evaluate(args)


if __name__ == "__main__":
    main()
