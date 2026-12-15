"""Freeze first-step decisions before joining costs and official HUGSIM closed-loop outcomes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from build_candidate_bank import AXES, BASELINE, HEADS, PILOT, SEEDS, SLOTS, fingerprint, read_json
from build_candidate_bank import require, sha256, write_json, write_npz
from feedback_data import context_features
from feedback_sampling import designs, exact_evaluation, match_distribution, minimum_matching, order_matching


OUTPUT = PILOT / "results/hugsim-contrast"
RUN = BASELINE / "work/sdk20-rerun"
ARCHIVE = RUN / "hugsim-full"
SOURCE_MODEL = PILOT / "results/feedback/source-models.joblib"
POPULATION = BASELINE / "resources/hugsim.json"
ACCEPTED = RUN / "accepted/hugsim/attempt-000/rollout-index.json"
BOOTSTRAP_REPEATS = 4000
SPLIT_SALT = b"hugsim-closed-loop-v0-grouped-20261130/"
METHODS = (
    "independent", "same_seed", "hungarian_xy", "terminal_distance",
    "navsim_independent_cv", "navsim_hungarian_cv", "navsim_joint_uniform", "navsim_joint",
)


def scenario_receipts():
    receipts = {}
    for source in ARCHIVE.glob("part-*/rank-*/*/eval/episodes/*/scene-*/*/attempt-*/COMPLETE.json"):
        episode = source.parent
        key = f"{episode.parts[-4]}/{episode.parts[-3]}", episode.parts[-7], int(episode.parts[-2])
        require(key not in receipts, f"Multiple completed rollouts for {key}")
        receipts[key] = episode
    return receipts


def episode_metadata(episode, case, head, seed):
    receipt_path = episode / "COMPLETE.json"
    receipt = read_json(receipt_path)
    scenario = case["scenario_id"]
    simulator_seed = int.from_bytes(hashlib.sha256(f"HUGSIM_simulator|{scenario}".encode()).digest()[:4], "big")
    require(receipt["status"] == "complete" and receipt["scenario_id"] == scenario
            and receipt["model"] == f"qwen-{head}" and receipt["controller"] == "corrected_heading_v1"
            and receipt["seed"] == receipt["session_seed"] == seed
            and receipt["simulator_seed"] == simulator_seed
            and receipt["scenario"] == case["source"]["path"] and receipt["yaml_sha256"] == case["source"]["sha256"]
            and receipt["reconstruction"] == case["reconstruction"], f"Receipt identity mismatch: {episode}")
    first = receipt["decisions"][0]
    require(first["inference_seed"] == seed and first["candidate_count"] == 1, f"First decision mismatch: {episode}")
    full, spent_first = float(receipt["episode_seconds"]), float(first["milliseconds"]) / 1000
    require(np.isfinite([spent_first, full]).all() and 0 < spent_first <= full, f"Invalid timing: {episode}")
    return simulator_seed, full, spent_first, receipt["official_metrics_sha256"]


def first_step(episode, scenario, head, seed):
    source = episode / "inference.jsonl"
    with source.open("rb") as stream:
        raw = stream.readline()
    row = json.loads(raw)
    require(row["sample_id"] == f"hugsim/{scenario}/{head}/{seed}/0"
            and (row["scene"], row["model"], row["seed"], row["decision_step"], row["action_seed"]) ==
            (scenario, head, seed, 0, seed)
            and row["timestamp_us"] == 0 and row["source_hz"] == 10 and row["submitted_hz"] == 2
            and row["coordinate_frame"] == "right_forward", f"Unexpected first prediction: {episode}")
    native = np.asarray(row["native_trajectory"], dtype=np.float64)
    require(native.shape == (50, 3) and np.isfinite(native).all(), f"Bad native trajectory: {episode}")
    plan = native[4:40:5]
    require(np.array_equal(np.column_stack((-plan[:, 1], plan[:, 0])), row["submitted_trajectory"])
            and np.array_equal(plan, plan.astype(np.float32)), f"Bad submitted geometry: {episode}")
    observed = row["input"]["ego_observation"]
    ego = np.asarray([observed[field] for field in ("timestamp", "ego_velo", "accelerate", "command")]
                     + observed["ego_box"])
    require(ego.shape == (11,) and np.isfinite(ego).all() and ego[0] == 0, f"Bad initial ego state: {episode}")
    require(all(set(timestamps) == {0} for timestamps in row["input"]["camera_timestamps_us"].values())
            and row["input"]["ego_source_timestamps_us"] == [0], f"Unexpected history: {episode}")
    history = [
        {"x_forward": dt * ego[1], "y_left": 0, "yaw_relative": 0,
         "velocity_x": ego[1], "velocity_y": 0,
         "acceleration_x": (dt + 1.5) / 1.5 * ego[2], "acceleration_y": 0}
        for dt in (-1.5, -1.0, -0.5, 0.0)
    ]
    context = context_features({"history_2hz": history, "reasoning": row["reasoning"],
                                "navigation_onehot": row["input"]["driving_command"]})
    return plan, ego, context, row["reasoning"], row["processed_input_sha256"], row["expert_noise_sha256"], hashlib.sha256(raw).hexdigest()


def extract(output):
    cases = sorted(read_json(POPULATION), key=lambda row: row["scenario_id"])
    receipts = scenario_receipts()
    expected = {(case["scenario_id"], head, seed) for case in cases for head, seed in SLOTS}
    require(len(cases) == 436 and receipts.keys() == expected,
            f"Unexpected HUGSIM coverage: missing={len(expected - receipts.keys())}, extra={len(receipts.keys() - expected)}")
    scenarios = [case["scenario_id"] for case in cases]
    groups = [name.rsplit("-", 2)[0] for name in scenarios]
    associations = {(group, case["reconstruction"]) for group, case in zip(groups, cases)}
    require(len(associations) == len(set(groups)) == len({case["reconstruction"] for case in cases}),
            "Reconstruction groups and scenario stems are not in one-to-one correspondence")
    ordered_groups = sorted(set(groups), key=lambda group: hashlib.sha256(SPLIT_SALT + group.encode()).digest())
    group_fold = {group: i % 5 for i, group in enumerate(ordered_groups)}

    shape = (len(cases), len(HEADS), len(SEEDS))
    plan = np.empty((*shape, 8, 3), dtype=np.float32)
    ego = np.empty((*shape, 11), dtype=np.float64)
    context = np.empty((*shape, 55), dtype=np.float32)
    episode_seconds, first_seconds = np.empty(shape), np.empty(shape)
    sources = np.empty(shape, dtype="U512")
    language = np.empty(shape, dtype=object)
    first_digests = np.empty(shape, dtype="S64")
    metrics_digests = np.empty(shape, dtype="S64")
    input_hashes, expert_noise = np.empty(shape, dtype="S64"), np.empty(shape, dtype="S64")
    simulator_seeds = np.empty(len(cases), dtype=np.uint32)
    for i, scenario in enumerate(scenarios):
        for (head, seed), (h, s) in SLOTS.items():
            at = i, h, s
            episode = receipts[scenario, head, seed]
            sources[at] = str(episode)
            (simulator_seeds[i], episode_seconds[at], first_seconds[at], metrics_digests[at]) = episode_metadata(
                episode, cases[i], head, seed)
            (plan[at], ego[at], context[at], language[at], input_hashes[at], expert_noise[at],
             first_digests[at]) = first_step(episode, scenario, head, seed)
        require(np.allclose(ego[i], ego[i, 0, 0], rtol=0, atol=1e-7),
                f"Initial ego state differs across the six rollouts: {scenario}")
        if (i + 1) % 100 == 0:
            print(f"First-step HUGSIM extraction: {i + 1}/{len(cases)} scenarios", flush=True)

    common_input = np.all(input_hashes == input_hashes[:, :1, :1], axis=(1, 2))
    common_language = np.all(language == language[:, :1, :1], axis=(1, 2))
    shared_noise = expert_noise[:, 0] == expert_noise[:, 1]
    scene_ids = {"scenario": np.asarray(scenarios), "reconstruction": np.asarray(groups), **AXES}
    first_sha = write_npz(
        output / "first_inputs.npz", **scene_ids, episode=sources, trajectory=plan, ego=ego[:, 0, 0],
        context=context.mean(axis=(1, 2)), reasoning=language.astype(str), input_sha256=input_hashes,
        expert_noise_sha256=expert_noise, first_line_sha256=first_digests, simulator_seed=simulator_seeds,
        fold=np.asarray([group_fold[group] for group in groups], dtype=np.int8),
    )
    cost_sha = write_npz(
        output / "costs.npz", **scene_ids, episode_seconds=episode_seconds,
        first_step_seconds=first_seconds, official_metrics_sha256=metrics_digests,
    )
    write_json(output / "inputs.json", {
        "scenes": len(cases), "reconstructions": len(ordered_groups), "episodes": len(expected),
        "population": fingerprint(POPULATION), "first_inputs_sha256": first_sha, "costs_sha256": cost_sha,
        "initial_ego_matches_and_traffic_seeds_verified_scenes": len(cases),
        "identical_processed_input_scenes": int(common_input.sum()),
        "identical_initial_reasoning_scenes": int(common_language.sum()),
        "matching_same_seed_expert_noise_pairs": int(shared_noise.sum()),
        "group_folds": group_fold, "split_salt": SPLIT_SALT.decode(),
        "coordinate_system": ["forward_m", "left_m", "yaw_rad"],
        "time_s": [(i + 1) * 0.5 for i in range(8)],
    })
    print(f"HUGSIM extraction complete: {len(cases)} scenarios, {len(ordered_groups)} reconstructions", flush=True)


def lock_design(output, source_model):
    inputs = read_json(output / "inputs.json")
    first_path = output / "first_inputs.npz"
    require(sha256(first_path) == inputs["first_inputs_sha256"], "First-step input bytes changed")
    with np.load(first_path, allow_pickle=False) as first:
        context, plan, ids = first["context"], first["trajectory"].astype(np.float64), first["scenario"]
    xy = plan[..., :2]
    distances = np.linalg.norm(xy[:, 0, :, None] - xy[:, 1, None, :], axis=-1).mean(axis=-1)
    uniform = np.full_like(distances, 1 / 9)
    same_seed = np.broadcast_to(np.arange(len(SEEDS)), distances.shape[:2])
    endpoint = np.linalg.norm(xy[..., -1, :], axis=-1)
    methods = {
        "independent": (uniform, False, False),
        "same_seed": (match_distribution(same_seed), False, False),
        "hungarian_xy": (match_distribution(minimum_matching(distances)), False, True),
        "terminal_distance": (match_distribution(order_matching(endpoint[:, 0], endpoint[:, 1])), False, True),
    }
    source = joblib.load(source_model)
    proxy, marginal, moment, source_distance = source.costs(context, plan)
    navsim_designs = designs(proxy, marginal, moment, source_distance)
    for name, source_name in (("navsim_independent_cv", "independent_cv"), ("navsim_hungarian_cv", "geom_cv"),
                              ("navsim_joint_uniform", "joint_uniform"), ("navsim_joint", "joint")):
        probabilities, correction = navsim_designs[source_name]
        methods[name] = (probabilities, correction, True)
    require(tuple(methods) == METHODS, "Method names changed unexpectedly")
    source_files = [Path(__file__).with_name(name) for name in (
        "hugsim_feedback.py", "feedback_data.py", "feedback_sampling.py", "coupled_models.py",
    )]
    identity = {
        "first_inputs_sha256": inputs["first_inputs_sha256"], "costs_sha256": inputs["costs_sha256"],
        "source_model": fingerprint(source_model), "source_code": [fingerprint(path) for path in source_files],
        "methods": list(METHODS), "groups_sha256": sha256(output / "inputs.json"),
    }
    manifest_path = output / "locked-design.json"
    design_path = output / "locked-design.npz"
    if manifest_path.is_file():
        previous = read_json(manifest_path)
        require(all(previous.get(key) == value for key, value in identity.items())
                and previous["design_sha256"] == sha256(design_path),
                "An existing design lock differs from current code or inputs")
        return
    design_sha = write_npz(design_path, scenario=ids, methods=np.asarray(METHODS), proxy=proxy,
                           probability=np.stack([value[0] for value in methods.values()]),
                           correction=np.asarray([value[1] for value in methods.values()]),
                           preview=np.asarray([value[2] for value in methods.values()]))
    write_json(manifest_path, {**identity, "design_sha256": design_sha})
    print(f"Locked {len(METHODS)} HUGSIM designs before opening official outcomes", flush=True)


def official_scores(first, costs):
    index = read_json(ACCEPTED)
    official = {}
    for row in index:
        case = row["case"]
        key = case["scenario_id"], case["model"].removeprefix("qwen-"), case["seed"]
        require(key not in official, f"Repeated official score: {key}")
        official[key] = row
    keys = [(scenario, head, seed) for scenario in first["scenario"] for head, seed in SLOTS]
    require(set(keys) == official.keys(), "Official rollout index differs from the frozen HUGSIM bank")
    episodes = first["episode"]
    tasks = zip(episodes.ravel(), costs["official_metrics_sha256"].ravel(),
                (official[key] for key in keys), strict=True)

    def verified_hdscore(task):
        episode_path, metrics_digest, row = task
        episode = Path(episode_path)
        raw = (episode / "OFFICIAL_METRICS.json").read_bytes()
        require(episode == Path(row["episode"]) and hashlib.sha256(raw).hexdigest() == metrics_digest.decode(),
                f"Official metrics source mismatch: {episode}")
        score = float(json.loads(raw)["hdscore"])
        require(score == row["score"]["hdscore"] and 0 <= score <= 1, f"Invalid official HD-score: {episode}")
        return score * 100

    # Allow a few shared-filesystem reads to overlap within the CPU allocation.
    with ThreadPoolExecutor(max_workers=8) as readers:
        scores = np.fromiter(readers.map(verified_hdscore, tasks), dtype=np.float64, count=len(keys))
    return scores.reshape(episodes.shape)


def grouped_bootstrap(groups):
    _, index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(index)
    count = len(sizes)
    rng = np.random.default_rng(20261130)
    weights = rng.multinomial(count, np.full(count, 1.0 / count), size=BOOTSTRAP_REPEATS)
    totals = weights @ sizes

    def interval(values):
        samples = weights @ np.bincount(index, weights=values) / totals
        return np.quantile(samples, [0.025, 0.975]).tolist()

    return interval


def evaluate(output):
    lock = read_json(output / "locked-design.json")
    require(lock["design_sha256"] == sha256(output / "locked-design.npz")
            and lock["first_inputs_sha256"] == sha256(output / "first_inputs.npz")
            and lock["costs_sha256"] == sha256(output / "costs.npz")
            and lock["groups_sha256"] == sha256(output / "inputs.json"),
            "Frozen HUGSIM analysis inputs changed")
    for code in lock["source_code"]:
        require(code["sha256"] == sha256(Path(code["path"])), f"Locked code changed: {code['path']}")
    with np.load(output / "locked-design.npz", allow_pickle=False) as design, \
            np.load(output / "first_inputs.npz", allow_pickle=False) as first, \
            np.load(output / "costs.npz", allow_pickle=False) as costs:
        ids = first["scenario"]
        groups = first["reconstruction"]
        require(np.array_equal(ids, design["scenario"]) and np.array_equal(ids, costs["scenario"]),
                "Mismatched cost, outcome, and design scenario axes")
        scores = official_scores(first, costs)
        duration, first_step_seconds = costs["episode_seconds"], costs["first_step_seconds"]
        proxy = design["proxy"]
        matrices = list(zip(design["methods"], design["probability"], design["correction"], design["preview"], strict=True))

    outcome_sha = write_npz(output / "outcomes.npz", scenario=ids, reconstruction=groups, **AXES, hdscore_pp=scores)
    interval = grouped_bootstrap(groups)
    reference = scores.mean(axis=-1)
    direct = np.where(proxy[:, 0].mean(axis=1) > proxy[:, 1].mean(axis=1), reference[:, 0], reference[:, 1])
    prepayment = first_step_seconds.sum(axis=(1, 2))
    total_all = duration.sum(axis=(1, 2))
    stats = {}
    variances, expected_costs = {}, {}
    for name, prob, correction, preview in matrices:
        local = exact_evaluation(prob, proxy if correction else np.zeros_like(proxy), scores, reference,
                                 np.zeros((1, len(ids))))
        remainder = duration - first_step_seconds if preview else duration
        edge_cost = remainder[:, 0, :, None] + remainder[:, 1, None, :]
        expected = (prob * edge_cost).sum(axis=(1, 2))
        if preview:
            expected += prepayment
        expected_costs[name] = expected
        variances[name] = local["mse"]
        stats[name] = {
            "previewed_first_steps": 6 if preview else 0,
            "expected_actual_episode_seconds": float(expected.mean()),
            "expected_actual_episode_seconds_ci95": interval(expected),
            "conditional_variance_pp2": float(local["mse"].mean()),
            "conditional_variance_pp2_ci95": interval(local["mse"]),
            "conditional_rmse_pp": float(np.sqrt(local["mse"].mean())),
            "absolute_error_pp": float(local["mae"].mean()),
            "expected_head_choice_hdscore_pp": float(local["value"].mean()),
        }
    base_cost = expected_costs["independent"]
    base_variance = variances["independent"]
    for name, stat in stats.items():
        stat["cost_vs_independent_ratio"] = stat["expected_actual_episode_seconds"] / float(base_cost.mean())
        stat["variance_vs_independent_ratio"] = stat["conditional_variance_pp2"] / float(base_variance.mean())
        stat["cost_difference_vs_independent_seconds_ci95"] = interval(expected_costs[name] - base_cost)
        stat["variance_difference_vs_independent_pp2_ci95"] = interval(variances[name] - base_variance)
        stat["relative_variance_time_product"] = stat["cost_vs_independent_ratio"] * stat["variance_vs_independent_ratio"]
    result = {
        "scenes": len(ids), "reconstructions": int(len(np.unique(groups))), "episodes": int(scores.size),
        "score_source": fingerprint(ACCEPTED), "locked_design_sha256": lock["design_sha256"],
        "outcomes_sha256": outcome_sha,
        "bootstrap_repeats": BOOTSTRAP_REPEATS, "methods": stats,
        "mean_full_bank_hdscore_pp": dict(zip(HEADS, reference.mean(axis=0).tolist())),
        "mean_full_bank_delta_il_minus_rl_pp": float((reference[:, 0] - reference[:, 1]).mean()),
        "full_bank_episode_seconds": float(total_all.mean()), "full_bank_episode_seconds_ci95": interval(total_all),
        "mean_first_six_seconds": float(prepayment.mean()), "mean_first_six_seconds_ci95": interval(prepayment),
        "navsim_proxy_direct_hdscore_pp": float(direct.mean()),
    }
    write_json(output / "comparison.json", result)
    print(f"Official HD-score and timed HUGSIM design comparison complete: {len(ids)} scenarios", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "lock", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source-model", type=Path, default=SOURCE_MODEL)
    args = parser.parse_args()
    output = args.output.resolve()
    require(PILOT in output.parents, f"Output must be within {PILOT}")
    with threadpool_limits(limits=1):
        if args.stage == "extract":
            extract(output)
        elif args.stage == "lock":
            lock_design(output, args.source_model.resolve())
        else:
            evaluate(output)


if __name__ == "__main__":
    main()
