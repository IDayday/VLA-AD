"""Summarize the fixed HUGSIM window/continuation comparisons as runs complete."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path

from qwen_cohort import PILOT, digest, read, write_local
from qwen_hugsim import trace_rows
from qwen_hugsim_extension import EXTENSION, ROOT as RL_ROOT, extended_schedule
from qwen_hugsim_protocol import CONTINUATIONS, MANIFEST, PREFIX, WINDOW, schedule
from qwen_hugsim_replay import ROOT as IL_ROOT

SCORE_KEYS = ("hdscore", "pdms", "nc", "dac", "ttc", "c", "rc")


def receipt(continuation, scenario, head, seed):
    root = {"il": IL_ROOT, "rl": RL_ROOT}[continuation]
    folder = root / "episodes" / scenario / f"{head}-{seed}"
    path = folder / "ACCEPTED.json"
    if not path.is_file():
        return None
    paired = None
    if continuation == "rl":
        pair = RL_ROOT / "matched" / scenario / f"{head}-{seed}.json"
        if not pair.is_file():
            return None
        paired = read(pair)
        if not paired["passed"]:
            raise ValueError(f"The extension arm differs before continuation: {pair}")
    run = read(path)
    directory = Path(run["episode_path"])
    sources = {name: directory / file for name, file in (("trace", "fork-steps.jsonl"),
               ("official", "OFFICIAL_METRICS.json"), ("simulator_data", "data.pkl"))}
    if any(digest(source) != run[f"{name}_sha256"] for name, source in sources.items()):
        raise ValueError(f"Unexpected modified episode evidence: {directory}")
    if paired is not None and (paired["extension"] != str(directory) or paired["compared_prefix_steps"] != min(PREFIX + WINDOW, run["steps"])):
        raise ValueError(f"Unexpected matched extension arm: {directory}")
    official = read(sources["official"])
    scores = run["raw_official_scores"]
    if any(scores[key] != official[key] or not isfinite(scores[key]) for key in SCORE_KEYS):
        raise ValueError(f"Official score differs from the accepted receipt: {directory}")
    source = sources["trace"]
    steps = trace_rows(source)
    if len(steps) != run["steps"]:
        raise ValueError(f"Physical step count differs from the accepted receipt: {source}")
    expected = schedule if continuation == "il" else extended_schedule
    for index, step in enumerate(steps):
        if step["step"] != index or tuple(step[key] for key in ("phase", "head", "action_seed")) != expected(run["case"], run["arm"], index):
            raise ValueError(f"Unexpected executed phase, head or seed: {source}/{index}")
    pivot = None if len(steps) <= PREFIX else steps[PREFIX]
    window_end = None if len(steps) < PREFIX + WINDOW else steps[PREFIX + WINDOW - 1]
    suffix = None if len(steps) <= PREFIX + WINDOW else steps[PREFIX + WINDOW]
    return {"path": str(path), "steps": len(steps), "reached_window": pivot is not None,
            "finished_window": window_end is not None, "executed_continuation": len(steps) > PREFIX + WINDOW,
            "first_window_action": None if pivot is None else {key: pivot["controller_input"][key]
                for key in ("acc", "steer_rate")}, "window_end": None if window_end is None else window_end["ego_after"],
            "window_start": None if pivot is None else pivot["ego_before"],
            "first_window_noise": None if pivot is None else pivot["turn"]["expert_noise_sha256"],
            "first_window_camera": None if pivot is None else pivot["camera"],
            "suffix_start": None if suffix is None else {key: suffix[key]
                for key in ("ego_before", "camera", "processed_input_sha256")},
            "suffix_noise_sha256_by_step": [step["turn"]["expert_noise_sha256"] for step in steps[PREFIX + WINDOW:]],
            "scores": scores, "terminal": run["terminal"], "travel_m": run["travel_m"],
            "matched_original_steps": paired["compared_prefix_steps"] if paired is not None else None,
            "seconds": run["seconds"]}


def contrast(il_arm, rl_arm):
    if il_arm is None or rl_arm is None:
        return None
    scores = {key: rl_arm["scores"][key] - il_arm["scores"][key] for key in il_arm["scores"]}
    first = None
    if il_arm["reached_window"] and rl_arm["reached_window"]:
        for key in ("window_start", "first_window_noise", "first_window_camera"):
            if il_arm[key] != rl_arm[key]:
                raise ValueError(f"Window assignment is confounded at matched intervention start: {key}")
        first = {key: rl_arm["first_window_action"][key] - il_arm["first_window_action"][key]
                 for key in ("acc", "steer_rate")}
    return {"delta_rl_minus_il": scores, "first_command_delta": first,
            "reached_window_both": il_arm["reached_window"] and rl_arm["reached_window"],
            "both_executed_continuation": il_arm["executed_continuation"] and rl_arm["executed_continuation"]}


def make_report(target, require_complete=False):
    manifest = read(MANIFEST)
    records = []
    repeated = defaultdict(list)
    seed_sensitivity = {}
    for case in manifest["cases"]:
        scenario = case["scenario_id"]
        for seed in CONTINUATIONS:
            arms = {tail: {head: receipt(tail, scenario, head, seed) for head in ("il", "rl")}
                    for tail in ("il", "rl")}
            noises = defaultdict(list)
            for heads in arms.values():
                for arm in heads.values():
                    if arm is not None:
                        for step, sha in enumerate(arm["suffix_noise_sha256_by_step"], PREFIX + WINDOW):
                            noises[step].append(sha)
            if any(len(set(hashes)) != 1 for hashes in noises.values()):
                raise ValueError(f"Shared continuation seed has different actual noises in {scenario}/{seed}")
            comparable_suffix_starts = 0
            for head in ("il", "rl"):
                left, right = (arms[tail][head] for tail in ("il", "rl"))
                if left and right and left["executed_continuation"] and right["executed_continuation"]:
                    if left["suffix_start"] != right["suffix_start"]:
                        raise ValueError(f"Continuation takeover started from different observations in {scenario}/{head}/{seed}")
                    comparable_suffix_starts += 1
            effects = {tail: contrast(heads["il"], heads["rl"]) for tail, heads in arms.items()}
            observed = all(v is not None for v in effects.values())
            full = observed and all(v["both_executed_continuation"] for v in effects.values())
            il_delta, rl_delta = (effects[tail]["delta_rl_minus_il"]["hdscore"] if effects[tail] else None
                                  for tail in ("il", "rl"))
            reversal = il_delta * rl_delta < 0 if full else None
            interaction = {key: effects["rl"]["delta_rl_minus_il"][key] - effects["il"]["delta_rl_minus_il"][key]
                           for key in SCORE_KEYS} if observed else None
            continuation_effects = {head: {key: arms["rl"][head]["scores"][key] - arms["il"][head]["scores"][key]
                                    for key in SCORE_KEYS} for head in ("il", "rl")} if observed else None
            if full:
                repeated[scenario].append((reversal, il_delta > 0, rl_delta > 0))
            records.append({"scenario": scenario, "continuation_seed": seed, "complete": observed,
                            "both_windows_and_continuations_executed": full, "hdscore_reversal": reversal,
                            "matched_suffix_start_window_heads": comparable_suffix_starts,
                            "physical_suffix_steps_with_matching_noise_across_arms": sum(len(hashes) > 1 for hashes in noises.values()),
                            "hdscore_interaction": interaction["hdscore"] if interaction is not None else None,
                            "score_interactions": interaction, "rl_minus_il_continuation_by_window": continuation_effects,
                            "arms": arms, "effects": effects})
        one, two = records[-len(CONTINUATIONS):]
        if all(row["complete"] for row in (one, two)):
            seed_sensitivity[scenario] = {}
            for tail in ("il", "rl"):
                for head in ("il", "rl"):
                    left, right = (row["arms"][tail][head] for row in (one, two))
                    if left["executed_continuation"] and right["executed_continuation"]:
                        if (left["suffix_start"] != right["suffix_start"]
                                or left["suffix_noise_sha256_by_step"][0] == right["suffix_noise_sha256_by_step"][0]):
                            raise ValueError(f"Unmatched start or repeated suffix noise across seeds in {scenario}/{tail}/{head}")
                first, second = (row["effects"][tail]["delta_rl_minus_il"] for row in (one, two))
                seed_sensitivity[scenario][tail] = {"window_effect_seed2_minus_seed1": {key: second[key] - first[key]
                    for key in SCORE_KEYS}, "hdscore_window_effect_reversal_over_seed": first["hdscore"] * second["hdscore"] < 0,
                    "seed2_minus_seed1_by_window": {head: {key: two["arms"][tail][head]["scores"][key] -
                                             one["arms"][tail][head]["scores"][key] for key in SCORE_KEYS} for head in ("il", "rl")}}
    counted = sum(v is not None for record in records for heads in record["arms"].values() for v in heads.values())
    step_counts = {}
    for tail in ("il", "rl"):
        observed = [arm for row in records for arm in row["arms"][tail].values() if arm is not None]
        counts = [arm["steps"] for arm in observed]
        step_counts[tail] = {"arms": len(observed), "total_physical_steps": sum(counts),
            "range_steps_per_arm": [min(counts), max(counts)] if counts else None,
            "total_episode_wall_seconds": sum(arm["seconds"] for arm in observed),
            "suffix_executed_arms": sum(arm["executed_continuation"] for arm in observed)}
    value = {"expected_episodes": 2 * manifest["episodes_expected"], "accepted_episodes": counted,
             "expected_scenario_seed_pairs": len(manifest["cases"]) * len(CONTINUATIONS),
             "complete_scenario_seed_pairs": sum(r["complete"] for r in records),
             "pairs_with_both_continuations_executed": sum(r["both_windows_and_continuations_executed"] for r in records),
             "reversal_count": sum(r["hdscore_reversal"] is True for r in records),
             "reversal_both_seeds": [name for name, outcomes in repeated.items() if len(outcomes) == 2 and all(x[0] for x in outcomes)],
             "same_direction_reversal_both_seeds": [name for name, outcomes in repeated.items()
                 if len(outcomes) == 2 and outcomes[0] == outcomes[1] and outcomes[0][0]],
             "score_effect_definition": "official window RL minus window IL within a continuation head and seed",
             "interaction_definition": "window effect under RL continuation minus window effect under IL continuation",
             "physical_step_counts_by_continuation": step_counts,
             "seed_sensitivity": seed_sensitivity,
             "source_sha256": {str(path): digest(path) for path in (MANIFEST, EXTENSION)}, "records": records}
    if require_complete and value["accepted_episodes"] != value["expected_episodes"]:
        raise ValueError(f"Expected {value['expected_episodes']} accepted HUGSIM arms, found {counted}")
    write_local(target, value)
    print(f"Summarized {counted}/{value['expected_episodes']} accepted HUGSIM arms", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT / "results/qwen-hugsim-fork-contrasts.json")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(PILOT / "results"):
        parser.error("Use a task-local result file")
    make_report(args.output, args.require_complete)
