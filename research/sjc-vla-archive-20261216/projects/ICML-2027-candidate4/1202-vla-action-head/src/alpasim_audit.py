"""Verify paired AlpaSim inputs and aggregate frozen official Evaluator output."""

import argparse
import asyncio
from contextlib import aclosing
import json
from pathlib import Path

import yaml

from alpasim_contract import DRIVER_RPC_VERSIONS, SCENES, SIM_RPC_VERSIONS, digest, population, read, task_path, write
from alpasim_run import ARMS, prior_stack, settings


MATCHED_FIRST = ("inference_seed", "camera_us", "history_us", "command", "rgb_shape", "rgb_sha256",
                 "initial_aux_sha256", "initial_rig_pose_sha256")


def config_identity(root):
    user = yaml.safe_load((root / "user-config.yaml").read_text())
    simulation = dict(user["simulation_config"])
    del simulation["ego_mask_overrides_file"]
    return (simulation, user["scenes"], yaml.safe_load((root / "ego_mask_overrides.yaml").read_text()),
            digest(root / "controller-config.yaml"), digest(root / "eval-config.yaml"))


def static_gate(staged, output):
    plan = read(staged / "plan.json")
    cases = plan["cases"][:1]
    output.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        target = output / arm
        target.mkdir()
        settings(plan, cases, target, 25700, arm)
    native, direct = (config_identity(output / arm) for arm in ARMS)
    if native != direct:
        raise ValueError("The paired static simulation configurations differ")
    proof = {"status": "static_match", "clip": cases[0], "simulation_config": native[0], "scene": native[1],
             "controller_sha256": native[3], "evaluator_sha256": native[4]}
    write(output / "acceptance.json", proof)
    print(json.dumps(proof, indent=2))


async def validate_session(asl, seed):
    from alpasim_utils.logs import async_read_pb_log

    async with aclosing(async_read_pb_log(str(asl), raise_on_malformed=True)) as entries:
        async for record in entries:
            if record.WhichOneof("log_entry") == "driver_session_request":
                if record.driver_session_request.random_seed == seed:
                    return
                raise ValueError(f"Driver seed mismatch in {asl}")
    raise ValueError(f"No driver session in {asl}")


def inspect_rollout(row, arm_root):
    directory = Path(row["rollout_directory"]).resolve(strict=True)
    if not directory.is_relative_to(arm_root.resolve(strict=True)) or directory.name != row["rollout_uuid"]:
        raise ValueError(f"Rollout identity disagrees with its result directory: {directory}")
    asl = directory / "rollout.asl"
    trace = arm_root / "input_trace" / f"{row['rollout_uuid']}.jsonl"
    values = [json.loads(line) for line in trace.read_text().splitlines()]
    for index, decision in enumerate(values):
        if (decision["decision"], decision["inference_seed"], decision["arm"], decision["waypoints_us"]) != (
                index, row["seed"] + index, row["model"], [decision["camera_us"] + i * 500_000 for i in range(1, 9)]):
            raise ValueError(f"Invalid decision seed, model or output timestamps in {trace}")
        if decision["history_us"] != [decision["camera_us"] - i * 500_000 for i in (3, 2, 1, 0)]:
            raise ValueError(f"Unexpected causal state history in {trace}")
    if not values or not (directory / "metrics.parquet").is_file():
        raise ValueError(f"No model decisions or missing Evaluator output for {directory}")
    return values[0], len(values), asl


async def gather(batch_paths, smoke):
    suite = population()
    paired = {}
    versions = set()
    arm_versions = {arm: set() for arm in ARMS}
    common = None
    config = None
    shared_config = None
    bindings = None
    scopes = set()
    for root in batch_paths:
        root = task_path(root).resolve(strict=True)
        plan = read(root / "plan.json")
        scope = plan["scope"]
        if scope["smoke"] != smoke:
            raise ValueError("The assessment must declare the staged smoke or full scope")
        key = (plan["profile"], plan["seed"], plan["checkpoint_sha256"], plan["feature_width"], plan["steps"],
               plan["policy_module"], scope["shards"])
        if common is None:
            common = key
            bindings = plan["source_sha256"]
        if common != key or bindings != plan["source_sha256"] or scope["shard"] in scopes:
            raise ValueError("Incompatible or duplicate staged batches")
        scopes.add(scope["shard"])
        launch = read(root / "launch.json")
        if launch["plan_only"] or launch["plan_sha256"] != digest(root / "plan.json") or read(root / "runtime-abi.json")["profile"] != plan["profile"]:
            raise ValueError(f"Batch launch and runtime do not match the plan in {root}")
        if read(root / "exit-status.json") != {str(i): 0 for i in range(plan["ranks"])}:
            raise ValueError(f"Nonzero rank exit or missing result in {root}")
        for rank in range(plan["ranks"]):
            ranks = root / f"rank-{rank:02}"
            if read(ranks / "rank-status.json") != dict.fromkeys(ARMS, 0):
                raise ValueError(f"Failed paired rollout within {ranks}")
            native, direct = (config_identity(ranks / arm) for arm in ARMS)
            if native != direct:
                raise ValueError(f"Simulator conditions differ between arms: {ranks}")
            config = (ranks / "native/eval-config.yaml") if config is None else config
            shared_config = (native[0], native[3], native[4]) if shared_config is None else shared_config
            if shared_config != (native[0], native[3], native[4]):
                raise ValueError("Simulator, controller or evaluator config varies across ranks")
            for case in plan["cases"][rank::plan["ranks"]]:
                clip, seed = case["clip_id"], case["seed"]
                if clip in paired or clip not in suite or plan["scenes"][clip] != suite[clip] or seed != plan["seed"]:
                    raise ValueError("Unknown, changed or duplicate paired case")
                rows, initial, decisions = {}, {}, {}
                for arm in ARMS:
                    arm_root = ranks / arm
                    row = read(arm_root / "receipts" / f"{clip}--{seed}.json")
                    if (row["clip_id"], row["seed"], row["model"], row["navigation"], row["success"]) != (
                        clip, seed, arm, "recorded", True
                    ):
                        raise ValueError(f"Failed registered rollout for {clip}/{arm}")
                    first, number, asl = inspect_rollout(row, arm_root)
                    await validate_session(asl, seed)
                    rows[arm] = row
                    initial[arm] = {field: first[field] for field in MATCHED_FIRST}
                    decisions[arm] = number
                    versions.add(tuple(row[field] for field in ("runtime", "renderer", "physics")))
                    arm_versions[arm].add(row["driver"])
                if initial["native"] != initial["direct"]:
                    raise ValueError(f"First observations failed exact paired equality: {clip}")
                paired[clip] = {"rows": rows, "initial_observation": initial["native"], "decisions": decisions}
    if (not paired or (not smoke and (set(paired) != suite.keys() or scopes != set(range(common[-1]))))
            or versions != {SIM_RPC_VERSIONS} or arm_versions != {arm: {tag} for arm, tag in DRIVER_RPC_VERSIONS.items()}):
        raise ValueError("Unexpected paired cohort, runtime versions or renderer identity")
    return paired, config, common, bindings, versions, arm_versions


def accept(args, root):
    native, _ = prior_stack()
    native.ensure_cpu_libraries()
    from aggregate_campaign import aggregate

    paired, cfg, binding, sources, runtime, driver = asyncio.run(gather(args.batches, args.smoke))
    root.mkdir(parents=True, exist_ok=False)
    metrics = {arm: aggregate([paired[clip]["rows"][arm] for clip in sorted(paired)], root / arm, cfg) for arm in ARMS}
    receipt = {"status": "smoke" if args.smoke else "accepted", "suite": "NuRec 26.01 eval875",
               "scenes_per_arm": len(paired), "expected_full_corpus": SCENES,
               "binding_fields": ["renderer_profile", "seed", "direct_checkpoint_sha256", "feature_width", "steps",
                                  "policy_module", "shard_count"],
               "binding": binding, "source_sha256": sources, "runtime_renderer_physics": list(runtime),
               "driver_versions": {arm: sorted(values) for arm, values in driver.items()},
               "data": paired, "metrics": metrics}
    write(root / "acceptance.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--static", type=Path)
    option.add_argument("--batches", type=Path, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = task_path(args.output)
    if args.static:
        static_gate(args.static, root)
    else:
        accept(args, root)


if __name__ == "__main__":
    main()
