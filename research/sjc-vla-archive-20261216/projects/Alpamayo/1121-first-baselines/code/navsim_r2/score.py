"""Evaluate saved Alpamayo trajectories with one frozen official NAVSIM version."""

import argparse
import lzma
import os
from pathlib import Path
import pickle
import sys
from uuid import uuid4

import numpy as np

from contract import V1_RUN, V2, V2_RUN, WORK, read, retry, write


def runtime(version):
    if version == 1:
        base = V1_RUN / "runtime"
        paths = [base, base / "nuplan-devkit"]
    else:
        paths = [V2, Path("/mnt/yehr_workspace/DrivoR/nuplan-devkit")]
    sys.path[:0] = [str(WORK / "deps"), str(WORK.parent / "hugsim/runtime/deps"), *map(str, paths)]
    os.environ.update(NUPLAN_MAPS_ROOT="/mnt/data/navsim/maps", NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
                      NAVSIM_EXP_ROOT=str(WORK / "runtime"), NAVSIM_DEVKIT_ROOT=str(paths[0]),
                      OPENSCENE_DATA_ROOT="/mnt/data/navsim")
    if int(np.__version__.split(".", 1)[0]) == 1:
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


def scoring(version, navhard=False):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    traffic = None
    if version == 1:
        official = read(V1_RUN / "inputs/binding.json")["metric"]
        sampling = TrajectorySampling(**official["proposal_sampling"])
        cfg = official["scorer"]
    else:
        from omegaconf import OmegaConf
        from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

        sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        cfg = OmegaConf.to_container(OmegaConf.load(
            V2 / "navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml").config, resolve=True)
        cfg = {key: value for key, value in cfg.items() if not key.startswith("_")}
        traffic = LogReplayTrafficAgents(sampling)
        if navhard:
            from hydra.utils import instantiate

            policy = V2 / "navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml"
            traffic = instantiate(OmegaConf.load(policy).reactive, sampling)
    return sampling, PDMSimulator(sampling), PDMScorer(sampling, PDMScorerConfig(**cfg)), traffic


def score_case(version, case, predictions, settings):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    sampling, simulator, scorer, traffic = settings
    token = case["token"]
    if predictions["token"] != token or predictions["candidate_count"] != 1:
        raise ValueError(f"Prediction identity does not match {token}")
    if version == 1:
        cache_path = Path(case["metric_cache"])
    else:
        cache_name = "metric_cache_navhard_v2" if case.get("navhard") else "metric_cache_v2"
        cache_path = V2_RUN / cache_name / case["log_name"] / "unknown" / token / "metric_cache.pkl"
    cache = pickle.loads(lzma.decompress(retry(cache_path.read_bytes)))
    rows = []
    for seed, plan in zip(predictions["seeds"], predictions["plans"], strict=True):
        poses = np.asarray(plan, dtype=np.float64)
        if poses.shape != (8, 3) or not np.isfinite(poses).all():
            raise ValueError(f"Invalid saved plan for {token}")
        trajectory = Trajectory(poses, TrajectorySampling(num_poses=8, interval_length=0.5))
        if version == 1:
            pred = pdm_score(cache, trajectory, sampling, simulator, scorer)
            score = float(pred.score)
            fields = {key: float(getattr(pred, key)) for key in (
                "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
                "time_to_collision_within_bound", "comfort", "driving_direction_compliance")}
            row = {"score": score, **fields}
        else:
            result, states = pdm_score(cache, trajectory, sampling, simulator, scorer, traffic)
            row = result.iloc[0].to_dict()
            score = float(row["pdm_score"])
            if not np.isfinite(states).all():
                raise ValueError(f"Nonfinite v2 simulated states for {token}")
            row.update(log_name=cache.log_name, frame_type=cache.scene_type,
                       start_time=cache.timepoint.time_s, ego_simulated_states=states)
            if case.get("navhard"):
                from nuplan.common.actor_state.state_representation import StateSE2
                from nuplan.common.geometry.convert import relative_to_absolute_poses

                start = cache.ego_state.rear_axle
                endpoint, = relative_to_absolute_poses(start, [StateSE2(*poses[-1])])
                row.update(endpoint_x=endpoint.x, endpoint_y=endpoint.y, start_point_x=start.x,
                           start_point_y=start.y)
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid NAVSIM v{version} score for {token}")
        rows.append(dict(row, token=token, seed=seed, model=predictions["model"]))
    return rows


def run(version, plan, inference, output, rank):
    selected = read(plan)
    cases = selected["cases"][rank::selected["ranks"]]
    if read(inference / "INFERRED.json")["scenes"] != len(cases):
        raise ValueError("Incomplete inference shard")
    runtime(version)
    settings = scoring(version, navhard=selected.get("split") == "NAVHARD")
    output.mkdir(parents=True, exist_ok=True)
    for begin in range(0, len(cases), 64):
        chunk = cases[begin:begin+64]
        path = output / f"{begin:06}.pkl"
        if path.exists():
            records = pickle.loads(retry(path.read_bytes))
            if [(r["token"], r["seed"]) for r in records] != [
                    (case["token"], seed) for case in chunk for seed in selected["seeds"]]:
                raise ValueError(f"Score checkpoint belongs to another shard: {path}")
            continue
        rows = []
        for i, case in enumerate(chunk, begin):
            prediction = read(inference / f"{i:06}.json")
            if (prediction["model"], prediction["seeds"]) != (selected["model"], selected["seeds"]):
                raise ValueError(f"Prediction policy and seeds disagree at rank {rank}, case {i}")
            rows.extend(score_case(version, case, prediction, settings))
        temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        payload = pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            retry(lambda: temp.write_bytes(payload))
            try:
                retry(lambda: os.replace(temp, path))
            except FileNotFoundError:
                if retry(path.read_bytes) != payload:
                    raise
        finally:
            retry(lambda: temp.unlink(missing_ok=True))
        write(output / "LIVE.json", {"scenes": begin+len(chunk)})
        print(version, rank, begin+len(chunk), len(cases), flush=True)
    write(output / "LIVE.json", {"scenes": len(cases)})
    write(output / "SCORED.json", {"status": "scored", "version": version, "scenes": len(cases)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int, choices=(1, 2))
    parser.add_argument("plan", type=Path)
    parser.add_argument("inference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    if any(not path.resolve().is_relative_to(WORK) for path in (args.plan, args.inference, args.output)):
        parser.error("Use NAVSIM task-local plans and output")
    run(args.version, args.plan, args.inference, args.output, args.rank)
