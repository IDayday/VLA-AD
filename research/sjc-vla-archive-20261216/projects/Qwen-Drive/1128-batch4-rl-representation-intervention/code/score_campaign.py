"""Use the frozen NAVSIM v1.1 simulator and scorer on submitted paths."""
from dataclasses import asdict
from functools import lru_cache
import lzma
import pickle

import numpy as np
from nav_run import scoring_runtime


@lru_cache(maxsize=1)
def runtime():
    _, scoring = scoring_runtime(1)
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    sampling, simulator, scorer, _ = scoring(1)
    return Trajectory, pdm_score, TrajectorySampling(num_poses=8,interval_length=.5), sampling, simulator, scorer


@lru_cache(maxsize=2)
def load_cache(path):
    runtime()
    with lzma.open(path,"rb") as f:
        return pickle.load(f)


def score_case(case,plan):
    Trajectory,pdm_score,trajectory_sampling,sampling,simulator,scorer=runtime()
    cache=load_cache(case["scoring"]["cache_v1"])
    poses=np.asarray(plan,dtype=np.float64)
    assert poses.shape==(8,3) and np.isfinite(poses).all()
    results={k:float(v) for k,v in asdict(
        pdm_score(cache,Trajectory(poses,trajectory_sampling),sampling,simulator,scorer)).items()}
    assert np.isfinite(list(results.values())).all() and 0 <= results["score"] <= 1
    return results
