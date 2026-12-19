"""Measure diversity and build preference stimuli in the PDM tracked frame."""

from pathlib import Path
import numpy as np
import sys, json, time, pickle, lzma, multiprocessing
from concurrent.futures import ProcessPoolExecutor
from navsim.evaluate.pdm_score_batch import pdm_score_batch_same_cache
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


class Capture(PDMSimulator):
    def simulate_proposals(self, states, initial_ego_state):
        self.latest = super().simulate_proposals(states, initial_ego_state)
        return self.latest


def init():
    global sim, scorer, sampling
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    sim = Capture(sampling)
    scorer = PDMScorer(sampling)
