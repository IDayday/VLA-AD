"""Compile command trajectories with the pinned NAVSIM LQR+bicycle simulator."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from native.banks import SUPRIM, SUPRIM_VOCAB_SHA256

TASK = Path(__file__).resolve().parents[1]
WORKSPACE = TASK.parents[1]
V1 = WORKSPACE / 'ReCogDrive/1015-query_fp32_baseline/runtime'
V2 = WORKSPACE / 'ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2'
NUPLAN_V2 = Path('/mnt/yehr_workspace/DrivoR/nuplan-devkit')
DEPS = WORKSPACE / 'Alpamayo/1121-first-baselines/work'
NATIVE_DT = 0.1
NATIVE_STEPS = 40
COARSE_STEPS = np.arange(4, NATIVE_STEPS, 5)
SPEED_GRID = np.array([-2, -1, -.5, 0, .1, .2, .4, .6, .8, *range(1, 33)], dtype=np.float64)
ACCEL_GRID = np.array([-6., -3., 0., 3., 6.], dtype=np.float64)
RUNTIME_PATHS = {'v1.1': (V1, V1/'nuplan-devkit'), 'v2.2': (V2, NUPLAN_V2)}
EXPECTED_FILES = ('pdm_simulator.py', 'batch_lqr.py', 'batch_lqr_utils.py', 'batch_kinematic_bicycle.py')
NATIVE_RELATIVE = Path('navsim/planning/simulation/planner/pdm_planner/simulation')


def activate_runtime(version, cache_root):
    """Select one pinned version per process. The two packages use identical names."""
    navsim_root, nuplan_root = RUNTIME_PATHS[version]
    other = sys.modules.get('navsim')
    if other is not None and not Path(other.__file__).resolve().is_relative_to(navsim_root.resolve()):
        raise RuntimeError('Start a separate process for the requested NAVSIM version')
    locations = (navsim_root, nuplan_root, DEPS/'navsim/deps', DEPS/'hugsim/runtime/deps')
    sys.path[:0] = [str(p) for p in locations if str(p) not in sys.path]
    cache_root.mkdir(parents=True, exist_ok=True)
    for key in ('MPLCONFIGDIR', 'XDG_CACHE_HOME', 'NUMBA_CACHE_DIR', 'TMPDIR'):
        os.environ[key] = str(cache_root)
    os.environ.update(NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps', NUPLAN_MAP_VERSION='nuplan-maps-v1.0',
                      OPENSCENE_DATA_ROOT='/mnt/data/navsim', NAVSIM_DEVKIT_ROOT=str(navsim_root),
                      NAVSIM_EXP_ROOT=str(cache_root))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_vocabulary(path=SUPRIM/'test_8192_kmeans.npy'):
    if checksum(path) != SUPRIM_VOCAB_SHA256:
        raise ValueError(f'Unexpected released vocabulary identity at {path}')
    poses = np.load(path, mmap_mode='r', allow_pickle=False)
    if poses.shape != (8192, NATIVE_STEPS, 3) or not np.isfinite(poses).all():
        raise ValueError('Expected 8192 command trajectories with 40 0.1 s future poses')
    return poses


def wrap_heading(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def estimate_steering(history, wheelbase=3.089):
    """Optional history-only diagnostic, outside the official zero-steering condition."""
    past = np.asarray(history, dtype=np.float64)
    if past.shape != (4, 3) or not np.isfinite(past).all():
        raise ValueError('Expected four finite ego-local (x,y,heading) history poses')
    delta = np.diff(past, axis=0)
    longitudinal = (delta[:, :2] * np.stack((np.cos(past[:-1, 2]), np.sin(past[:-1, 2])), axis=-1)).sum(axis=-1)
    support = np.abs(longitudinal) >= .2
    if not support.any():
        return 0.0
    turn = wrap_heading(delta[support, 2])
    forward = longitudinal[support]
    curvature = float(forward @ turn / (forward @ forward))
    return float(np.clip(np.arctan(wheelbase*curvature), -np.pi/3, np.pi/3))


def prepare_commands(poses, interval):
    """Build 0–4 s command poses on the evaluator's 10 Hz rear-axle grid."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[-1] != 3 or not np.isfinite(poses).all():
        raise ValueError('Command poses must have shape [N,T,3]')
    initial = np.zeros((len(poses), 1, 3), dtype=np.float64)
    joined = np.concatenate((initial, poses), axis=1)
    if interval == .1 and poses.shape[1] == 40:
        return joined
    if interval != .5 or poses.shape[1] != 8:
        raise ValueError('Expected 40 poses at 0.1 s or 8 poses at 0.5 s')
    idx = np.arange(NATIVE_STEPS+1)
    low = np.minimum(idx//5, 7)
    weight = (idx-5*low)/5
    result = joined[:, low] + weight[None, :, None]*(joined[:, low+1]-joined[:, low])
    result[..., 2] = wrap_heading(joined[:, low, 2] + weight[None]*wrap_heading(joined[:, low+1, 2]-joined[:, low, 2]))
    return result


class NativeExecution:
    """Exact native simulator with proposal profile reuse across ego states."""

    def __init__(self, poses, *, interval=.1, profile_reuse=True):
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

        self.vehicle = get_pacifica_parameters()
        self.sampling = TrajectorySampling(num_poses=NATIVE_STEPS, interval_length=NATIVE_DT)
        self.simulator = PDMSimulator(self.sampling)
        command = prepare_commands(poses, interval)
        self.states = np.zeros((*command.shape[:2], StateIndex.size()), dtype=np.float64)
        self.states[..., StateIndex.STATE_SE2] = command
        if profile_reuse:
            from navsim.planning.simulation.planner.pdm_planner.simulation.batch_lqr import BatchLQRTracker
            from navsim.planning.simulation.planner.pdm_planner.simulation.batch_lqr_utils import (
                get_velocity_curvature_profiles_with_derivatives_from_poses,
            )

            class PreparedTracker(BatchLQRTracker):
                def __init__(self, original):
                    self.__dict__.update(vars(original))
                    velocity, _, curvature, _ = get_velocity_curvature_profiles_with_derivatives_from_poses(
                        discretization_time=self._discretization_time, poses=command,
                        jerk_penalty=self._jerk_penalty, curvature_rate_penalty=self._curvature_rate_penalty,
                    )
                    self.velocity, self.curvature = velocity, curvature

                def update(self, proposal_states):
                    if not np.shares_memory(proposal_states, states):
                        raise ValueError('Prepared tracker received a different command bank')
                    super().update(proposal_states)
                    self._velocity_profile, self._curvature_profile = self.velocity, self.curvature

            states = self.states
            self.simulator._tracker = PreparedTracker(self.simulator._tracker)

    def run(self, vx, ax, *, vy=0., ay=0., steering=0., vehicle=None):
        from nuplan.common.actor_state.ego_state import EgoState
        from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

        fields = (vx, ax, vy, ay, steering)
        if not np.isfinite(fields).all():
            raise ValueError('Nonfinite current state')
        ego = EgoState.build_from_rear_axle(StateSE2(0., 0., 0.), StateVector2D(vx, vy),
            StateVector2D(ax, ay), steering, TimePoint(0), vehicle or self.vehicle)
        simulated = self.simulator.simulate_proposals(self.states, ego)
        return simulated[:, 1:, StateIndex.STATE_SE2].copy()


def bracket(grid, value):
    value = np.clip(value, grid[0], grid[-1])
    upper = np.clip(np.searchsorted(grid, value, side='right'), 1, len(grid)-1)
    lower = upper-1
    return lower, upper, (value-grid[lower])/(grid[upper]-grid[lower])


def interpolate_poses(left, right, fraction):
    diff = right-left
    diff[..., 2] = wrap_heading(diff[..., 2])
    result = left + fraction*diff
    result[..., 2] = wrap_heading(result[..., 2])
    return result


class TrackingLookup:
    def __init__(self, root):
        root = Path(root)
        with (root/'TABLE.json').open() as f:
            self.identity = json.load(f)
        if self.identity['vocabulary_sha256'] != SUPRIM_VOCAB_SHA256:
            raise ValueError('Execution geometry vocab mismatch')
        self.speed = np.asarray(self.identity['speed_grid'], dtype=np.float64)
        self.accel = np.asarray(self.identity['acceleration_grid'], dtype=np.float64)
        self.values = np.load(root/'execution.npy', mmap_mode='r', allow_pickle=False)
        if self.values.shape != (len(self.speed), len(self.accel), 8192, NATIVE_STEPS, 3):
            raise ValueError('Invalid execution table shape')

    def query(self, vx, ax, ids=None, steps=None):
        """Interpolate only requested actions and future sampling indices."""
        if not np.isfinite([vx, ax]).all():
            raise ValueError('Nonfinite current state')
        v0, v1, vw = bracket(self.speed, vx)
        a0, a1, aw = bracket(self.accel, ax)
        selection = slice(None) if ids is None else np.asarray(ids)
        ticks = slice(None) if steps is None else np.asarray(steps)

        def extract(v, a):
            if isinstance(selection, slice) or isinstance(ticks, slice):
                return self.values[v, a, selection][:, ticks]
            return self.values[v, a, selection[:, None], ticks[None]]

        lo = interpolate_poses(extract(v0, a0), extract(v0, a1), aw)
        hi = interpolate_poses(extract(v1, a0), extract(v1, a1), aw)
        return interpolate_poses(lo, hi, vw).astype(np.float32, copy=False)

    def as_torch(self, device, steps=COARSE_STEPS):
        """Move the desired time slices once, returning a batched torch lookup."""
        import torch
        axis = self.values if steps is None else np.take(self.values, steps, axis=3)
        table = torch.tensor(np.asarray(axis), device=device, dtype=torch.float32)
        velocity = torch.tensor(self.speed, device=device, dtype=torch.float32)
        accel = torch.tensor(self.accel, device=device, dtype=torch.float32)

        def lookup(vx, ax, ids):
            if vx.ndim != 1 or ax.shape != vx.shape or ids.ndim not in (1, 2):
                raise ValueError('Expected vx, ax [batch] and ids [actions] or [batch, actions]')
            if ids.ndim == 1:
                ids = ids[None, :]

            def bounds(grid, value):
                value = value.float().contiguous().clamp(grid[0], grid[-1])
                upper = torch.searchsorted(grid, value, right=True).clamp(1, len(grid)-1)
                lower = upper-1
                fraction = (value-grid[lower])/(grid[upper]-grid[lower])
                return lower[:, None], upper[:, None], fraction[:, None, None, None]

            def blend(x, y, w):
                d = y-x
                heading = torch.atan2(d[..., 2].sin(), d[..., 2].cos())
                result = x + w*torch.cat((d[..., :2], heading[..., None]), dim=-1)
                theta = torch.atan2(result[..., 2].sin(), result[..., 2].cos())
                return torch.cat((result[..., :2], theta[..., None]), dim=-1)

            v0, v1, vw = bounds(velocity, vx)
            a0, a1, aw = bounds(accel, ax)
            low = blend(table[v0, a0, ids], table[v0, a1, ids], aw)
            high = blend(table[v1, a0, ids], table[v1, a1, ids], aw)
            return blend(low, high, vw)

        return lookup


def compile_block(job):
    first, last, vocabulary_path, interval, destination = job
    bank = np.load(vocabulary_path, mmap_mode='r', allow_pickle=False)[first:last]
    if interval == .5:
        bank = bank[:, COARSE_STEPS]
    result = np.load(destination, mmap_mode='r+', allow_pickle=False)
    simulator = NativeExecution(bank, interval=interval)
    for i, j in itertools.product(range(len(SPEED_GRID)), range(len(ACCEL_GRID))):
        simulated = simulator.run(float(SPEED_GRID[i]), float(ACCEL_GRID[j]))
        if not np.isfinite(simulated).all():
            raise ValueError(f'Nonfinite native states on grid ({i},{j}), actions {first}–{last}')
        result[i, j, first:last] = simulated
    result.flush()
    return first, last


def build_table(output, version, vocabulary_path, interval=.1, workers=1):
    if (output/'TABLE.json').exists() or (output/'execution.npy').exists():
        raise FileExistsError(f'An execution table already exists at {output}')
    started = time.perf_counter()
    bank = load_vocabulary(vocabulary_path)
    output.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.build-', dir=output))
    try:
        result = np.lib.format.open_memmap(temporary/'execution.npy', mode='w+', dtype=np.float32,
                                            shape=(len(SPEED_GRID), len(ACCEL_GRID), 8192, NATIVE_STEPS, 3))
        del result
        jobs = []
        for first in range(0, len(bank), 1024):
            last = min(first+1024, len(bank))
            jobs.append((first, last, vocabulary_path, interval, temporary/'execution.npy'))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for first, last in pool.map(compile_block, jobs):
                print(f'actions={first}:{last}/{len(bank)} wall_s={time.perf_counter()-started:.1f}', flush=True)
        navsim_root, _ = RUNTIME_PATHS[version]
        receipt = {'version': version, 'native_dt_s': NATIVE_DT, 'command_dt_s': interval,
                   'vocabulary_path': str(vocabulary_path), 'vocabulary_sha256': SUPRIM_VOCAB_SHA256,
                   'code_sha256': checksum(Path(__file__)), 'speed_grid': SPEED_GRID.tolist(),
                   'acceleration_grid': ACCEL_GRID.tolist(), 'native_steering_rad': 0.,
                   'files': {name: checksum(navsim_root/NATIVE_RELATIVE/name) for name in EXPECTED_FILES},
                   'elapsed_s': time.perf_counter()-started, 'workers': workers}
        (temporary/'TABLE.json').write_text(json.dumps(receipt, indent=2)+'\n')
        (temporary/'execution.npy').rename(output/'execution.npy')
        (temporary/'TABLE.json').rename(output/'TABLE.json')
    finally:
        for p in temporary.iterdir():
            p.unlink()
        temporary.rmdir()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--version', choices=RUNTIME_PATHS, default='v2.2')
    parser.add_argument('--vocabulary', type=Path, default=SUPRIM/'test_8192_kmeans.npy')
    parser.add_argument('--interval', type=float, choices=(.1, .5), default=.1)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    activate_runtime(args.version, args.output/'runtime')
    build_table(args.output, args.version, args.vocabulary, args.interval, args.workers)
