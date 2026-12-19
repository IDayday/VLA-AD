"""Build the official training prior in bounded memory, one log at a time."""
import os
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scripts.training import build_mgmp_prior as fit
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
    convert_absolute_to_relative_se2_array,
)
from nuplan.common.actor_state.state_representation import StateSE2
from pyquaternion import Quaternion

root = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "navsim_logs/trainval"
dest = Path(os.environ["MANEUVERFLOW_MGMP_PRIOR_DIR"])
selection, val = fit.navtrain_scene_filters()


def read_one(log):
    scene_filter = replace(selection, log_names=[log])
    loader = SceneLoader(
        data_path=root,
        sensor_blobs_path=None,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    current = scene_filter.num_history_frames - 1
    records = {}
    for k, frames in loader.scene_frames_dicts.items():
        x = np.array(
            [
                [
                    *f["ego2global_translation"][:2],
                    Quaternion(*f["ego2global_rotation"]).yaw_pitch_roll[0],
                ]
                for f in frames[current : current + 9]
            ],
            dtype=np.float64,
        )
        records[k] = convert_absolute_to_relative_se2_array(
            StateSE2(*x[0]), x[1:]
        ).astype("f")
    return records


if __name__ == "__main__":
    names = selection.log_names
    assert not set(names) & set(val.log_names)
    assert all((root / (l + ".pkl")).is_file() for l in names)
    rows = {}
    with ProcessPoolExecutor(6, mp_context=get_context("fork")) as pool:
        for j, r in enumerate(pool.map(read_one, names), 1):
            if rows.keys() & r.keys():
                raise ValueError("overlapping train logs")
            rows.update(r)
            if j % 100 == 0:
                print("loaded", j, len(names), len(rows), flush=True)
    keys = sorted(rows)
    population = fit.population_metadata(keys)
    v = np.stack([rows[k] for k in keys])
    prior = fit.fit_maneuver_gmp_prior(v)
    meta = fit.build_mgmp_metadata(
        trajectories=v,
        component_counts=prior["component_counts"],
        training_population=population,
    )
    fit.save_maneuver_gmp_prior(dest, prior, metadata=meta, overwrite=False)
    print("Completed", population["num_scenes"], prior["component_counts"].tolist())
