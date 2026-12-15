"""Verify geometry and history alignment with synthetic cases and score-free real cases."""

import argparse
from pathlib import Path
import pickle

import numpy as np

from risk_geometry import (
    CANDIDATES, DATA, FEATURE_NAMES, OUTPUT, SceneGeometry, _index, _save_json,
    prepare_scene, risk_features, scene_from_log,
)

REAL_CASES = (
    "e92f91c385185b7d", "522f5aea5c435602", "9d2b55c057b45d1d", "4de1e9f673975330",
)


class HistoryOnly(list):
    """Raise if geometry attempts to read any frame after the bound decision."""

    def __init__(self, frames, decision_index):
        super().__init__(frames)
        self.decision_index = decision_index

    def __getitem__(self, index):
        if not isinstance(index, slice) or index.stop > self.decision_index + 1:
            raise AssertionError("Attempted to read outside the decision-time history")
        return super().__getitem__(index)


def synthetic_check():
    path = np.zeros((2, 8, 3), dtype=np.float64)
    path[:, :, 0] = np.arange(1, 9)
    path[1, :, 1] = np.minimum(np.arange(1, 9), 4)
    static_object = np.array([[10., 0., 0., 1., 0.5, 0., 0., 0., 1., 0.]])
    scene = SceneGeometry("synthetic", 0, "", np.zeros(2), 0., np.array([2., 0.]), static_object)
    values = risk_features(path, scene, map_root=None)
    hit, clear = [dict(zip(FEATURE_NAMES, row.tolist(), strict=True)) for row in values]
    assert hit["actor_margin_min_m"] < 0 < clear["actor_margin_min_m"]
    assert hit["actor_first_overlap_s"] == 2.5
    assert np.isclose(hit["actor_swept_first_contact_s"], 2.4755)
    assert hit["actor_static_margin_min_m"] == hit["actor_margin_min_m"]
    assert clear["actor_swept_first_contact_s"] == 6
    assert np.all(values[:, 14] == 0)
    assert np.all(np.isfinite(values))
    return {"straight": hit, "side": clear}


def velocity_check():
    frames = []
    for index, (t, ego_xy, yaw) in enumerate((
        (-1.0, (0., 0.), 0.), (-0.5, (0.5, 1.), np.pi / 4), (0., (1.5, 4.), np.pi / 2),
    )):
        cosine, sine = np.cos(yaw), np.sin(yaw)
        world_to_ego = np.array([[cosine, -sine], [sine, cosine]])
        boxes = np.zeros((2, 7))
        # The first box moves in world coordinates, the second one is parked.
        world_centers = np.array([[7 + 2 * t, 5 + t], [3., 8.]])
        boxes[:, :2] = (world_centers - ego_xy) @ world_to_ego
        boxes[:, 3:6] = 1
        boxes[:, 6] = -yaw
        frames.append({
            "token": str(index), "log_name": "synthetic", "timestamp": int((t + 10) * 1e6),
            "ego2global_rotation": [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
            "ego2global_translation": ego_xy, "ego_dynamic_state": [0, 0], "map_location": "",
            "anns": {"gt_boxes": boxes, "track_tokens": ["moving", "parked"],
                     "gt_names": ["vehicle", "vehicle"]},
        })
    scene = prepare_scene(frames, current_token="2")
    expected = np.array([[1., -2.], [0., 0.]])
    np.testing.assert_allclose(scene.actors[:, 5:7], expected, atol=1e-12)
    assert (scene.actors[:, 8] == 1).all()
    return {"expected_current_frame_xy_mps": expected.tolist(),
            "reconstructed_xy_mps": scene.actors[:, 5:7].tolist()}


def real_checks():
    queries = _index(DATA)
    cases = []
    for token in REAL_CASES:
        split, raw_path, frame_index, _ = queries[token]
        with Path(raw_path).open("rb") as stream:
            frames = pickle.load(stream)
        history = frames[frame_index - 3:frame_index + 1]
        descriptions = []
        for frame in history:
            # These mappings model the approved data: omit even the current recorded velocity.
            keep = ("token", "timestamp", "log_name", "ego2global_translation",
                    "ego2global_rotation", "ego_dynamic_state", "map_location")
            copied = {k: frame[k] for k in keep}
            copied["anns"] = {k: frame["anns"][k] for k in ("gt_boxes", "gt_names", "track_tokens")}
            descriptions.append(copied)
        bounded = HistoryOnly([*descriptions, None], 3)
        scene = scene_from_log(bounded, 3, token)
        unfiltered = scene_from_log(HistoryOnly(frames, frame_index), frame_index, token)
        assert np.array_equal(scene.actors, unfiltered.actors)
        current = history[-1]
        rot = np.asarray(current["ego2global"])[:2, :2]
        yaw_matrix = float(np.arctan2(rot[1, 0], rot[0, 0]))
        assert abs(np.sin(yaw_matrix - scene.origin_yaw)) < 1e-5
        selected_plan = None
        for shard in sorted((CANDIDATES / split).glob("*.npz")):
            with np.load(shard, allow_pickle=False) as archive:
                rows = np.flatnonzero(archive["token"] == token.encode())
                if len(rows):
                    selected_plan = archive["trajectory"][rows[0]]
                    break
        assert selected_plan is not None
        values = risk_features(selected_plan, scene)
        assert values.shape == (2, 3, len(FEATURE_NAMES))
        assert np.all(np.isfinite(values)) and np.all(values[..., 14] == 1)
        center_hold = risk_features(np.zeros((8, 3)), scene)
        assert center_hold[20] > 0
        annotations = history[-1]["anns"]
        speeds = np.linalg.norm(scene.actors[:, 5:7], axis=1)
        moving_known = (scene.actors[:, 7:9] == 1).all(axis=1) & (speeds > 0.5)
        nearby = np.flatnonzero(moving_known)
        order = np.argsort(np.linalg.norm(scene.actors[nearby, :2], axis=1))
        samples = scene.actors[nearby[order[:3]], :7]
        categories, counts = np.unique(annotations["gt_names"], return_counts=True)
        cases.append({
            "token": token, "split": split, "frame_index": frame_index,
            "map": scene.location, "history_timestamps_us": [f["timestamp"] for f in history],
            "origin_utm_m": scene.origin_xy.tolist(), "yaw_rad": scene.origin_yaw,
            "raw_rotation_matrix_yaw_rad": yaw_matrix, "ego_velocity_current_xy_mps": scene.ego_velocity_xy.tolist(),
            "classes": dict(zip(categories.tolist(), counts.tolist(), strict=True)),
            "nearby_moving_actors_xy_yaw_half_length_width_vx_vy": samples.tolist(),
            "map_hold_center_margin_m": float(center_hold[20]),
            "candidate_min_actor_margins_m": values[..., 0].tolist(),
            "candidate_min_corner_margins_m": values[..., 15].tolist(),
        })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "verification.json")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _save_json(args.output, {"synthetic": synthetic_check(), "velocity": velocity_check(),
                             "real": real_checks()})


if __name__ == "__main__":
    main()
