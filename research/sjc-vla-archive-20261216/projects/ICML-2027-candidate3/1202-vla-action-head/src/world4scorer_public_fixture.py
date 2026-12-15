"""Verify historical emissions with the author's independently loaded single-tick requests."""

from pathlib import Path

import numpy as np

from credit_inertia import identity, publish
from credit_inertia_agentinput_export import load_arrays
from credit_inertia_formal_data import frame_window, population
from world4scorer_public import CAMERAS, EVIDENCE, ROOT, Publisher, runtime


def verify():
    runtime(stock=True)
    from navsim.common.dataclasses import AgentInput, SensorConfig

    path = ROOT / "fixture/requests.npz"
    frozen = load_arrays(path)
    model = Publisher("cuda:0", stock=True)
    lookup = {r["token"]: r for r in population("TEST")}
    rows = [lookup[token] for token in frozen["token"]]
    raw = [frame_window(row)[1] for row in rows]
    config = SensorConfig.build_no_sensors()
    for cam in CAMERAS:
        setattr(config, cam, [0])
    examined = 0
    for slot in range(4):
        if not frozen["available"][:, slot].all():
            raise ValueError("Expected all four sensors in every genuine smoke-tick")
        originals = [AgentInput.from_scene_dict_list([frames[slot]], Path(row["sensor_root"]), 1, config)
                     for row, frames in zip(rows, raw, strict=True)]
        recovered = model.predict([model.feature(obs) for obs in originals])
        for key, value in zip(("proposals", "base", "logits", "chosen"), recovered, strict=True):
            np.testing.assert_array_equal(frozen[key][:, slot], value)
        examined += len(originals)
    publish(EVIDENCE / "independent-slot-fixture.json", {"status": "PASS", "checked_slots": examined,
            "raw_decision_audit_only": True, "world": 1, "requests": len(rows), "source_sha256": identity(path),
            "same_four_views_and_current_ego_only": True, "exact_candidate_and_logits_parity": True})
    print(f"World4Scorer independently reloaded {examined} emissions with exact released-candidate parity", flush=True)


if __name__ == "__main__":
    verify()
