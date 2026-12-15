"""Lock SMART formal recording, seed, action and control choices before outcomes exist."""

import argparse
import hashlib
import json
from pathlib import Path

from official import ROOT, sha256


CODE = (
    "src/smart/formal.py", "src/smart/formal_pool.py", "src/smart/rollout.py", "src/smart/official.py",
    "src/smart/token_bounds.py", "src/smart/run.sh", "src/engine_nuplan.py",
    "env/upstream/interactive-closed-loop/script/config/common/model/smart_model_simulation.yaml",
    "env/smart-inputs/nuplan-smart.ckpt", "env/upstream/SMART/smart/tokens/cluster_frame_5_2048.pkl",
    "env/upstream/SMART/smart/tokens/map_traj_token5.pkl",
)


def freeze(path, dataset):
    raw = json.loads(dataset.read_bytes())
    cases = raw["scenarios"]
    recordings = sorted({c["recording"] for c in cases})
    if len(cases) != 12 or len(recordings) != len(cases):
        raise ValueError("Formal input requires 12 distinct recordings")
    phase = {"dataset": str(dataset.relative_to(ROOT)), "dataset_sha256": sha256(dataset),
             "recordings": recordings, "input_density_strata": raw["strata"],
             "draws": [20261201, 20261202], "horizons_s": [1.0, 4.0],
             "action_order": ["nuplan_idm_initial", "nuplan_simple", "nuplan_log_future"],
             "deployable_actions": ["nuplan_idm_initial", "nuplan_simple"],
             "privileged_comparator": "nuplan_log_future",
             "strategy_order": ["consumed", "early", "first", "key", "circle", "aabb", "token"],
             "primary": "same learned-traffic vehicle contact endpoint by recording, draw and horizon; compare true forward calls and measured seconds to effective-key reuse",
             "secondary": "qualification (no vehicle contact, official route drivable and >=0.20 progress); alternative qualification vs fixed IDM",
             "seeding": "common only within recording and draw; per-refresh torch seed derived from scene token, draw ID and block; no cache survives an independent draw",
             "windows": "fixed plans from the 4s anchor; time each simulation window independently; optional simultaneous reporting can reuse the observed 1s prefix of 4s instead",
             "terminal_scope": "only after an effective-key miss on remaining 1–5 active ticks; earlier occupied state keeps its generated NPC positions for subsequent re-tokenization",
             "hardware": {"ranks": 16, "gpu_per_rank": 1, "model_device": "PPU with deterministic Torch",
                          "neighbor_search_device": "CPU", "queue_cpus": 64, "queue_memory_gib": 112},
             "sizing": {"recording_draw_units": 24, "actual_rollout_arms_upper_bound": 1008,
                        "one_token_calls_upper_bound": 5040,
                        "independent_consumed_control_calls_upper_bound": 720,
                        "shared_long_window_only_consumed_calls_upper_bound": 576},
             "stopping": "contact certified from observed prefix or supported full terminal envelope; no speculative pruning, no imputation for a missing native trajectory",
             "stats": {"unit": "complete recording", "bootstrap_resamples": 4000, "seed": 20261201,
                       "require_metrics_for_every_emitted_action": True,
                       "no_rare_event_probability_claim_from_two_draws": True},
             "source_sha256": {name: sha256(ROOT / name) for name in CODE}}
    if path.exists() and json.loads(path.read_bytes()) != phase:
        raise ValueError("Existing formal lock differs")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(phase, indent=2, sort_keys=True) + "\n")
    print(f"{len(cases)} recordings, {len(cases) * len(phase['draws'])} formal units, {sha256(path)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=ROOT / "inputs/engine-incremental-density12-sealed.json")
    cli.add_argument("--output", type=Path, default=ROOT / "env/smart-inputs/formal-density12-protocol.json")
    args = cli.parse_args()
    freeze(args.output.resolve(), args.dataset.resolve())
