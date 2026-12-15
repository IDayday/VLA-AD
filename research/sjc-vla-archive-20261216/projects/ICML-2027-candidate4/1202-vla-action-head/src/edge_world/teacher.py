"""Export both released single-frame World4Scorer choices from causal NAVSIM TRAIN inputs."""
import argparse
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np

TASK = Path(__file__).resolve().parents[2]
SRC = TASK / "src"
ROOT = TASK / "runtime/edge-world-teacher"
UPSTREAM = ROOT / "upstream-7814310e"
sys.path.insert(0, str(SRC))
from public_planner_teacher import BACKBONE, BACKBONE_SHA, TEAM_DRIVOR, WEIGHTS, WFIELDS, observed_inputs

KEYS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
        "time_to_collision_within_bound", "ego_progress", "comfort")
TRAIN = TASK / "runtime/qwen_native_tiles_full_plan/TRAIN"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def initialise(device):
    os.environ.update(NAVSIM_DEVKIT_ROOT=str(UPSTREAM), NAVSIM_EXP_ROOT=str(ROOT),
                      NUPLAN_MAPS_ROOT="/mnt/data/navsim/maps", NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
                      OPENSCENE_DATA_ROOT="/mnt/data/navsim", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("TMPDIR", "TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR", "NUMBA_CACHE_DIR"):
        cache = ROOT / "cache" / key.lower()
        cache.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(cache)
    sys.path[:0] = [str(UPSTREAM), str(TEAM_DRIVOR / "nuplan-devkit"), "/mnt/workspace/Alpamayo/1121-first-baselines/work/navsim/deps",
                    "/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/deps"]
    import torch
    from omegaconf import OmegaConf
    from navsim.agents.drivoR.drivor_agent import DrivoRAgent
    from navsim.common.dataclasses import AgentInput
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    source = json.loads((ROOT / "source.json").read_bytes())
    weight = ROOT / "w4s_navsim_ep23.ckpt"
    if not Path(inspect.getfile(DrivoRAgent)).is_relative_to(UPSTREAM) or sha(weight) != source["weight_sha"] or sha(BACKBONE) != BACKBONE_SHA:
        raise ValueError("World4Scorer code or model identity mismatch")
    if torch.serialization.get_unsafe_globals_in_checkpoint(weight):
        raise ValueError("Released weight could not be loaded as weights only")
    cfg = OmegaConf.load(UPSTREAM / "navsim/planning/script/config/common/agent/drivoR.yaml").config
    cfg.image_backbone.model_weights = str(BACKBONE)
    cfg.image_backbone.focus_front_cam = False
    cfg.update(dict(refiner_ls_values=0., one_token_per_traj=True, proposal_num=64, refiner_num_heads=1,
                    tf_d_model=256, tf_d_ffn=1024, area_pred=False, agent_pred=False, ref_num=4,
                    long_trajectory_additional_poses=2))
    cfg.update(dict(zip(WFIELDS, WEIGHTS["v1"], strict=True)))
    agent = DrivoRAgent(config=cfg, lr_args={}, checkpoint_path=str(weight), progress_bar=False)
    agent.initialize()
    return agent.eval().to(device), AgentInput, AgentLightningModule(agent=agent, for_viz=False).eval()


@lru_cache(maxsize=2)
def frames(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def assemble(rows, model, type_):
    agent = model
    builders = agent.get_feature_builders()
    all_features = []
    for row in rows:
        inp, _, _ = observed_inputs(row, agent.get_sensor_config(), type_, frames=frames(row["raw_path"]), image_hashes=False)
        features = {}
        for builder in builders:
            features.update(builder.compute_features(inp))
        if set(features) != {"image", "ego_status"} and "image" not in features:
            raise ValueError("Missing native camera input")
        if features["image"].shape[:2] != (4, 3) or features["ego_status"].shape != (4, 11):
            raise ValueError("Unexpected public teacher observation shape")
        all_features.append(features)
    import torch
    return {k: torch.stack([v[k] for v in all_features]) for k in all_features[0]}


def rank(logits, weights):
    s = [t.sigmoid() for t in logits.unbind(-1)]
    a, b, c, d, e, f = weights
    return a * s[0].log() + b * s[1].log() + c * s[2].log() + (d * s[3] + e * s[4] + f * s[5]).log()


def forward(rows, loaded, device, verify):
    import torch
    agent, type_, wrapper = loaded
    t0 = monotonic()
    sensors = assemble(rows, agent, type_)
    sensors = {k: v.to(device) for k, v in sensors.items()}
    t1 = monotonic()
    with torch.inference_mode():
        result = agent.forward(sensors)
        proposals = result["proposals"]
        logits = torch.stack([result["pred_logit"][k] for k in KEYS], -1)
        if proposals.shape[:2] != (len(rows), 64) or proposals.shape[-1] != 3 or proposals.shape[2] < 8 or logits.shape != (len(rows), 64, 6):
            raise ValueError("Invalid teacher proposals or six required logits")
        choices = []
        idx = torch.arange(len(rows), device=device)
        for version in ("v1", "v2"):
            score = rank(logits, WEIGHTS[version])
            ids = score.argmax(-1)
            if version == "v1" and (not torch.equal(ids, result["pdm_score"].argmax(-1)) or
                                     not torch.equal(proposals[idx, ids], result["trajectory"])):
                raise ValueError("Public v1 action choice was not reproduced")
            if verify:
                agent._config.update(dict(zip(WFIELDS, WEIGHTS[version], strict=True)))
                reference = wrapper.predict_step((sensors, {}, [r["token"] for r in rows]), 0)
                official = np.stack([reference[r["token"]]["trajectory"].poses for r in rows])
                chosen = proposals[idx, ids, :8].cpu().numpy()
                if not np.array_equal(official, chosen):
                    raise ValueError(f"Native {version} predict_step differs from selected proposal")
                agent._config.update(dict(zip(WFIELDS, WEIGHTS["v1"], strict=True)))
            choices.append(ids.to(torch.int16).cpu().numpy())
        output = {"proposals": proposals[:, :, :8].float().cpu().numpy(), "logits": logits.float().cpu().numpy(),
                  "selected": np.stack(choices, axis=1), "tokens": np.asarray([r["token"] for r in rows])}
    if not np.isfinite(output["proposals"]).all() or not np.isfinite(output["logits"]).all():
        raise ValueError("Nonfinite public teacher predictions")
    return output, {"prepare": t1 - t0, "forward": monotonic() - t1}


def source_rows(tokens):
    target = set(tokens)
    found = {}
    for p in sorted(TRAIN.glob("chunk*.json")):
        for row in json.loads(p.read_bytes()):
            if row["token"] in target:
                if row["token"] in found:
                    raise ValueError("Duplicate TRAIN input")
                found[row["token"]] = row
    if set(found) != target or len(target) != len(tokens):
        raise ValueError("Public teacher assets require unique TRAIN-only coordinates")
    return [found[t] for t in tokens]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--batch", type=int, default=1)
    a = p.parse_args()
    import torch
    model = initialise(a.device)
    tokens = json.loads((TASK / "runtime/edge-priority-panel/fit.json").read_bytes())[:4]
    rows = source_rows(tokens)
    out = ROOT / f"smoke-{a.device}-b{a.batch}"
    out.mkdir(exist_ok=True)
    results, times = [], []
    for k in range(0, len(rows), a.batch):
        item, dt = forward(rows[k:k + a.batch], model, a.device, verify=True)
        results.append(item)
        times.append(dt)
    merged = {key: np.concatenate([r[key] for r in results]) for key in results[0]}
    np.savez(out / "teacher.npz", **merged)
    record = {"status": "TRUE_FIT_NATIVE_TEACHER_PARITY", "batch": a.batch, "tokens": tokens,
              "device": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu", "times": times,
              "actual_array_sha256": sha(out / "teacher.npz"), "source_sha256": sha(Path(__file__)),
              "both_official_predict_step_equal": True, "selected_v1_v2": merged["selected"].tolist()}
    (out / "complete.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    main()
