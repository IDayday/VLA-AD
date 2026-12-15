"""Run the released World4Scorer K64 model on public four-slot NAVSIM observations."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from credit_inertia import TASK, identity, publish, read
from credit_inertia_agentinput_export import load_arrays, pack
from credit_inertia_formal_data import frame_window, population
from tracking_geometry import DEPS, activate_runtime


ROOT = TASK / "cache/world4scorer-public"
EVIDENCE = TASK / "evidence/world4scorer-public"
UPSTREAM = ROOT / "official-src"
COMMIT = "7814310e0bd65c6e21f06b81eedfec2ac9a06aa9"
CHECKPOINT = ROOT / "weights/w4s_navsim_ep23.ckpt"
CHECKPOINT_SHA = "22604f83dda8a2bd2dd05356fca8457f0c7dc78439f47db396e5c85d74971a44"
DINO = Path("/mnt/yehr_workspace/DrivoR/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors")
DINO_SHA = "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d"
DEPENDENCIES = TASK / "cache/chainflow-85k/deps"
CAMERAS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
SCORE_KEYS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
              "time_to_collision_within_bound", "ego_progress", "comfort")
WEIGHTS = (10, 13, 6, 14, 15, 2.1)
BATCH = 32
ORDER = ROOT / "navtest-membership.json"
AGENT = UPSTREAM / "navsim/planning/script/config/common/agent/drivoR.yaml"
FILTER = UPSTREAM / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
DATALOADER = UPSTREAM / "navsim/planning/script/config/pdm_scoring/ddp.yaml"
FIXTURE_SIZE = 4


def assets():
    source = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if (source, identity(CHECKPOINT), identity(DINO)) != (COMMIT, CHECKPOINT_SHA, DINO_SHA):
        raise ValueError("The local model or DINO weights differ from the author's release")
    return {"status": "PASS", "source_commit": COMMIT,
            "navsim_checkpoint": {"sha256": CHECKPOINT_SHA, "bytes": CHECKPOINT.stat().st_size,
                                  "source": "https://huggingface.co/pei2333/World4Scorer/resolve/main/weights/w4s_navsim_ep23.ckpt",
                                  "route": "net-run senior", "path": str(CHECKPOINT)},
            "dino": {"sha256": DINO_SHA, "bytes": DINO.stat().st_size, "path": str(DINO), "reuse": True},
            "selection_weights": list(WEIGHTS), "official_batch_size": BATCH,
            "author_epdms_context": "91.4 base and 93.0 online, published estimates",
            "cameras": list(CAMERAS), "learned_parameters": 35_520_926,
            "uses_only_current_slot": True, "historical_front_only_equivalence": False}


def runtime(stock=False):
    root = ROOT / "runtime"
    root.mkdir(exist_ok=True)
    if stock:
        sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "nuplan-devkit"), str(DEPS / "navsim/deps"),
                       str(DEPS / "hugsim/runtime/deps")]
        os.environ.update(NAVSIM_DEVKIT_ROOT=str(UPSTREAM), NUPLAN_MAPS_ROOT="/mnt/data/navsim/maps",
                          NUPLAN_MAP_VERSION="nuplan-maps-v1.0", OPENSCENE_DATA_ROOT="/mnt/data/navsim")
    else:
        activate_runtime("v2.2", root)
        import navsim.agents

        navsim.agents.__path__.insert(0, str(UPSTREAM / "navsim/agents"))
    sys.path.insert(0, str(DEPENDENCIES))
    os.environ.update(HF_HOME=str(root), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      NAVSIM_EXP_ROOT=str(root), TOKENIZERS_PARALLELISM="false")


def author_order():
    from hydra.utils import instantiate
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import SensorConfig
    from omegaconf import OmegaConf

    test = population("TEST")
    root, sensor = Path(test[0]["raw_path"]).parent, Path(test[0]["sensor_root"])
    if not all(Path(row["raw_path"]).parent == root and Path(row["sensor_root"]) == sensor for row in test):
        raise ValueError("The common official test membership spans different roots")
    loader = SceneLoader(data_path=root, sensor_blobs_path=sensor,
                         scene_filter=instantiate(OmegaConf.load(FILTER)),
                         sensor_config=SensorConfig.build_no_sensors())
    tokens = loader.tokens
    if len(tokens) != 12146 or set(tokens) != {r["token"] for r in test}:
        raise ValueError("World4Scorer's release split is not exactly the official 12,146 target requests")
    # The smoke and DLC gate cover complete author batches in the stable dataset iteration order.
    batches = [tokens[i:i + BATCH] for i in range(0, len(tokens), BATCH)]
    head = next(j for j, batch in enumerate(batches[:-1]) if len(batch) == BATCH)
    gate = [head, len(batches) // 4, len(batches) // 2, len(batches) * 3 // 4]
    publish(ORDER, {"status": "PASS", "source_commit": COMMIT, "tokens": tokens, "batch": BATCH,
                    "author_filter_sha256": identity(FILTER), "ddp_config_sha256": identity(DATALOADER),
                    "gate_batches": gate, "fixture_tokens": batches[head][:FIXTURE_SIZE]})


def configuration():
    from omegaconf import OmegaConf

    config = OmegaConf.load(AGENT).config
    for key, value in {"tf_d_model": 256, "tf_d_ffn": 1024, "proposal_num": 64, "refiner_ls_values": 0.0,
                       "one_token_per_traj": True, "refiner_num_heads": 1, "area_pred": False,
                       "agent_pred": False, "ref_num": 4, "long_trajectory_additional_poses": 2}.items():
        OmegaConf.update(config, key, value)
    config.image_backbone.focus_front_cam = False
    config.image_backbone.model_weights = str(DINO)
    for key, weight in zip(("noc", "dac", "ddc", "ttc", "ep", "comfort"), WEIGHTS, strict=True):
        OmegaConf.update(config, key, weight)
    if config.full_history_status or tuple(name for name in CAMERAS if list(config[name]) == [3]) != CAMERAS or config.lidar_pc:
        raise ValueError("Model selection depends on a different sensor protocol")
    return config


class Publisher:
    def __init__(self, device, stock=False):
        import timm
        import torch
        from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
        from navsim.agents.drivoR.drivor_model import DrivoRModel

        if timm.__version__ != "1.0.15":
            raise ValueError(f"Require the author timm 1.0.15, got {timm.__version__}")
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.config = configuration()
        if stock:
            from navsim.agents.drivoR.drivor_agent import DrivoRAgent

            self.agent = DrivoRAgent(self.config, {}, checkpoint_path=str(CHECKPOINT), progress_bar=False)
            self.agent.initialize()
            self.builder, = self.agent.get_feature_builders()
        else:
            self.agent = DrivoRModel(self.config)
            state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
            prefix = "agent._drivor_model."
            if not all(key.startswith(prefix) for key in state):
                raise ValueError("Expected the original checkpoint's complete model namespace")
            self.agent.load_state_dict({key.removeprefix(prefix): value for key, value in state.items()}, strict=True)
            self.builder = DrivoRFeatureBuilder(self.config)
        if sum(p.numel() for p in self.agent.parameters()) != 35_520_926:
            raise ValueError("The release checkpoint must use the 35,520,926 parameter World4Scorer model")
        self.agent.eval().to(device)
        self.device = device

    def feature(self, view):
        return self.builder.compute_features(view)

    def predict(self, features):
        import torch

        batch = {key: torch.stack([row[key] for row in features]).to(self.device) for key in features[0]}
        with torch.inference_mode():
            out = self.agent.forward(batch)
            base = out["pdm_score"]
            choice = torch.argmax(base, dim=1)
            menu = out["proposals"]
            values = torch.stack([out["pred_logit"][key] for key in SCORE_KEYS], dim=-1)
            score = (10 * values[..., 0].sigmoid().log() + 13 * values[..., 1].sigmoid().log() +
                     6 * values[..., 2].sigmoid().log() + (14 * values[..., 3].sigmoid() +
                         15 * values[..., 4].sigmoid() + 2.1 * values[..., 5].sigmoid()).log())
            if not torch.equal(out["trajectory"], menu[torch.arange(len(menu), device=menu.device), choice]) or not torch.equal(score, base):
                raise ValueError("The official proposals, selected log score and chosen path are not aligned")
        return (menu.cpu().numpy(), base.cpu().numpy(), values.cpu().numpy(), choice.cpu().numpy())


def request(row, stock=False):
    from navsim.common.dataclasses import AgentInput, Cameras, SensorConfig

    _, frames = frame_window(row)
    root = Path(row["sensor_root"])
    sensor = SensorConfig.build_no_sensors()
    for name in CAMERAS:
        slots = [3] if stock else range(4)
        available = []
        for slot in slots:
            path = (frames[slot]["cams"].get(name.upper()) or {}).get("data_path")
            if path and (root / path).is_file():
                available.append(slot)
        setattr(sensor, name, available)
    padded = [{**raw, "cams": {**{key.upper(): {} for key in Cameras.__dataclass_fields__}, **raw["cams"]}}
              for raw in frames]
    obs = AgentInput.from_scene_dict_list(padded, root, 4, sensor)
    for group in obs.cameras:
        for name in CAMERAS:
            camera = getattr(group, name)
            if hasattr(camera, "camera_path"):
                camera.camera_path = None
    return obs


def history_view(obs, slot):
    """Create an observation of the earlier slot using only fields already in this AgentInput."""
    if len(obs.ego_statuses) != 4 or len(obs.cameras) != 4:
        raise ValueError("World4Scorer history experiments require four standard observation slots")
    if any(getattr(obs.cameras[slot], name).image is None for name in CAMERAS):
        return None
    if slot == 3:
        return obs
    from navsim.common.dataclasses import AgentInput

    local = replace(obs.ego_statuses[slot], ego_pose=np.zeros(3, dtype=np.float32))
    return AgentInput([local], [obs.cameras[slot]], [obs.lidars[slot]])


def features(rows, model):
    from credit_inertia_agentinput import states

    prepared = [[] for _ in range(4)]
    local, support = [], []
    for row in rows:
        obs = request(row)
        local.append(states(obs))
        validity = []
        for slot in range(4):
            allowed = history_view(obs, slot)
            validity.append(allowed is not None)
            prepared[slot].append(model.feature(allowed) if allowed is not None else None)
        if not validity[-1]:
            raise ValueError(f"World4Scorer requires all four current cameras for {row['token']}")
        support.append(validity)
    # With an absent earlier sensor, use a neutral filler only to preserve the released batch shape.
    # That slot's output is zeroed and never becomes available to the history policy.
    for slot in range(3):
        for j, item in enumerate(prepared[slot]):
            if item is not None:
                item["ego_status"] = item["ego_status"][-1:]
            else:
                prepared[slot][j] = {**prepared[3][j], "ego_status": prepared[3][j]["ego_status"][-1:]}
    return prepared, np.stack(local), np.asarray(support)


def replay(rows, model):
    batches, local, available = features(rows, model)
    proposals, base, logits, choices = [], [], [], []
    for i, batch in enumerate(batches):
        menu, points, sub, idx = model.predict(batch)
        mask = available[:, i]
        menu[~mask], points[~mask], sub[~mask], idx[~mask] = 0, 0, 0, -1
        proposals.append(menu); base.append(points); logits.append(sub); choices.append(idx)
    return {"token": np.asarray([r["token"] for r in rows]), "local": local, "available": available,
            "proposals": np.stack(proposals, axis=1), "base": np.stack(base, axis=1),
            "logits": np.stack(logits, axis=1), "chosen": np.stack(choices, axis=1)}


def fixture_stock(rows):
    import torch
    from navsim.planning.script.run_pool_dump import PoolDumpModule

    model = Publisher("cuda:0", stock=True)
    assert torch.get_default_dtype() == torch.float32
    f = [model.feature(request(row, stock=True)) for row in rows]
    batch = {key: torch.stack([record[key] for record in f]).to("cuda:0") for key in f[0]}
    module = PoolDumpModule(agent=model.agent)
    tokens = [r["token"] for r in rows]
    result = module.predict_step((batch, {}, tokens), 0)
    pack(ROOT / "fixture-stock.npz", token=np.array(tokens),
         **{key: np.stack([result[t][key] for t in tokens])
            for key in ("proposals", "pdm_score", "subscores", "chosen_idx", "trajectory")})


def batches(scope):
    evidence = read(ORDER)
    p = evidence["tokens"]
    if evidence["batch"] != BATCH or len(p) != 12146 or len(set(p)) != len(p):
        raise ValueError("Unexpected frozen source order")
    if scope == "fixture":
        return [evidence["fixture_tokens"]]
    groups = [p[j:j + BATCH] for j in range(0, len(p), BATCH)]
    if scope == "gate":
        return [groups[j] for j in evidence["gate_batches"]]
    return groups


def infer(scope, world, rank):
    group = batches(scope)
    index = {r["token"]: r for r in population("TEST")}
    if scope == "gate":
        assignment = [rank % len(group)]
    else:
        assignment = np.array_split(np.arange(len(group)), world)[rank].tolist()
    folder = ROOT / scope
    folder.mkdir(exist_ok=True)
    receipt = folder / f"rank-{rank:02d}.json"
    target = folder / f"rank-{rank:02d}.npz"
    contract = {"scope": scope, "rank": rank, "world": world, "batches": assignment,
                "artifact_sha256": identity(EVIDENCE / "assets.json"), "order_sha256": identity(ORDER),
                "code_sha256": identity(Path(__file__))}
    if receipt.is_file():
        if read(receipt) != {"status": "PASS", "contract": contract, "sha256": identity(target)}:
            raise ValueError("Already frozen World4Scorer inference has a different input")
        return
    model = Publisher("cuda:0")
    records = []
    for j in assignment:
        records.append(replay([index[token] for token in group[j]], model))
    fields = {key: np.concatenate([item[key] for item in records]) for key in records[0]}
    pack(target, **fields)
    publish(receipt, {"status": "PASS", "contract": contract, "sha256": identity(target)})


def merge(scope, world):
    folder = ROOT / scope
    expected = batches(scope)
    panels = []
    for rank in range(world):
        p = folder / f"rank-{rank:02d}.npz"
        if read(p.with_suffix(".json"))["sha256"] != identity(p):
            raise ValueError(f"Changed rank output {rank}")
        panel = load_arrays(p)
        if scope == "gate" and rank >= len(expected):
            for key in panel:
                np.testing.assert_array_equal(panel[key], panels[rank % len(expected)][key])
        else:
            panels.append(panel)
    arrays = {key: np.concatenate([part[key] for part in panels]) for key in panels[0]}
    if arrays["token"].tolist() != [token for group in expected for token in group]:
        raise ValueError("World4Scorer actual requests do not match the registered author order")
    dest = folder / "requests.npz"
    pack(dest, **arrays)
    if scope == "fixture":
        orig = load_arrays(ROOT / "fixture-stock.npz")
        for key, author in (("proposals", "proposals"), ("base", "pdm_score"), ("logits", "subscores"),
                            ("chosen", "chosen_idx")):
            np.testing.assert_array_equal(arrays[key][:, 3], orig[author])
        np.testing.assert_array_equal(arrays["proposals"][np.arange(len(arrays["token"])), 3, arrays["chosen"][:, 3]],
                                      orig["trajectory"])
    publish(folder / "PASS.json", {"status": "PASS", "rows": len(arrays["token"]), "world": world,
            "data_sha256": identity(dest), "scope": scope, "official_current_forward_exact_fixture": scope == "fixture",
            "available_by_slot": arrays["available"].sum(axis=0).tolist(), "menu": 64, "command_interval": .5,
            "replica_count": world // len(expected) if scope == "gate" else 1})
    print(f"World4Scorer {scope}: {len(arrays['token'])} independent four-slot requests", flush=True)


def launch(args):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(set(devices)) != args.world or len(devices) != args.world:
        raise ValueError("Different number of visible GPU devices")
    dest = ROOT / args.scope
    dest.mkdir(exist_ok=True)
    children = []
    for rank, device in enumerate(devices):
        with (dest / f"rank-{rank:02d}.log").open("a") as log:
            cmd = [sys.executable, "-B", str(Path(__file__)), "infer", "--scope", args.scope,
                   "--world", str(args.world), "--rank", str(rank)]
            children.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                             stdout=log, stderr=subprocess.STDOUT))
    errors = [p.wait() for p in children]
    if any(errors):
        raise RuntimeError(f"World4Scorer ranks failed {errors}")
    merge(args.scope, args.world)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("order", "stock-fixture", "infer"))
    parser.add_argument("--scope", choices=("fixture", "gate", "full"), default="fixture")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.world != (1 if args.scope == "fixture" else 16):
        parser.error("Expect one DSW GPU on the fixture, 16 on the recorded panels")
    if args.phase == "infer":
        if args.rank is None:
            launch(args)
        else:
            runtime()
            infer(args.scope, args.world, args.rank)
    else:
        runtime(stock=True)
        if args.phase == "order":
            publish(EVIDENCE / "assets.json", assets())
            author_order()
        else:
            index = {r["token"]: r for r in population("TEST")}
            fixture_stock([index[token] for token in batches("fixture")[0]])
