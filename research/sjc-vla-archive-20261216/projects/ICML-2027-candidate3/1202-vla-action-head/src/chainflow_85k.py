"""Run the public ChainFlow-VLA 85k checkpoint on frozen local panels."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha1, sha256
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic


TASK = Path(__file__).resolve().parents[1]
CACHE = TASK / "cache/chainflow-85k"
SOURCE = CACHE / "official-src"
CONFIG = SOURCE / "navsim/planning/script/config"
DATA = TASK.parents[1] / "ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json"
PANELS = TASK / "evidence/native/tune-panels"
OUTPUT_ROSTER = CACHE / "roster"
CHECKPOINT = CACHE / "stage2_navtrain_9382.ckpt"
DINO = Path("/mnt/yehr_workspace/DrivoR/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors")
VLM = CACHE / "official-recg-vlm"
SOURCE_COMMIT = "0f3565f66546139a0183bc5807d5f7234ae2d4b0"
HF_REVISION = "d00244bd0e2b12575251f4f47370034831b0d6c1"
VLM_REVISION = "16873acca08e3c04ab229b3d973f39aeba9db68d"
VLM_FILE_MAP_SHA = "db1c354fb8b8c52dc13a23eed906a29d801c1fec9b9702900133536647962f7a"
WEIGHT_SHA = "420bb9254d852234fbe59b7c14c1406157cdf5fde7a1b19bd78175f287748db5"
WEIGHT_BYTES = 569057402
DINO_SHA = "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d"
VLM_SHA = "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c"
STAGE2_CONFIG = CONFIG / "common/agent/chainflow_vla_stage2.yaml"
VLM_CONFIG = CONFIG / "common/agent/internvl_agent.yaml"
SCENE_FILTER = CONFIG / "common/train_test_split/scene_filter/navtrain.yaml"
LOG_SPLIT = CONFIG / "training/default_train_val_test_log_split.yaml"
CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
RUN_PANELS = ("train", "dev", "confirmation", "dsw", "gate")


def digest(path):
    with path.open("rb") as handle:
        return sha256_file(handle)


def sha256_file(handle):
    from hashlib import file_digest

    return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def published(path, content):
    if path.is_file():
        if path.read_bytes() != content:
            raise RuntimeError(f"Frozen roster changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    import numpy as np

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def as_json(payload):
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def verify_inputs():
    head = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    if head != SOURCE_COMMIT or subprocess.check_output(["git", "-C", SOURCE, "diff", "HEAD", "--"]):
        raise RuntimeError("Official sources differ from the release checkout")
    if CHECKPOINT.stat().st_size != WEIGHT_BYTES or digest(CHECKPOINT) != WEIGHT_SHA:
        raise RuntimeError("ChainFlow-VLA stage2 85k checkpoint has incorrect bytes")
    if digest(DINO) != DINO_SHA or digest(VLM / "model.safetensors") != VLM_SHA:
        raise RuntimeError("Frozen DINO/InternVL input weights differ")
    metadata = CACHE / "official-metadata"
    file_map = metadata / "recogdrive-vlm-files.json"
    if digest(file_map) != VLM_FILE_MAP_SHA:
        raise RuntimeError("Frozen ReCogDrive release catalog changed")
    tokenizer_records = read(file_map)
    if read(metadata / "recogdrive-vlm.json")["sha"] != VLM_REVISION:
        raise RuntimeError("Official ReCogDrive release differs")
    for name, record in tokenizer_records.items():
        if name == "model.safetensors":
            continue
        raw = (VLM / name).read_bytes()
        blob_oid = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if blob_oid != record["published_oid"]:
            raise RuntimeError(f"Public ReCogDrive code/tokenizer file differs: {name}")


def sample_across_recordings(rows, count, salt):
    def key(value):
        return sha256(f"chainflow-85k:{salt}:{value}".encode()).digest()

    ranked = sorted(rows, key=lambda row: key(row["token"]))
    first = {}
    for row in ranked:
        first.setdefault(row["session"], row)
    leaders = sorted(first.values(), key=lambda row: key(row["session"]))
    leaders.extend(row for row in ranked if first[row["session"]] != row)
    return sorted(leaders[:count], key=lambda row: (row["log_name"], row["frame_index"]))


def freeze():
    import yaml

    verify_inputs()
    data = read(DATA)
    scene_spec = yaml.safe_load(SCENE_FILTER.read_bytes())
    partitions = yaml.safe_load(LOG_SPLIT.read_bytes())
    navtrain = set(scene_spec["tokens"])
    train_logs = set(partitions["train_logs"]) & set(scene_spec["log_names"])
    val_logs = set(partitions["val_logs"]) & set(scene_spec["log_names"])
    if train_logs & val_logs:
        raise RuntimeError("Author train and validation recordings overlap at the log segment")
    rows = {}
    for split, expected_count in (("TRAIN", 85813), ("TUNE", 17475)):
        subset = [data["rows"][index] for index in data["indices"][split]]
        if len(subset) != expected_count:
            raise RuntimeError(f"Unexpected local {split} length")
        for original in subset:
            row = {name: original[name] for name in (
                "token", "session", "log_name", "raw_path", "frame_index", "sensor_root",
            )}
            row["split"] = split
            row["author_split"] = (
                "train" if row["log_name"] in train_logs else "val" if row["log_name"] in val_logs else "unknown"
            )
            if row["author_split"] == "unknown" or row["token"] in rows:
                raise RuntimeError(f"Cannot resolve individual scene lineage: {row['token']}")
            rows[row["token"]] = row
    if set(rows) != navtrain or Counter(row["author_split"] for row in rows.values()) != {"train": 85109, "val": 18179}:
        raise RuntimeError("Public recipe and local TRAIN/TUNE token union disagree")
    author_train_recordings = {row["session"] for row in rows.values() if row["author_split"] == "train"}
    for row in rows.values():
        row["author_train_recording"] = row["session"] in author_train_recordings

    roster = {split: [row for row in rows.values() if row["split"] == split.upper()] for split in ("train", "tune")}
    for panel in ("dev", "confirmation"):
        tokens = read(PANELS / f"{panel}.json")["tokens"]
        roster[panel] = [rows[token] for token in tokens]
        if len(set(tokens)) != len(tokens) or any(row["split"] != "TUNE" for row in roster[panel]):
            raise RuntimeError(f"The project {panel} panel differs from local TUNE")
    roster["dsw"] = sample_across_recordings(roster["train"], 2, "dsw")
    roster["gate"] = sample_across_recordings(roster["train"], 48, "gate")
    files = {}
    for panel, subset in roster.items():
        path = OUTPUT_ROSTER / f"{panel}.json"
        published(path, as_json(subset))
        held_out = [row for row in subset if row["author_split"] == "val"]
        held_out_recordings = {row["session"] for row in held_out}
        strict_recordings = {row["session"] for row in held_out if not row["author_train_recording"]}
        files[panel] = {
            "sha256": digest(path),
            "counts": dict(Counter(row["author_split"] for row in subset)),
            "author_val_source_recordings": len(held_out_recordings),
            "author_val_source_recordings_unseen_in_author_train": len(strict_recordings),
            "author_val_source_recordings_unseen_in_author_train_tokens": sum(
                not row["author_train_recording"] for row in held_out
            ),
        }
    provenance = {
        "official_source": SOURCE_COMMIT,
        "hf_revision": HF_REVISION,
        "checkpoint": {"file": CHECKPOINT.name, "sha256": WEIGHT_SHA, "bytes": WEIGHT_BYTES},
        "dino_weights_sha256": DINO_SHA,
        "internvl_weights_sha256": VLM_SHA,
        "inputs": {str(path): digest(path) for path in (
            DATA, SCENE_FILTER, LOG_SPLIT, STAGE2_CONFIG, VLM_CONFIG,
            PANELS / "dev.json", PANELS / "confirmation.json",
        )},
        "panels": files,
    }
    published(OUTPUT_ROSTER / "PROVENANCE.json", as_json(provenance))
    print(json.dumps(provenance, indent=2))


def roster(panel):
    path = OUTPUT_ROSTER / f"{panel}.json"
    contract = read(OUTPUT_ROSTER / "PROVENANCE.json")
    identity = contract["panels"][panel]["sha256"]
    if digest(path) != identity:
        raise RuntimeError(f"Unregistered roster for {panel}")
    return read(path), identity


@lru_cache(maxsize=2)
def frames_at(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def scene_inputs(row, sensor_config, front_config):
    from navsim.common.dataclasses import AgentInput

    frames = frames_at(row["raw_path"])
    index = row["frame_index"]
    frames = frames[index - 3:index + 1]
    if len(frames) != 4 or (frames[-1]["token"], frames[-1]["log_name"]) != (row["token"], row["log_name"]):
        raise RuntimeError(f"Wrong source history for {row['token']}")
    root = Path(row["sensor_root"])
    for name in CAMERAS:
        if not (root / frames[-1]["cams"][name]["data_path"]).is_file():
            raise FileNotFoundError(f"{row['token']} missing published {name} image in {root}")
    dino_input = AgentInput.from_scene_dict_list(frames, root, 4, sensor_config)
    vlm_input = AgentInput.from_scene_dict_list(frames, root, 4, front_config, load_image_path=True)
    return dino_input, vlm_input


def models(device):
    from hydra.utils import instantiate
    from navsim.agents.internvl_agent import InternVLHiddenStateFeatureBuilder
    from navsim.common.dataclasses import SensorConfig
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    from omegaconf import OmegaConf

    config = OmegaConf.load(STAGE2_CONFIG)
    if (config.config.diffusion_type, config.config.diffusion_eval_noise_seed,
            config.config.diffusion_num_inference_steps, config.config.num_poses) != ("ddim", 27, 12, 8):
        raise RuntimeError("Official inference protocol changed")
    config.checkpoint_path = str(CHECKPOINT)
    config.checkpoint_strict_load = True
    config.batch_size = 1
    config.enable_ray = False
    config.config.image_backbone.model_weights = str(DINO)
    agent = instantiate(config)
    agent.initialize()
    module = AgentLightningModule(agent, for_viz=False).to(device).eval()
    front_config = SensorConfig.build_no_sensors()
    front_config.cam_f0 = [3]
    vlm_cfg = OmegaConf.load(VLM_CONFIG)
    vlm = InternVLHiddenStateFeatureBuilder(
        model_type="internvl", checkpoint_path=str(VLM), device=str(device),
        cache_hidden_state=True, cache_mode=True, dynamic_image_size=vlm_cfg.dynamic_image_size,
        use_thumbnail=vlm_cfg.use_thumbnail, force_image_size=vlm_cfg.force_image_size,
        max_dynamic_patch=vlm_cfg.max_dynamic_patch,
    )
    return module, vlm, agent.get_sensor_config(), front_config


def model_result(module, example, device, index):
    from torch.utils.data import default_collate

    features, targets, tokens = default_collate([example])
    features = {key: value if key == "scenario_token" else value.to(device) for key, value in features.items()}
    return module.predict_step((features, targets, tokens), index)[tokens[0]]["trajectory"].poses


def official_dataset_result(row, module, hidden, sensor_config, device, index):
    from hydra.utils import instantiate
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.training.dataset import Dataset
    from omegaconf import OmegaConf

    # Compare the history-only wrapper against the official on-disk VLM cache and
    # evaluation Dataset, including the unused training targets, on a TRAIN smoke row.
    config = module.agent._config
    previous_cache = config.vlm_feature_cache_path
    with TemporaryDirectory(dir=CACHE / "tmp", prefix="official-dataset-") as directory:
        config.vlm_feature_cache_path = directory
        try:
            cache = Path(directory) / row["log_name"] / row["token"] / "internvl_feature.gz"
            cache.parent.mkdir(parents=True)
            with gzip.open(cache, "wb", compresslevel=1) as handle:
                pickle.dump({"last_hidden_state": hidden}, handle)
            scene_filter = instantiate(OmegaConf.load(SCENE_FILTER))
            scene_filter.log_names = [row["log_name"]]
            scene_filter.tokens = [row["token"]]
            flags = SceneLoader(Path(row["raw_path"]).parent, Path(row["sensor_root"]), scene_filter, sensor_config)
            if flags.tokens != [row["token"]]:
                raise RuntimeError("The official loader rejected the registered smoke token")
            dataset = Dataset(flags, module.agent.get_feature_builders(), module.agent.get_target_builders(),
                              append_token_to_batch=True)
            return model_result(module, dataset[0], device, index)
        finally:
            config.vlm_feature_cache_path = previous_cache


def predict_one(row, module, vlm, camera_config, front_config, device, index, audit=False):
    import numpy as np

    token = row["token"]
    dino_input, vlm_input = scene_inputs(row, camera_config, front_config)
    features = {}
    for builder in module.agent.get_feature_builders():
        features.update(builder.compute_features(dino_input))
    hidden = vlm.compute_features(vlm_input)["last_hidden_state"]
    if not (hidden.ndim == 2 and hidden.shape[-1] == 1536 and hidden.shape[0] >= 2800):
        raise RuntimeError(f"Unexpected official InternVL hidden shape {tuple(hidden.shape)}")
    features.update(vlm_hidden_state=hidden, scenario_token=token)
    poses = model_result(module, (features, {}, token), device, index)
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise RuntimeError(f"Invalid official trajectory for {token}")
    parity = None
    if audit:
        reference = official_dataset_result(row, module, hidden, camera_config, device, index)
        parity = float(np.abs(poses - reference).max())
        if parity != 0:
            raise RuntimeError(f"Official Dataset/predict_step differs from history-only wrapper: {parity}")
    return poses, tuple(hidden.shape), parity


def predict(panel, output):
    import numpy as np
    import pytorch_lightning as pl
    import torch

    rows, identity = roster(panel)
    prior = {path: digest(Path(path)) for path in (str(STAGE2_CONFIG), str(VLM_CONFIG))}
    if any(prior[path] != read(OUTPUT_ROSTER / "PROVENANCE.json")["inputs"][path] for path in prior):
        raise RuntimeError("Model inference YAML changed")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.device_count() != world or rank >= world or not (0 < world <= len(rows)):
        raise RuntimeError(f"Expected one CUDA device per rank; rank={rank}, world={world}")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    pl.seed_everything(0, workers=True)
    torch.backends.cudnn.benchmark = False
    output.mkdir(parents=True, exist_ok=True)
    indexes = np.array_split(sorted(range(len(rows)), key=lambda i: (rows[i]["log_name"], rows[i]["frame_index"])), world)[rank]
    parts = output / f"rank-{rank:02d}.npz"
    proof = output / f"rank-{rank:02d}.json"
    if proof.is_file() and parts.is_file():
        recorded = read(proof)
        if recorded["roster"] != identity or recorded["predictions_sha256"] != digest(parts) or recorded["world"] != world:
            raise RuntimeError(f"Resume identity differs for rank {rank}")
        return
    begin = monotonic()
    module, vlm, camera_config, front_config = models(device)
    ready = monotonic()
    hidden_shapes = Counter()
    plans = []
    max_repeat_error = None
    dataset_parity = None
    with torch.inference_mode():
        for step, i in enumerate(indexes):
            plan, hidden_shape, parity = predict_one(rows[i], module, vlm, camera_config, front_config,
                                                   device, step, audit=step == 0 and panel == "dsw")
            plans.append(plan)
            hidden_shapes[str(hidden_shape)] += 1
            if parity is not None:
                dataset_parity = parity
            if step == 0 and panel in ("dsw", "gate"):
                repeat, _, _ = predict_one(rows[i], module, vlm, camera_config, front_config, device, step)
                max_repeat_error = float(np.abs(plan - repeat).max())
                if max_repeat_error != 0:
                    raise RuntimeError(f"Official fixed token produced different trajectories: {max_repeat_error}")
            if (step + 1) % 64 == 0:
                print(f"rank {rank} completed {step + 1}/{len(indexes)}", flush=True)
    torch.cuda.synchronize(device)
    atomic_npz(parts, index=indexes, token=[rows[i]["token"] for i in indexes], poses=np.stack(plans))
    receipt = {
        "status": "PASS", "roster": identity, "rank": rank, "world": world, "samples": len(indexes),
        "predictions_sha256": digest(parts), "model_ready_seconds": ready - begin,
        "sample_seconds": monotonic() - ready, "hidden_shapes": hidden_shapes,
        "gpu": torch.cuda.get_device_name(device), "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "repeat_max_abs": max_repeat_error, "official_dataset_max_abs": dataset_parity,
        "strict_stage2_state_keys": len(module.agent.state_dict()),
        "has_flash_attn_in_published_vlm": bool(vlm.backbone.model.config.vision_config.use_flash_attn),
        "packages": {name: importlib.metadata.version(name) for name in (
            "torch", "torchvision", "numpy", "pytorch-lightning", "transformers", "diffusers", "timm", "lmdeploy",
        )},
    }
    published(proof, as_json(receipt))


def merge(panel, output, world):
    import numpy as np

    rows, identity = roster(panel)
    ordered_tokens = np.array([row["token"] for row in rows])
    poses = np.full((len(rows), 8, 3), np.nan, dtype=np.float32)
    counts = np.zeros(len(rows), dtype=np.int8)
    ranks = []
    for rank in range(world):
        part = output / f"rank-{rank:02d}.npz"
        proof = read(output / f"rank-{rank:02d}.json")
        if (proof["rank"], proof["world"], proof["roster"], proof["predictions_sha256"], proof["status"]) != (
                rank, world, identity, digest(part), "PASS"):
            raise RuntimeError(f"Rank {rank} merge proof does not match its recorded run")
        with np.load(part, allow_pickle=False) as arrays:
            idx = arrays["index"]
            if len(np.unique(idx)) != len(idx) or not np.array_equal(ordered_tokens[idx], arrays["token"]):
                raise RuntimeError(f"Rank {rank} predicted a different token roster")
            poses[idx] = arrays["poses"]
            counts[idx] += 1
        ranks.append(proof)
    if not (np.all(counts == 1) and np.isfinite(poses).all()):
        raise RuntimeError("Native inference does not have complete one-to-one predictions")
    predictions = output / "PREDICTIONS.npz"
    atomic_npz(predictions, token=ordered_tokens, poses=poses, interval=0.5,
               coordinate_system="ego_relative_x_y_heading")
    split = rows[0]["split"]
    source_sha = read(OUTPUT_ROSTER / "PROVENANCE.json")["inputs"][str(DATA)]
    published(output / "PANEL.json", as_json({
        "split": split, "tokens": ordered_tokens.tolist(), "source_sha256": source_sha,
    }))
    published(output / "POLICIES.json", as_json({
        "policies": [{"name": "chainflow-vla-85k", "path": str(predictions.resolve()), "interval": 0.5}],
    }))
    published(output / "ACCEPTANCE.json", as_json({
        "status": "PASS", "split": split, "panel": panel, "ranks": ranks, "tokens": len(rows),
        "source_checkpoint_sha256": WEIGHT_SHA, "source_commit": SOURCE_COMMIT, "internvl_revision": VLM_REVISION,
        "predictions_sha256": digest(predictions), "roster_sha256": identity,
        "sampling": {"eval_seed": 0, "token_noise_seed": 27, "proposals": 64, "ddim_steps": 12, "interval_s": 0.5},
    }))
    print(f"{panel} {len(rows)} accepted trajectories, {world} ranks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "verify-inputs", "predict", "merge"))
    parser.add_argument("--panel", choices=RUN_PANELS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    if args.phase in ("predict", "merge") and (args.panel is None or args.output is None):
        parser.error("predict and merge require --panel and --output")
    if args.phase == "freeze":
        freeze()
    elif args.phase == "verify-inputs":
        verify_inputs()
    elif args.phase == "predict":
        predict(args.panel, args.output)
    else:
        merge(args.panel, args.output, args.world)


if __name__ == "__main__":
    main()
