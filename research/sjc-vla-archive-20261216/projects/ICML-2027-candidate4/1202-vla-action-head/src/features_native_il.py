"""Run the released ReCogDrive IL planner on current, full-resolution VLM features."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from features_data import PackedVLA, TASK
from features_navhard import NavHardCases
from features_online import FrozenReCogDrive, RawCases
from features_pack import train_val_rows


PRIOR = TASK.parents[1] / "ICML-Drive-Composition/1202-factorial-policy"


def load_original_agent():
    source = PRIOR / "src/public_recog/infer.py"
    spec = importlib.util.spec_from_file_location("recogdrive_public_infer", source)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    sys.path.insert(0, str(runtime.RUNTIME / "deps"))
    runtime.RUNTIME = TASK / "runtime/features_native_il_runtime"
    runtime.setup()
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        return runtime.load("il")
    from model import recogdrive_agent as official
    from model.recogdrive_diffusion_planner import DDIMConfig, DDPMConfig, FlowConfig, GRPOConfig

    original_config = official.ReCogDriveDiffusionPlannerConfig

    def with_released_defaults(**kwargs):
        defaults = {"flow_cfg": FlowConfig(), "ddpm_cfg": DDPMConfig(),
                    "ddim_cfg": DDIMConfig(), "grpo_cfg": GRPOConfig()}
        return original_config(**(defaults | kwargs))

    # The legacy dataclass's default factories are not preserved by Transformers 5.
    with patch.object(official, "ReCogDriveDiffusionPlannerConfig", with_released_defaults):
        return runtime.load("il")


class NativeIL:
    def __init__(self, *, seed=20261008):
        self.agent = load_original_agent()
        self.agent.action_head.feature_encoder.forward = torch.nn.Identity().forward
        self.seed = seed

    @torch.inference_mode()
    def predict(self, z, aux, token, noise=0):
        if tuple(z.shape) != (2800, 384) or tuple(aux.shape) != (24,):
            raise ValueError("Released IL evaluation requires the original full projected token sequence")
        z = torch.as_tensor(z, device="cuda:0", dtype=torch.float32)[None]
        aux = torch.as_tensor(aux, device="cuda:0", dtype=torch.float32)[None]
        features = {
            "last_hidden_state": z, "history_trajectory": aux[:, :12].reshape(1, 4, 3),
            "status_feature": aux[:, 12:20], "high_command_one_hot": aux[:, 20:24],
        }
        seed = int(hashlib.sha256(f"{token}|{self.seed}|{noise}".encode()).hexdigest()[:8], 16)
        with torch.random.fork_rng(devices=[0]), torch.autocast(device_type="cuda", enabled=False):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            result = self.agent.forward(features)["pred_traj"][0].cpu().numpy()
        if result.shape != (8, 3) or not np.isfinite(result).all():
            raise ValueError(f"Invalid original IL trajectory at {token}")
        return result


def cases(args):
    if args.feature_root:
        packed = PackedVLA(args.feature_root, args.split)
        if packed.feature_shape != (2800, 384):
            raise ValueError("Use the full native float32 feature pack")
        order = list(range(len(packed)))[:args.limit]
        for i in order[args.rank::args.world]:
            row = packed[i]
            yield row["token"], row
        return
    if args.split == "NAVHARD":
        navhard = NavHardCases()
        if args.small_hard_group:
            selected = navhard.selected_cases(navhard.smallest_group())
        else:
            selected = navhard.selected_cases()
    else:
        selected = train_val_rows()[args.split]
        if args.limit is not None:
            selected = selected[:args.limit]
        selected.sort(key=lambda row: (row["raw_path"], row["frame_index"]))
    source = RawCases()
    for row in selected[args.rank::args.world]:
        case, _ = source.one(row, supervised=False)
        yield row["token"], case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--split", choices=("TUNE", "TEST", "NAVHARD"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--small-hard-group", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--noise", type=int, default=0)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(TASK) or not output.name.startswith("features"):
        parser.error("Use an output file under the task with a features prefix")
    if not 0 <= args.rank < args.world or (args.limit is not None and args.limit < 1):
        parser.error("Invalid sharding or sample limit")
    if args.split == "NAVHARD" and args.limit is not None:
        parser.error("Use --small-hard-group for an entire NavHard smoke group")
    if args.small_hard_group and (args.split != "NAVHARD" or args.feature_root):
        parser.error("--small-hard-group requires raw NavHard inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix(".receipt.json").exists():
        raise FileExistsError(output)
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    load_start = monotonic()
    extractor = None if args.feature_root else FrozenReCogDrive()
    policy = NativeIL(seed=args.seed)
    load_seconds = monotonic() - load_start
    predictions = {}
    seconds = []
    for token, case in cases(args):
        start = monotonic()
        data = extractor.one(case, 2800) if extractor else case
        started_policy = monotonic()
        predictions[token] = policy.predict(data["z"], data["aux"], token, args.noise).tolist()
        finished = monotonic()
        seconds.append({"token": token, "frontend_s": started_policy - start, "head_s": finished - started_policy})
    if not predictions:
        raise ValueError("No scenes assigned")
    with output.open("x", encoding="utf-8") as out:
        json.dump(predictions, out, allow_nan=False)
        out.write("\n")
    with output.with_suffix(".receipt.json").open("x", encoding="utf-8") as out:
        json.dump({"split": args.split, "count": len(predictions), "rank": args.rank, "world": args.world,
                   "raw_online": extractor is not None, "checkpoint": "published_ReCogDrive_2B_IL",
                   "input_shape": [2800, 384], "num_ddim_steps": 5, "seed": args.seed, "noise": args.noise,
                   "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "load_s": load_seconds,
                   "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
                   "per_scene": seconds}, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
