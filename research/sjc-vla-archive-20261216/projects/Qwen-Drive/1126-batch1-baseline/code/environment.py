"""Record released model configuration, dependency versions and runtime dispatch."""

import argparse
import importlib.metadata as metadata
import tomllib
from pathlib import Path
import platform
import subprocess

from batch_contract import ALPAMAYO, BASELINE, INTEGRATION, NAV_ROOT, RESOURCES, WEIGHTS, read, sha256, write

QWEN_REVISION = "28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0"
NAV_V1 = NAV_ROOT.parent / "1015-query_fp32_baseline"
CAMPAIGN = ALPAMAYO / "public/alpasim"
NATIVE_HUG = INTEGRATION / "work/hugsim-sdk20/native"
NATIVE_ALPA = INTEGRATION / "work/alpasim-sdk20"


def snapshot(output):
    import torch
    from qwen_drive import QwenDriveConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    repo = INTEGRATION / "vendor/Qwen-Drive-1.0"
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"],
                                   text=True).strip()
    if revision != QWEN_REVISION or diff:
        raise ValueError("Changed Qwen-Drive release code")
    cfg = QwenDriveConfig.from_pretrained(WEIGHTS, local_files_only=True)
    text = cfg.vlm_config.text_config
    if (cfg.num_history_points, cfg.num_future_points, cfg.trajectory_hz,
            text.hidden_size, text.intermediate_size) != (16, 50, 10, 2560, 9216):
        raise ValueError("Unrecognized release dimensions")
    route_path = CAMPAIGN / "data/nav/v5_anonymized/route_indices.json"
    routes = read(route_path)
    clips = {row["clip_id"].removeprefix("clipgt-") for row in read(RESOURCES / "alpasim.json")}
    if clips != routes.keys():
        raise ValueError("V5 route coverage differs from eval875")
    deps = {"torch", "transformers", "safetensors", "numpy", "pillow", "tokenizers", "huggingface-hub",
            "omegaconf", "causal-conv1d", "flash-linear-attention", "alpasim", "alpasim-runtime",
            "alpasim-utils", "alpasim-grpc", "alpasim-driver", "alpasim-evaluator", "scipy", "aiofiles"}
    versions = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"].lower().replace("_", "-") if dist.metadata["Name"] else ""
        if name in deps:
            versions.setdefault(name, dist.version)
    import numpy
    import transformers
    import tokenizers
    import safetensors
    import huggingface_hub
    import PIL
    for name, module in {"torch": torch, "numpy": numpy, "transformers": transformers,
                         "tokenizers": tokenizers, "safetensors": safetensors,
                         "huggingface-hub": huggingface_hub, "pillow": PIL}.items():
        versions[name] = module.__version__
    alpa_source = {name: tomllib.loads(path.read_text())["project"]["version"] for name, path in {
        "alpasim": CAMPAIGN / "pyproject.toml", "runtime": CAMPAIGN / "src/runtime/pyproject.toml",
        "evaluator": CAMPAIGN / "src/eval/pyproject.toml"}.items()}
    if alpa_source != {"alpasim": "0.197.0", "runtime": "3.1.0", "evaluator": "1.36.0"}:
        raise ValueError("Unexpected AlpaSim evaluation stack revision")
    abi = torch.version.cuda or ""
    hug_native = NATIVE_HUG if abi.startswith("12.") else BASELINE / "work/hugsim/runtime/native"
    nurec_gsplat = (NATIVE_ALPA / "gsplat-install" if abi.startswith("12.") else
                   ALPAMAYO / "work/cache/gsplat-sdk22/install")
    nurec_bindings = (NATIVE_ALPA / "native" if abi.startswith("12.") else ALPAMAYO /
                      "public/envs/nurec-ppu-sdk22/lib/python3.12/site-packages")
    files = [WEIGHTS / "config.json", WEIGHTS / "generation_config.json", route_path,
             NAV_V1 / "inputs/binding.json", NAV_ROOT / "resources/SOURCE.json",
             BASELINE / "code/navsim/score.py", BASELINE / "code/navsim_r2/score.py",
             BASELINE / "code/navsim_r2/aggregate.py", BASELINE / "code/hugsim/simulator.py",
             BASELINE / "code/run_batch.py", hug_native / "gsplat/csrc.so",
             nurec_gsplat / "gsplat/lib/libgsplat_core.so",
             *sorted(hug_native.glob("simple_knn/*.so")), *sorted(nurec_bindings.glob("nurec/**/*.so")),
             *sorted(nurec_bindings.glob("tinycudann_bindings/*.so"))]
    features = {"fast_path": bool(qwen.is_fast_path_available), "causal_conv1d": qwen.causal_conv1d_fn is not None,
                "chunk_gated_delta_rule": qwen.chunk_gated_delta_rule is not None,
                "recurrent_gated_delta_rule": qwen.fused_recurrent_gated_delta_rule is not None}
    from batch_contract import TASK
    adapters = [*sorted((TASK / "code").glob("*.py")), *sorted((TASK / "code").glob("*.sh")),
                INTEGRATION / "code/policy.py", INTEGRATION / "code/alpasim_driver_qwen.py",
                INTEGRATION / "code/hugsim_actor.py", INTEGRATION / "code/runtime.sh"]
    build = {"adapters_sha256": {str(p.relative_to(TASK.parent)): sha256(p) for p in adapters},
             "python": platform.python_version(), "torch_version": torch.__version__,
             "torch_file": str(Path(torch.__file__).resolve()), "torch_git": torch.version.git_version,
             "cuda_abi": torch.version.cuda, "dependencies": versions, "qwen_commit": revision,
             "eval875_v5": len(clips), "alpasim_source_versions": alpa_source, "native_sampling": {name: getattr(cfg, name) for name in (
                 "num_history_points", "num_future_points", "trajectory_hz", "num_inference_steps",
                 "min_reasoning_tokens", "max_reasoning_tokens", "noise_init_std", "min_one_minus_t", "noise_seed")},
             "qwen35_optional_kernels": features, "attention": "sdpa",
             "bindings": {str(p): sha256(p) for p in files}}
    write(output, build)
    print(revision, build["torch_version"], build["cuda_abi"], features, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    snapshot(parser.parse_args().output)
