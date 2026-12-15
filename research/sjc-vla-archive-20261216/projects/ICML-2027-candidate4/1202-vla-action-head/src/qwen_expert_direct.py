"""Run the released Qwen-Drive SFT direct planner on native twelve-image inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import qwen_backbone as backbone
from qwen_backbone_pack import input_rows
from qwen_native import INTEGRATION, OBSERVATION, QUERIES, TASK, VENDOR, observation_reference

CONTRACT = TASK/"research/qwen-native-expert-baseline.md"
SOURCE_PLAN = TASK/"runtime/qwen_native_tiles_full_plan"
RELEASE = backbone.WEIGHTS
SFT = RELEASE/"planner-sft"
SFT_SHA = "dcf5989ed292799e77f539b21e5d8b701566676c1c5d13038135e97f96e2d7b4"
SEED, MODE, STEPS = 20261122,"direct_planning",10
MODEL_NAME = "qwen-sft-native-direct-s0"
EXPECTED = {"num_inference_steps":10,"noise_init_std":1.,"min_one_minus_t":.1,
            "num_history_points":16,"num_future_points":50,"trajectory_hz":10.}


def local(path):
    path = Path(path).resolve()
    root = TASK/"runtime"
    if not path.is_relative_to(root) or path==root or not path.relative_to(root).parts[0].startswith("qwen_expert"):
        raise ValueError("Use this task's isolated runtime/qwen_expert* area")
    return path


def source_binding():
    names = ("qwen_expert_direct.py","qwen_expert_pack.py","qwen_expert_score.py","qwen_native.py",
             "qwen_backbone.py","qwen_backbone_pack.py","qwen_isolated_final.py","qwen_final_score.py",
             "qwen_final_report.py","score_policies.py","score_navsim.py")
    paths = [TASK/"src"/f for f in names]
    paths += [INTEGRATION,OBSERVATION,QUERIES,CONTRACT,*sorted(VENDOR.glob("*.py"))]
    return {str(p):backbone.sha(p) for p in paths}


def release_binding(*, verify_weights):
    model = backbone.binding(verify_weights=verify_weights)
    manifest = backbone.read_json(RELEASE/"manifest.json")
    origin = {r["path"]:r for r in manifest["files"]}
    config = (SFT/"config.json").read_bytes()
    spec = origin["planner-sft/config.json"]
    exact_config = hashlib.sha1(f"blob {len(config)}\0".encode()+config).hexdigest()
    weights = SFT/"model.safetensors"
    sft = origin["planner-sft/model.safetensors"]
    if (exact_config!=spec["oid"] or len(config)!=spec["size"] or
        sft["lfs"]["oid"]!=SFT_SHA or sft["size"]!=weights.stat().st_size or
        (verify_weights and backbone.sha(weights)!=SFT_SHA)):
        raise ValueError("Official supervised expert does not match the release")
    return {"backbone":model,"expert":{"head":"planner-sft","weights_sha256":SFT_SHA,
             "bytes":sft["size"],"config_sha256":hashlib.sha256(config).hexdigest()},
            "generation":{"mode":MODE,"seed":SEED,"samples":1,"steps":STEPS,"native_hz":10,"submitted_hz":2,
                          "dtype":"bfloat16","attention":"sdpa","first_index":4,"stop_index":40,"stride":5,
                          "release_environment":EXPECTED,"tf32":False}}


class Runner:
    def __init__(self,cache,device):
        self.referenced = observation_reference()
        self.device = torch.device(device)
        with patch.object(backbone,"runtime_path",local):
            backbone.configure_cache(cache)
        sys.path.insert(0,str(VENDOR.parent))
        import qwen_drive
        if Path(qwen_drive.__file__).resolve().parent!=VENDOR:
            raise RuntimeError("Loaded a non-vendored Qwen-Drive package")
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = qwen_drive.QwenDriveForPlanning.from_pretrained(
            str(RELEASE),planner=SFT,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True,
        ).to(self.device).eval().requires_grad_(False)
        if {k:getattr(model.config,k) for k in EXPECTED}!=EXPECTED:
            raise ValueError("Official dynamics checkpoint settings changed")
        if (next(model.planning_expert.parameters()).dtype!=torch.bfloat16 or
                next(model.vlm.parameters()).dtype!=torch.bfloat16):
            raise ValueError("Unexpected expert or backbone precision")
        self.model = model

    def scene(self,case):
        scene,metadata = self.referenced.load_scene(case)
        if (scene.token!=case["token"] or scene.num_camera_frames!=4 or len(scene.views)!=3 or
                tuple(scene.views)!=self.referenced.CAMERA_VIEWS or scene.history.shape!=(16,3)):
            raise ValueError("Scene is not in the common native twelve-image observation contract")
        return scene,metadata

    def one(self,case,*, reference=False, observer=None):
        start = perf_counter()
        scene,meta = self.scene(case)
        observed = perf_counter()
        inputs = self.model.processor(scene,with_reasoning=False,device="cpu")
        input_time = perf_counter()
        if inputs["image_grid_thw"].shape!=(12,3):
            raise ValueError("Native processor did not expose exactly twelve images")
        if observer is not None:
            other = observer.processor(scene,with_reasoning=False,device="cpu")
            if not all(torch.equal(inputs[k],other[k]) for k in inputs):
                raise ValueError("Expert and native student use different original observation tensors")
        result = self.model.plan_from_inputs(inputs,mode=MODE,num_samples=1,num_steps=STEPS,seed=SEED)
        end = perf_counter()
        if result.reasoning is not None:
            raise ValueError("Reasoning output violates the direct-planning scope")
        full = result.trajectory
        if full.shape!=(50,3) or full.dtype!=np.float32 or not np.isfinite(full).all():
            raise ValueError("Invalid physical native 10 Hz result")
        receipt = {"token":scene.token,"query":case["query"],"log":case["log_name"],
                   "raw_observation_seconds":observed-start,"processor_seconds":input_time-observed,
                   "native_gpu_seconds":end-input_time,
                   "input_ids_sha256":hashlib.sha256(inputs["input_ids"].numpy().tobytes()).hexdigest(),
                   "visual_grid_thw":inputs["image_grid_thw"].tolist(),
                   "final_camera_timestamps_us":meta["camera_timestamps_us"],
                   "selected_history_tokens":meta["history_frame_tokens"],
                   "native_plan_sha256":hashlib.sha256(full.tobytes()).hexdigest()}
        if reference:
            expected = self.model.generate_trajectory(scene,mode=MODE,num_samples=1,seed=SEED)
            if expected.reasoning is not None or not np.array_equal(expected.trajectory,full):
                raise ValueError("Prepared inputs do not reproduce the original public generate_trajectory")
            receipt["same_original_generate_trajectory_bitwise"] = True
            receipt["same_native_student_processor_tensors_bitwise"] = observer is not None
        return full[4:40:5].copy(),receipt


def train_smoke(output,cache):
    output = Path(output).resolve()
    if output.parent!=TASK/"records" or not output.name.startswith("qwen-expert-") or output.exists():
        raise ValueError("Use a new task-local qwen-expert-* receipt")
    published = release_binding(verify_weights=True)
    previous = backbone.read_json(TASK/"records/qwen_native_dsw.json")
    seed_tokens = {row["token"] for row in previous["rows"]["TRAIN"]}
    plan = backbone.read_json(SOURCE_PLAN/"TRAIN/plan.json")
    cases = [row for chunk in plan["chunks"] for row in input_rows(SOURCE_PLAN/"TRAIN",chunk)
             if row["token"] in seed_tokens]
    if len(cases)!=6 or {row["token"] for row in cases}!=seed_tokens:
        raise ValueError("Expected all six frozen real TRAIN cases")
    start = perf_counter()
    model = Runner(cache,"cuda:0")
    init = perf_counter()-start
    with patch.object(backbone,"runtime_path",local):
        observer = backbone.QwenInputs(local(cache)/"student-reference")
    torch.cuda.reset_peak_memory_stats()
    data = []
    for case in cases:
        sampled,numeric = model.one(case,reference=True,observer=observer)
        if sampled.shape!=(8,3):
            raise ValueError("Lossless 2 Hz stepping produced a different output length")
        numeric["submitted_plan_sha256"] = hashlib.sha256(sampled.tobytes()).hexdigest()
        data.append(numeric)
        print(case["token"],numeric["native_gpu_seconds"],flush=True)
    warm = [r["raw_observation_seconds"]+r["processor_seconds"]+r["native_gpu_seconds"] for r in data[1:]]
    result = {"status":"ENGINEERING_REAL_TRAIN_ONLY","runtime":{"device":torch.cuda.get_device_name(),
               "torch":str(torch.__version__)},"release":published,"contract_sha256":backbone.sha(CONTRACT),
              "source_sha256":backbone.sha(Path(__file__)),"rows":data,"initialization_seconds":init,
              "warm_p50_p90_seconds":np.percentile(warm,[50,90]).tolist(),"warm_scenes_per_second":len(warm)/sum(warm),
              "peak_gpu_allocated_bytes":torch.cuda.max_memory_allocated(),
              "peak_gpu_reserved_bytes":torch.cuda.max_memory_reserved(),"formal_scores_read":False}
    with output.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-smoke",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=TASK/"runtime/qwen_expert_dsw_cache")
    a=p.parse_args()
    train_smoke(a.train_smoke,a.cache)
