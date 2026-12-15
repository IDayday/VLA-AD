"""Export feasible continuous-actor poses on the registered TRAIN panel."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from adaptive_metric_data import load_design
from continuous import ContinuousActor
from direct_actor import DirectActor
from features_data import TASK, decode_hidden
from features_pack import sha


CONTRACT = TASK / "research/smooth-decision-contract.md"
CONTRACT_LOCK = TASK / "records/smooth-decision-lock.json"
FREEZE = TASK / "weights/frozen-primary-v1"
CORPUS = TASK / "runtime/corpus-raw/TRAIN"
ACTORS = ("primary-s1", "primary-s2", "primary-s3", "matched-control-s1",
          "matched-control-s2", "matched-control-s3", "ordinary-reference-1")
BIAS = tuple(product((-1., -.35, 0., .35, 1.), repeat=2))
NAMES = ACTORS + tuple(f"constant-a{a:+.2f}-c{c:+.2f}" for a, c in BIAS)
SMOKE = ((0, "1895bb89828e5d66", 0), (1, "68851ebd659a51db", 0),
         (4092, "3b5b1e1a1f135587", 2046), (4093, "27ed2bd0cc605b81", 2046))


def read_json(path):
    return json.loads(path.read_text())


def load_actors():
    manifest = FREEZE / "models.json"
    selection = read_json(FREEZE / "selection.json")
    models = read_json(manifest)
    manifest_hash = sha(manifest)
    if manifest_hash != selection["models_sha256"] or tuple(m["name"] for m in models) != ACTORS:
        raise ValueError("Frozen policy roster changed")
    for relative in ("src/continuous.py", "src/direct_actor.py"):
        if sha(TASK / relative) != selection["source_code"][relative]:
            raise ValueError(f"Frozen actor source changed: {relative}")
    actors = []
    for model in models:
        checkpoint = Path(model["checkpoint"])
        if checkpoint.parent != FREEZE or sha(checkpoint) != model["sha256"]:
            raise ValueError(f"Frozen checkpoint identity changed: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        spec = state["spec"]
        if state["architecture"] != "continuous_actor" or spec != model["spec"] or spec["input_width"] != 1536:
            raise ValueError(f"Unexpected frozen architecture: {checkpoint}")
        actor = ContinuousActor(**spec)
        actor.load_state_dict(state["state_dict"], strict=True)
        actors.append(actor.eval())
    return actors, {"manifest_sha256": manifest_hash,
                    "selection_sha256": sha(FREEZE / "selection.json"), "models": models}


def load_corpus(jobs):
    receipt = read_json(CORPUS / "complete.json")
    size = 85813
    if (receipt["split"], receipt["is_full"], receipt["rows"], receipt["split_size"],
            receipt["native_tokens"], receipt["width"], receipt["original_action_head_weights_used"]) != (
                "TRAIN", True, size, size, 64, 1536, False):
        raise ValueError("Expected complete strict raw1536 TRAIN corpus")
    upstream = TASK / "runtime/raw_vlm_causal_v1/TRAIN/plan.json"
    if Path(receipt["source"]) != upstream.parent or sha(upstream) != receipt["plan_sha256"]:
        raise ValueError("Raw corpus plan changed")
    shapes = {"z": (size, 64, 1536), "mask": (size, 64), "aux": (size, 24),
              **dict.fromkeys(("token", "session", "log", "index", "frame"), (size,))}
    corpus = {name: np.load(CORPUS / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in shapes}
    if any(corpus[name].shape != shape for name, shape in shapes.items()):
        raise ValueError("Malformed raw corpus shape")
    if tuple(corpus[name].dtype for name in ("z", "mask", "aux")) != (np.dtype("<u2"), bool, np.dtype("<f4")):
        raise ValueError("Expected stored BF16 words, boolean masks and FP32 ego state")
    tokens = list(map(str, corpus["token"]))
    lookup = {token: index for index, token in enumerate(tokens)}
    if len(lookup) != size or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != receipt["token_sha256"]:
        raise ValueError("Raw corpus key roster changed")
    positions = np.array([lookup[j["token"]] for j in jobs], dtype=np.int64)
    identity = []
    for job, pos in zip(jobs, positions, strict=True):
        if corpus["session"][pos] != job["session"]:
            raise ValueError(f"Changed recording for TRAIN row {job['row']}")
        identity.append(dict(row=job["row"], token=job["token"], pair_id=job["pair_id"],
                             session=job["session"], log=str(corpus["log"][pos]),
                             frame=int(corpus["frame"][pos]), corpus_row=int(pos),
                             source_index=int(corpus["index"][pos])))
    files = {n: sha(CORPUS / f"{n}.npy") for n in ("token", "session", "log", "index", "frame")}
    sources = {"root": str(CORPUS), "complete_sha256": sha(CORPUS / "complete.json"),
               "read_receipt": receipt, "metadata_files_sha256": files}
    return corpus, positions, identity, sources


def observations(corpus, positions, hashes=None):
    arrays = {name: np.ascontiguousarray(corpus[name][positions]) for name in ("z", "mask", "aux")}
    if hashes is not None:
        for name, array in arrays.items():
            hashes[name].update(memoryview(array).cast("B"))
    z, mask, aux = decode_hidden(arrays["z"]), torch.from_numpy(arrays["mask"]), torch.from_numpy(arrays["aux"])
    if not torch.isfinite(z).all() or not torch.isfinite(aux).all() or not mask[:, :52].any(dim=1).all():
        raise ValueError("Invalid observation in the registered panel")
    return z, mask, aux


def fixed_controls(bias, n):
    return bias.view(1, 1, 2).expand(n, 8, 2).contiguous()


def fixed_plans(aux, biases):
    return torch.stack([DirectActor.integrate(aux, fixed_controls(bias, len(aux))) for bias in biases], dim=1)


def same_bits(left, right):
    return torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32))


def verify_constant_head(actor, obs, biases):
    """Modify the actual last Linear and verify both the controls and the executed poses."""
    z, mask, aux = obs
    if len(z) != 4 or any(same_bits(z[0], v) for v in z[1:]) or all(same_bits(aux[0], v) for v in aux[1:]):
        raise ValueError("Constant-head proof requires different genuine observations")
    last = actor.control[-1][-1]
    original_weight, original_bias = last.weight.clone(), last.bias.clone()
    controls = []
    hook = last.register_forward_hook(lambda _module, _args, output: controls.append(output))
    try:
        last.weight.zero_()
        for bias in biases:
            last.bias.copy_(bias)
            expected = DirectActor.integrate(aux, fixed_controls(bias, len(aux)))
            actual = actor(z, mask, aux)
            swapped = actor(z.roll(1, 0), mask.roll(1, 0), aux)
            if not all(same_bits(output, fixed_controls(bias, len(aux))) for output in controls):
                raise ValueError(f"Changed last layer does not emit the exact constant controls: {bias}")
            if not same_bits(expected, actual) or not same_bits(actual, swapped):
                raise ValueError(f"Constant-head integration or image swap failed bitwise: {bias}")
            controls.clear()
    finally:
        hook.remove()
        last.weight.copy_(original_weight)
        last.bias.copy_(original_bias)
    return {"base_actor": ACTORS[0], "bias_grid": [list(x) for x in BIAS], "observations": len(z),
            "original_output_logits_equal_bias_bits": True, "integration_equal_forward_bits": True,
            "cyclic_real_image_swap_fixed_ego_equal_forward_bits": True, "max_abs_delta": 0.0}


@torch.inference_mode()
def run(args):
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    out = TASK / "runtime" / ("smooth-choice-physical-smoke" if args.mode == "smoke" else "smooth-choice-physical")
    if out.exists():
        raise FileExistsError(out)
    contract_hash = sha(CONTRACT)
    if contract_hash != read_json(CONTRACT_LOCK)["sha256"]:
        raise ValueError("Changed smooth decision contract")
    jobs, design = load_design(limit_pairs=2 if args.mode == "smoke" else None)
    keys = [(j["row"], j["token"], j["pair_id"]) for j in jobs]
    if (len(jobs) != (4 if args.mode == "smoke" else 2048) or len({j["token"] for j in jobs}) != len(jobs)
            or not set(SMOKE).issubset(keys) or keys != sorted(keys)):
        raise ValueError("Unexpected registered TRAIN row order or gate roster")
    corpus, positions, identity, source = load_corpus(jobs)
    actors, frozen = load_actors()
    biases = torch.tensor(BIAS, dtype=torch.float32)
    gate_ids = [keys.index(key) for key in SMOKE]
    gate_obs = observations(corpus, positions[gate_ids])
    proof_start = time.perf_counter()
    parity = verify_constant_head(actors[0], gate_obs, biases)
    proof_elapsed = time.perf_counter() - proof_start
    hashes = {name: hashlib.sha256() for name in ("z", "mask", "aux")}
    poses = np.empty((len(jobs), len(NAMES), 8, 3), dtype=np.float32)
    inference_start = time.perf_counter()
    for first in range(0, len(jobs), args.batch_size):
        target = slice(first, first + args.batch_size)
        z, mask, aux = observations(corpus, positions[target], hashes)
        outputs = torch.stack([actor(z, mask, aux) for actor in actors], dim=1)
        poses[target] = torch.cat((outputs, fixed_plans(aux, biases)), dim=1).numpy()
    inference_elapsed = time.perf_counter() - inference_start
    origin = np.zeros((*poses.shape[:2], 1, 2), dtype=np.float32)
    increments = np.diff(poses[..., :2], axis=-2, prepend=origin)
    max_step = float(np.linalg.norm(increments, axis=-1).max())
    if not np.isfinite(poses).all() or max_step > 19.0001 or np.abs(poses[..., 2]).max() > np.pi + 1e-6:
        raise ValueError("Actor witness outside the physical integration support")
    source["selected_array_sha256"] = {name: digest.hexdigest() for name, digest in hashes.items()}
    source["selected_array_hash_order"] = "C-order concatenated input bytes in exact NPZ row order"
    code = ("smooth_choice_physical.py", "adaptive_metric_data.py", "continuous.py", "direct_actor.py",
            "action_head.py", "features_data.py", "features_pack.py")
    sources = dict(corpus=source, design=design, frozen_actors=frozen,
                   code_sha256={f"src/{name}": sha(TASK / "src" / name) for name in code})
    rows, tokens = np.array([k[0] for k in keys], dtype=np.int64), np.asarray([k[1] for k in keys], dtype=str)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as staging:
        folder = Path(staging)
        witness = folder / "witness.npz"
        np.savez(witness, rows=rows, tokens=tokens, poses=poses, names=np.asarray(NAMES, dtype=str))
        receipt = dict(status="complete", mode=args.mode, split="TRAIN", rows=len(jobs), outputs=len(NAMES),
                       contract_sha256=contract_hash, witness_sha256=sha(witness), sources=sources,
                       recording_identity=identity, constant_head_parity=parity, max_xy_step_m=max_step,
                       precision=dict(device="cpu", feature_storage="uint16 BF16 bits", model="FP32", output="FP32",
                                      autocast=False, xy_unit="m", yaw_unit="rad", trajectory_step_s=.5,
                                      output_strides_bytes=poses.strides, feature_strides_elements=gate_obs[0].stride(),
                                      mask_strides_elements=gate_obs[1].stride(), aux_strides_elements=gate_obs[2].stride(),
                                      torch=str(torch.__version__), numpy=np.__version__),
                       timing=dict(threads=args.threads, batch_size=args.batch_size,
                                   parity_seconds=proof_elapsed, batched_inference_with_selected_io_seconds=inference_elapsed,
                                   measured_rows_per_second=len(jobs) / inference_elapsed,
                                   elapsed_seconds=time.perf_counter() - start),
                       utc=datetime.now(timezone.utc).isoformat())
        (folder / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
        folder.rename(out)
    print(f"{out} | {len(jobs)} TRAIN rows x {len(NAMES)} actual outputs | {receipt['witness_sha256']}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", required=True, choices=("smoke", "full"))
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--batch-size", type=int, default=64)
    args = cli.parse_args()
    if min(args.threads, args.batch_size) <= 0:
        cli.error("threads and batch size must be positive")
    run(args)
