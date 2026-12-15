"""Run and independently rescore Qwen-Drive language/action controls."""

import argparse
from dataclasses import dataclass
from itertools import chain
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

from qwen_cohort import BATCH1, QWEN, digest, read, write_local

INTEGRATION = QWEN / "1125-qwen_drive_integration"
VENDOR = INTEGRATION / "vendor/Qwen-Drive-1.0"
WEIGHTS = QWEN / "weights/Qwen-Drive-1.0-4B"
NAVKIT = QWEN.parent / "ReCogDrive/1015-query_fp32_baseline"
SCORE_SRC = QWEN.parent / "Alpamayo/1121-first-baselines/code/navsim/score.py"
sys.path[:0] = [str(path) for path in (BATCH1 / "code", INTEGRATION / "code", VENDOR / "src")]

import numpy as np
import torch
from transformers import AutoTokenizer, __version__ as transformers_version
from audit import CaptureTurn, RecordedPolicy, input_signature, signature
from nav_input import load_scene


def identity():
    paths = [Path(__file__).resolve(), BATCH1 / "code/audit.py", BATCH1 / "code/nav_input.py",
             INTEGRATION / "code/policy.py", WEIGHTS / "manifest.json", SCORE_SRC,
             NAVKIT / "inputs/binding.json", NAVKIT / "runtime/navsim/evaluate/pdm_score.py"]
    pdm = NAVKIT / "runtime/navsim/planning/simulation/planner/pdm_planner"
    paths += [pdm / "scoring/pdm_scorer.py", pdm / "simulation/pdm_simulator.py"]
    paths += sorted((VENDOR / "src/qwen_drive").glob("*.py"))
    return {"python": sys.version.split()[0], "python_executable": sys.executable,
            "torch": torch.__version__, "cuda_abi": torch.version.cuda, "numpy": np.__version__,
            "transformers": transformers_version, "weights_revision": read(WEIGHTS / "manifest.json")["revision"],
            "files_sha256": {str(path): digest(path) for path in paths}}


class SamplingTurn(CaptureTurn):
    """Change decoding while reusing the upstream closing tokens and cache alignment."""

    def __init__(self, model, inputs, *, text_seed, temperature, top_p, **kwargs):
        super().__init__(model, inputs, **kwargs)
        self.text_seed = text_seed
        self.temperature = temperature
        self.top_p = top_p

    def _generate(self, **kwargs):
        if self.text_seed is None:
            return super()._generate(**kwargs)
        kwargs.update(do_sample=True, temperature=self.temperature, top_p=self.top_p, top_k=0)
        with torch.random.fork_rng(devices=[self.model.device.index or 0]):
            torch.manual_seed(self.text_seed)
            return super()._generate(**kwargs)


@dataclass
class PreparedScene:
    inputs: dict
    observation: dict
    input_sha256: str


@dataclass
class LanguageTurn:
    cache: list
    anchor: torch.Tensor
    receipt: dict
    vectors: dict


class QwenPilot:
    def __init__(self, head="rl"):
        torch.set_num_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Bind exactly one DSW device with CUDA_VISIBLE_DEVICES")
        self.head = "rl" if head == "both" else head
        self.policy = RecordedPolicy(self.head, both=head == "both", weights=WEIGHTS)
        self.model = self.policy.model

    def prepare(self, case):
        scene, observation = load_scene(case["query"])
        inputs = self.policy.prepare(scene)
        sha = input_signature(inputs)
        gpu_inputs = {key: value.to(self.model.device) if torch.is_tensor(value) else value
                      for key, value in inputs.items()}
        return PreparedScene(gpu_inputs, observation, sha)

    @torch.no_grad()
    def generate(self, prepared, *, text_seed=None, temperature=0.7, top_p=0.95, force=None,
                 assistant_text=None, max_new_tokens=None, locations=()):
        """Read a greedy, sampled or forced assistant turn from the same scene prompt."""
        if sum(value is not None for value in (text_seed, force, assistant_text)) > 1:
            raise ValueError("Select one of text_seed, force and assistant_text")
        if not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("Temperature must be positive and top_p in (0, 1]")
        processor = self.model.processor
        stop_ids = {processor.im_end_id, self.model.config.vlm_config.text_config.eos_token_id}
        limit = self.model.config.max_reasoning_tokens if max_new_tokens is None else max_new_tokens
        if limit <= 0:
            raise ValueError("Token budget must be positive")
        if assistant_text is not None:
            tokenizer = processor.tokenizer
            ids = tokenizer.encode(assistant_text, add_special_tokens=False)
            if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != assistant_text:
                raise ValueError("Forced assistant text did not round-trip through the tokenizer")
            force = ids + [processor.im_end_id]
        if force is not None:
            if not force or stop_ids.intersection(force[:-1]):
                raise ValueError("Forced IDs must contain no nonterminal EOS")
            if force[-1] not in stop_ids and len(force) != limit:
                raise ValueError("Forced IDs need EOS or must exactly fill the token budget")
        capture = SamplingTurn(self.model, prepared.inputs, text_seed=text_seed, temperature=temperature,
                               top_p=top_p, force=force, max_new_tokens=limit, locations=locations)
        cache, anchor = capture.prefill()
        decode = {"mode": "forced" if force is not None else "greedy"}
        if text_seed is not None:
            decode = {"mode": "sampled", "text_seed": text_seed, "temperature": temperature,
                      "top_p": top_p, "top_k": 0}
        return LanguageTurn(cache, anchor, {**capture.turn, "decode": decode,
                            "processed_input_sha256": prepared.input_sha256}, capture.vectors)

    def sample_noise(self, action_seeds):
        """Reproduce per-seed published noise on the action expert's device."""
        return self.model.config.noise_init_std * torch.cat([
            self.model._initial_noise(1, self.model.config.num_future_points, seed, self.model.device)
            for seed in action_seeds], dim=0)

    @torch.no_grad()
    def plan_batch(self, prepared, turn, action_seeds, *, head=None, noise=None, edit_cache=None):
        """Decode one head for K explicit or seeded noises using the native batch path."""
        if turn.receipt["processed_input_sha256"] != prepared.input_sha256:
            raise ValueError("The assistant cache belongs to different scene inputs")
        action_seeds = tuple(action_seeds)
        if not action_seeds or len(action_seeds) != len(set(action_seeds)):
            raise ValueError("Pass unique action seeds")
        head = self.head if head is None else head
        expert = self.policy.experts[head]
        cache = turn.cache
        if edit_cache is not None:
            cache = edit_cache(cache, turn.receipt)
            if len(cache) != len(turn.cache) or any(
                (x.shape, x.dtype, x.device) != (y.shape, y.dtype, y.device)
                for new, old in zip(cache, turn.cache, strict=True)
                for x, y in zip(new, old, strict=True)
            ):
                raise ValueError("Edited expert cache changed the input tensor structure")
        sample = expert.sample
        actual_noise = None
        use_seeded_noise = noise is None
        if noise is None:
            noise = self.sample_noise(action_seeds)

        def record_noise(**kwargs):
            nonlocal actual_noise
            generated = kwargs["noise"]
            actual_noise = torch.as_tensor(noise, dtype=generated.dtype, device=generated.device)
            if actual_noise.shape != generated.shape or not torch.isfinite(actual_noise).all():
                raise ValueError(f"Override requires a finite expert noise tensor of shape {tuple(generated.shape)}")
            kwargs["noise"] = actual_noise
            return sample(**kwargs)

        count = len(action_seeds)
        with patch.object(self.model, "planning_expert", expert), patch.object(expert, "sample", record_noise):
            plans = self.model._plan_from_cache(
                cache, turn.anchor, prepared.inputs, count, self.model.config.num_inference_steps, action_seeds[0])
        if plans.shape != (count, 50, 3) or not np.isfinite(plans).all() or actual_noise is None:
            raise RuntimeError(f"Invalid {head} action result or missing actual noise")
        noise_cpu = actual_noise.detach().cpu().contiguous()
        return [{"head": head, "action_seed": seed, "candidate_index": i, "num_samples": count,
                 "action_steps": self.model.config.num_inference_steps,
                 "native_trajectory": plan.tolist(), "submitted_trajectory": plan[4:40:5].tolist(),
                 "expert_noise_sha256": signature(noise_cpu[i:i + 1]),
                 **({"expert_noise": noise_cpu[i:i + 1].tolist()} if not use_seeded_noise else {})}
                for i, (seed, plan) in enumerate(zip(action_seeds, plans, strict=True))]

    def plan(self, prepared, turn, action_seeds, *, head=None, noise_by_seed=None, edit_cache=None):
        """Generate independent single-candidate trajectories for parity checks."""
        action_seeds = tuple(action_seeds)
        noise_by_seed = {} if noise_by_seed is None else noise_by_seed
        if not action_seeds or len(action_seeds) != len(set(action_seeds)) or set(noise_by_seed) - set(action_seeds):
            raise ValueError("Pass unique action seeds and corresponding optional overrides")
        return [self.plan_batch(prepared, turn, (seed,), head=head, noise=noise_by_seed.get(seed),
                                edit_cache=edit_cache)[0] for seed in action_seeds]


def independent_seeds(action_seeds):
    # CUDA generators with seeds differing by only 2**32 can share streams.
    base = {seed % 2**32 for seed in action_seeds}
    partner = [(seed + 104729) % 2**32 for seed in action_seeds]
    if base & set(partner) or len(set(partner)) != len(partner):
        raise ValueError("Independent partner seeds overlap the requested seeds")
    return partner


def coupled_noises(policy, action_seeds, coupling):
    """Return equal, independent or fixed orthogonally coupled IL/RL noise batches."""
    il = policy.sample_noise(action_seeds)
    if coupling == "shared":
        return il, il
    if coupling == "independent":
        return il, policy.sample_noise(independent_seeds(action_seeds))
    if coupling == "signed-permutation":
        # Reverse time entries and reflect the yaw channel. This preserves isotropic N(0, I).
        signs = il.new_tensor([1.0, 1.0, -1.0])
        return il, il.flip(dims=(1,)) * signs
    raise ValueError(f"Unrecognized noise coupling: {coupling}")


class V1Scorer:
    def __init__(self):
        from nav_run import scoring_runtime

        run_root = os.environ["NAVSIM_EXP_ROOT"]
        self.score_case, scoring = scoring_runtime(1)
        os.environ["NAVSIM_EXP_ROOT"] = run_root
        self.settings = scoring(1)
        if np.__version__.startswith("1."):
            sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)

    def score(self, case, actions):
        token = case["query"]["token"]
        actions = list(actions)
        if not actions:
            raise ValueError("Provide at least one candidate for official scoring")
        submissions = []
        for row in actions:
            native = np.asarray(row["native_trajectory"])
            submitted = np.asarray(row["submitted_trajectory"])
            if native.shape != (50, 3) or not np.isfinite(native).all() or not np.array_equal(native[4:40:5], submitted):
                raise ValueError(f"Incorrect 10 Hz to 2 Hz conversion for {token}")
            submissions.append(submitted)
        rows = self.score_case(1, {"token": token, "metric_cache": case["scoring"]["cache_v1"]},
                               {"token": token, "candidate_count": 1, "model": "qwen-drive",
                                "seeds": [row["action_seed"] for row in actions], "plans": submissions}, self.settings)
        return [{**row, "model": action["head"], "candidate_index": action.get("candidate_index"),
                 "expert_noise_sha256": action.get("expert_noise_sha256")}
                for row, action in zip(rows, actions, strict=True)]


def preflight(case):
    """Build real model inputs on CPU without opening the VLM or action checkpoint."""
    from qwen_drive.configuration_qwen_drive import QwenDriveConfig
    from qwen_drive.scene import QwenDriveProcessor

    config = QwenDriveConfig.from_pretrained(WEIGHTS, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    processor = QwenDriveProcessor(tokenizer, config)
    scene, observation = load_scene(case["query"])
    inputs = processor(scene, with_reasoning=True, device="cpu")
    return {"token": case["query"]["token"], "observation": observation,
            "processed_input_sha256": input_signature(inputs),
            "input_shapes": {key: list(value.shape) for key, value in inputs.items() if torch.is_tensor(value)},
            "config": {"decoder_blocks": config.vlm_config.text_config.num_hidden_layers,
                       "expert_full_attention_layers": config.full_attention_layers,
                       "num_future_points": config.num_future_points, "trajectory_hz": config.trajectory_hz,
                       "num_inference_steps": config.num_inference_steps,
                       "max_reasoning_tokens": config.max_reasoning_tokens}}


def parity(policy, prepared, turn, actions):
    rows = []
    for head in sorted({action["head"] for action in actions}):
        first = next(action for action in actions if action["head"] == head)
        single, = policy.plan_batch(prepared, turn, [first["action_seed"]], head=head,
                                    noise=first.get("expert_noise"))
        if single["expert_noise_sha256"] != first["expert_noise_sha256"]:
            raise RuntimeError(f"Individual and batch {head} noise do not match")
        delta = np.asarray(single["native_trajectory"]) - np.asarray(first["native_trajectory"])
        rows.append({"head": head, "action_seed": first["action_seed"], "exact": not delta.any(),
                     "native_max_abs_delta": float(np.abs(delta).max()),
                     "native_max_xy_delta_m": float(np.linalg.norm(delta[:, :2], axis=-1).max())})
    return rows


def infer(args, cases):
    policy = QwenPilot(args.head)
    for case in cases:
        token = case["query"]["token"]
        target = args.output / f"{token}.json"
        if target.exists():
            raise FileExistsError(target)
        prepared = policy.prepare(case)
        text_seeds = ([] if args.no_greedy else [None]) + args.text_seed
        branches = []
        for text_seed in text_seeds:
            turn = policy.generate(prepared, text_seed=text_seed, temperature=args.temperature,
                                   top_p=args.top_p, max_new_tokens=args.max_new_tokens)
            if args.head == "both":
                for coupling in args.noise_coupling:
                    il, rl = coupled_noises(policy, args.action_seed, coupling)
                    il_rows = policy.plan_batch(prepared, turn, args.action_seed, head="il", noise=il)
                    rl_rows = policy.plan_batch(prepared, turn, args.action_seed, head="rl", noise=rl)
                    rl_seeds = independent_seeds(args.action_seed) if coupling == "independent" else args.action_seed
                    for head_rows, noise_seeds in ((il_rows, args.action_seed), (rl_rows, rl_seeds)):
                        for row, seed in zip(head_rows, noise_seeds, strict=True):
                            row["noise_source_seed"] = seed
                    branch = {"turn": turn.receipt, "coupling": coupling, "actions": il_rows + rl_rows}
                    if args.check_action_parity:
                        branch["batch_single_parity"] = parity(policy, prepared, turn, branch["actions"])
                    branches.append(branch)
            else:
                decode = policy.plan_batch if args.batched else policy.plan
                branch = {"turn": turn.receipt, "actions": decode(prepared, turn, args.action_seed)}
                if args.check_action_parity:
                    branch["batch_single_parity"] = parity(policy, prepared, turn, branch["actions"])
                branches.append(branch)
            del turn
        write_local(target, {"case": case, "observation": prepared.observation, "branches": branches})
        print(f"{token} {len(branches)} branches and {sum(len(branch['actions']) for branch in branches)} trajectories",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("preflight")
    run = commands.add_parser("infer")
    score = commands.add_parser("score")
    for command in (probe, run, score):
        command.add_argument("manifest", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--token", action="append", default=[])
    run.add_argument("--head", choices=("rl", "il", "both"), default="rl")
    run.add_argument("--text-seed", type=int, action="append", default=[])
    run.add_argument("--action-seed", type=int, action="append", required=True)
    run.add_argument("--max-new-tokens", type=int)
    run.add_argument("--temperature", type=float, default=0.7)
    run.add_argument("--top-p", type=float, default=0.95)
    run.add_argument("--no-greedy", action="store_true")
    run.add_argument("--batched", action="store_true")
    run.add_argument("--noise-coupling", choices=("shared", "independent", "signed-permutation"), action="append")
    run.add_argument("--check-action-parity", action="store_true")
    score.add_argument("predictions", type=Path)
    args = parser.parse_args()
    cases = read(args.manifest)["cases"]
    if args.token:
        cases = [case for case in cases if case["query"]["token"] in args.token]
        if {case["query"]["token"] for case in cases} != set(args.token):
            parser.error("Requested token is missing from the manifest")
    provenance = {"manifest_sha256": digest(args.manifest), "runtime": identity()}
    if args.command == "preflight":
        write_local(args.output, {**provenance, "cases": [preflight(case) for case in cases]})
    elif args.command == "infer":
        if args.no_greedy and not args.text_seed:
            parser.error("At least one text seed is required when skipping the greedy branch")
        if args.head != "both" and args.noise_coupling:
            parser.error("Noise coupling requires --head both")
        args.noise_coupling = ["shared"] if args.head == "both" and args.noise_coupling is None else args.noise_coupling
        if (len(set(args.action_seed)) != len(args.action_seed) or len(set(args.text_seed)) != len(args.text_seed)
                or len(set(args.noise_coupling or [])) != len(args.noise_coupling or [])):
            parser.error("Action seeds, text seeds and noise couplings must be unique")
        if (args.output / "binding.json").exists():
            parser.error("Use a new inference output directory")
        write_local(args.output / "binding.json", {**provenance, "head": args.head,
                    "action_seeds": args.action_seed, "text_seeds": args.text_seed, "greedy": not args.no_greedy,
                    "temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
                    "batched": args.batched or args.head == "both", "noise_coupling": args.noise_coupling,
                    "check_action_parity": args.check_action_parity})
        infer(args, cases)
    else:
        prediction_binding = args.predictions / "binding.json"
        if read(prediction_binding)["manifest_sha256"] != provenance["manifest_sha256"]:
            raise ValueError("Prediction binding and scoring manifest differ")
        scorer = V1Scorer()
        rows = []
        for case in cases:
            token = case["query"]["token"]
            prediction = args.predictions / f"{token}.json"
            result = read(prediction)
            if result["case"] != case:
                raise ValueError(f"Prediction case differs from manifest: {token}")
            branches = result["branches"]
            scored = iter(scorer.score(case, chain.from_iterable(branch["actions"] for branch in branches)))
            scores = [{"turn": branch["turn"]["decode"], "coupling": branch.get("coupling"),
                       "scores": [next(scored) for _ in branch["actions"]]} for branch in branches]
            rows.append({"token": token, "role": case["role"], "log_name": case["query"]["log_name"],
                         "prediction_sha256": digest(prediction), "branches": scores})
        write_local(args.output, {**provenance, "protocol": "NAVSIM_v1.1_PDMS",
                    "prediction_binding_sha256": digest(prediction_binding), "cases": rows})


if __name__ == "__main__":
    main()
