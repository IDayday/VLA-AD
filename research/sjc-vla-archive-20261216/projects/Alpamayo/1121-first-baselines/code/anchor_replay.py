"""Replay accepted driver requests and save the last VLM hidden state at the action anchor."""

import argparse
from functools import wraps
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from alpasim_driver.main import EgoDriverService
from alpasim_driver.schema import DriverConfig
from alpasim_grpc.v0.egodriver_pb2 import DriveSessionCloseRequest
from alpasim_utils.geometry import trajectory_from_grpc

from campaign import PROJECT, TASK

sys.path.insert(0, str(TASK / "work/performance"))
from asl_records import events


class Anchor:
    """Track absolute token columns through prefill and cached generation."""

    def __init__(self, sdk, model):
        self.verify_hf = os.getenv("ANCHOR_VERIFY_HF") == "1"
        self.token = (sdk.config.traj_ids["future_start"] if model == "edge"
                      else sdk.tokenizer.convert_tokens_to_ids("<|traj_future_start|>"))
        self.reset()
        sdk.vlm.model.language_model.norm.register_forward_hook(self.observe)
        generate = sdk.vlm.generate

        @wraps(generate)
        def track(*args, **kwargs):
            if self.verify_hf:
                kwargs["output_hidden_states"] = True
            result = generate(*args, **kwargs)
            start = kwargs["input_ids"].shape[1]
            suffix = result.sequences[:, start:]
            hits = suffix.eq(self.token)
            self.columns = torch.where(hits.any(dim=1), start + hits.int().argmax(dim=1), -1).tolist()
            if self.verify_hf:
                for i, col in enumerate(self.columns):
                    step = col - start + 1
                    if col < start or step >= len(result.hidden_states):
                        raise ValueError("Smoke case cannot validate the token against Hugging Face generation")
                    reference = result.hidden_states[step][-1][i, -1]
                    if not torch.equal(self.states[col][i], reference):
                        raise ValueError("Captured state differs from Hugging Face's final hidden state")
            return result

        sdk.vlm.generate = track

    def reset(self):
        self.states = {}
        self.length = 0
        self.columns = None

    def observe(self, module, inputs, output):
        # The initial multimodal prefill ends before the first generated token.
        # Normal decode calls contain a single position. Edge may finish a short
        # uncached suffix in one forward after generation reaches its limit.
        if output.dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 VLM states, got {output.dtype}")
        length = output.shape[1]
        if self.length:
            for index in range(length):
                self.states[self.length + index] = output[:, index].detach().clone()
        self.length += length

    def take(self, candidates, width):
        if self.columns is None or len(self.columns) != candidates:
            raise ValueError("Missing generated anchor columns")
        vectors = torch.zeros(candidates, width, dtype=torch.bfloat16)
        valid = []
        for i, col in enumerate(self.columns):
            present = col in self.states
            if present:
                vectors[i].copy_(self.states[col][i])
            elif col >= 0 and col < self.length:
                raise ValueError(f"Missing hidden state at processed token column {col}")
            valid.append(present)
        if vectors.shape != (candidates, width) or vectors.dtype != torch.bfloat16 or not vectors.isfinite().all():
            raise ValueError(f"Invalid final-normalized hidden states: {vectors.shape}, {vectors.dtype}")
        return vectors, self.columns, valid


class Context:
    def abort(self, code, detail):
        raise RuntimeError(f"{code}: {detail}")


def selected(response):
    candidates = response.debug_info.sampled_trajectories
    matches = [i for i, trajectory in enumerate(candidates) if trajectory == response.trajectory]
    if len(matches) != 1:
        raise ValueError(f"Expected one selected trajectory, found indices {matches}")
    return matches[0]


def replay(service, recorder, case, root, model, limit):
    uuid = case["rollout_uuid"]
    target = root / f"{uuid}.safetensors"
    if target.exists():
        raise FileExistsError(target)
    count, width = (6, 2048) if model == "edge" else (1, 4096)
    context = Context()
    handlers = {"driver_camera_image": service.submit_image_observation,
                "driver_ego_trajectory": service.submit_egomotion_observation,
                "route_request": service.submit_route}
    steps, states, columns, valid_anchors, original_indices, replay_indices, matches = [], [], [], [], [], [], []
    reply = None
    opened = False
    try:
        for kind, entry in events(Path(case["rollout_directory"]) / "rollout.asl"):
            if kind == "driver_session_request":
                msg = entry.driver_session_request
                if opened or (msg.session_uuid, msg.random_seed) != (uuid, case["seed"]):
                    raise ValueError("Driver session does not match the accepted receipt")
                service.start_session(msg, context)
                opened = True
            elif kind in handlers:
                handlers[kind](getattr(entry, kind), context)
            elif kind == "navigation_instruction":
                msg = entry.navigation_instruction
                if (case.get("edge_empty_geometry_nav") and not msg.instruction_text
                        and msg.HasField("debug_info") and msg.debug_info.status == 0):
                    msg.instruction_text = "Continue straight"
                service.submit_navigation(msg, context)
            elif kind == "driver_request":
                if reply is not None:
                    raise ValueError("Driver requests overlap in a single-rollout log")
                recorder.reset()
                timestamp = entry.driver_request.time_now_us
                reply = service.drive(entry.driver_request, context)
            elif kind == "driver_return":
                recorded = entry.driver_return
                if reply is None or bool(recorded.trajectory.poses) != bool(reply.trajectory.poses):
                    raise ValueError("Archived and replayed planning steps disagree")
                if recorded.trajectory.poses:
                    vectors, positions, valid = recorder.take(count, width)
                    valid_anchors.append(valid)
                    states.append(vectors)
                    columns.append(positions)
                    steps.append(timestamp)
                    original_indices.append(selected(recorded))
                    replay_indices.append(selected(reply))
                    matched = [a == b for a, b in zip(recorded.debug_info.sampled_trajectories,
                                                      reply.debug_info.sampled_trajectories, strict=True)]
                    if len(matched) != count:
                        raise ValueError("Unexpected candidate count in driver output")
                    matches.append(matched)
                    if model == "edge" and recorded.trajectory != reply.trajectory:
                        # The public reply prepends the current ego pose; the driver's
                        # previous plan contains only its 64 future waypoints.
                        previous = type(recorded.trajectory)(poses=recorded.trajectory.poses[1:])
                        service._sessions[uuid].last_selected_plan = trajectory_from_grpc(previous)
                reply = None
                if limit and len(steps) == limit:
                    break
    finally:
        if opened:
            service.close_session(DriveSessionCloseRequest(session_uuid=uuid), context)
    if not steps or reply is not None or any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError(f"Incomplete planning timeline for {uuid}")
    tensors = {"hidden": torch.stack(states), "anchor_valid": torch.tensor(valid_anchors),
               "timestamp_us": torch.tensor(steps),
               "inference_seed": torch.arange(case["seed"], case["seed"] + len(steps)),
               "anchor_column": torch.tensor(columns), "original_selected": torch.tensor(original_indices),
               "replay_selected": torch.tensor(replay_indices), "candidate_matches_asl": torch.tensor(matches)}
    metadata = {k: str(case[k]) for k in ("seed", "clip_id", "navigation", "rollout_uuid")}
    metadata.update(model=model, layer="vlm.model.language_model.norm", token_id=str(recorder.token),
                    valid_anchors=str(sum(map(sum, valid_anchors))), hf_verified=str(recorder.verify_hf),
                    asl=case["rollout_directory"] + "/rollout.asl", step_limit=str(limit))
    temporary = target.with_suffix(f".{uuid4().hex}.part")
    try:
        save_file(tensors, temporary, metadata=metadata)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{uuid} {len(steps)} steps, {sum(map(sum, matches))}/{len(steps)*count} identical candidates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    model = plan["model"]
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig),
                          OmegaConf.load(TASK / "config" / model / "driver-config.yaml"))
    name = {"1.5": "Alpamayo-1.5-10B", "edge": "Alpamayo2-Edge"}[model]
    cfg.model.checkpoint_path = str(PROJECT / "public/models" / name)
    cfg.model.force_determinism = True
    if torch.cuda.device_count() != 1:
        raise ValueError("Replay workers require one assigned accelerator")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_properties(0)
    (args.output / f"rank-{args.rank:02}-device.json").write_text(json.dumps({
        "rank": args.rank, "uuid": str(device.uuid), "name": device.name,
        "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
    service = EgoDriverService(cfg)
    try:
        collector = Anchor(service._model._model, model)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        for case in plan["cases"][args.rank::plan["ranks"]]:
            replay(service, collector, case, root, model, plan.get("step_limit", 0))
    finally:
        service.stop_worker()


if __name__ == "__main__":
    main()
