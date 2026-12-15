"""One Edge expert model per driving card, with version-safe GPU batches."""

import errno
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from uuid import UUID

import numpy as np
import torch
from torch.nn.functional import pad
from transformers.generation.logits_process import (
    LogitsProcessorList, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
)


RELEASE = Path("/mnt/data/alpasim/0.197.0-ppu22/alpagym/releases/20261209-nurec-l3")
sys.path.insert(0, str(RELEASE))
from driver import frozen_signature, save_json, signature
from policies import cache_pairs, sde_step, velocity


def stack_inputs(inputs, padding_id):
    """Keep separate prompt positions and concatenate vision patches in prompt order."""
    tokenized = [item["tokenized_data"] for item in inputs]
    width = max(row["input_ids"].shape[-1] for row in tokenized)
    combined = {}
    for key in tokenized[0]:
        tensors = [row[key] for row in tokenized]
        if key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            value = padding_id if key == "input_ids" else 0
            tensors = [pad(tensor, (width - tensor.shape[-1], 0), value=value) for tensor in tensors]
        combined[key] = torch.cat(tensors)
    return dict(tokenized_data=combined,
                ego_history_xyz=torch.cat([row["ego_history_xyz"] for row in inputs]),
                ego_history_rot=torch.cat([row["ego_history_rot"] for row in inputs]))


class SessionSampler:
    """Draw from the SDK's warped distribution with a separate RNG per session."""

    def __init__(self, config, seeds, device):
        self.processors = []
        if config.temperature not in (None, 1.0):
            self.processors.append(TemperatureLogitsWarper(config.temperature))
        if config.top_k:
            self.processors.append(TopKLogitsWarper(config.top_k))
        if config.top_p not in (None, 1.0):
            self.processors.append(TopPLogitsWarper(config.top_p))
        self.noise = torch.stack([
            torch.rand(config.max_new_tokens, generator=torch.Generator().manual_seed(seed))
            for seed in seeds
        ]).to(device)
        self.index = 0

    def __call__(self, input_ids, scores):
        for processor in self.processors:
            scores = processor(input_ids, scores)
        cdf = scores.float().softmax(-1).cumsum(-1)
        threshold = cdf[:, -1:] * self.noise[:, self.index:self.index + 1]
        self.index += 1
        token = (cdf <= threshold).sum(-1, keepdim=True).clamp_max(cdf.shape[-1] - 1)
        return torch.full_like(scores, float("-inf")).scatter_(1, token, 0.)


class BatchedPolicy:
    def __init__(self, model, root):
        self.model = model
        self.full = model._model
        self.frozen = frozen_signature(self.full, self.full.expert)
        self.root = root
        self.lock = threading.Lock()
        self.writer = None
        if os.environ.get("ALPAGYM_BATCH_REPLAY_OVERLAP") == "1":
            from stream_driver import ReplayWriter
            self.writer = ReplayWriter(root, workers=2, trace_name="replay-writer.jsonl")
        self.verified = {}
        self.current = None
        self.base = None
        self.seeds = []
        self.records = []
        self.generate = self.full._generate_with_shared_prefill
        self.full._generate_with_shared_prefill = self.generate_sessions
        self.full._sample_actions = self.sample_expert
        model.predict_batch = self.predict_batch
        threading.Thread(target=self.acknowledge_publications, daemon=True).start()

    @staticmethod
    def identity(state):
        return int(state["version"]), state.get("checkpoint")

    def activate(self, state):
        identity = self.identity(state)
        if self.current != identity:
            model = self.full.expert
            if state.get("checkpoint"):
                from safetensors.torch import load_file

                if self.base is None:
                    self.base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(load_file(state["checkpoint"]), strict=True)
            elif self.base is not None:
                model.load_state_dict(self.base, strict=True)
            fingerprint = self.verified.get(identity) or signature(model)
            self.verified[identity] = fingerprint
            self.current = identity
        fingerprint = self.verified[identity]
        if state.get("signature") and state["signature"] != fingerprint:
            raise ValueError("Batched driver weight fingerprint mismatch")
        return fingerprint

    def acknowledge_publications(self):
        seen = set()
        while True:
            for metadata in (self.root / "members").glob("*.json"):
                lane = None
                try:
                    lane = json.loads(metadata.read_text())
                    state = json.loads(Path(lane["control"]).read_text())
                    mark = metadata, self.identity(state)
                    if mark in seen:
                        continue
                    with self.lock:
                        fingerprint = self.verified.get(self.identity(state)) or self.activate(state)
                    if state.get("signature") and state["signature"] != fingerprint:
                        raise ValueError("Batched driver publication fingerprint mismatch")
                    save_json(Path(lane["replay"]) / f"loaded-{state['version']}.json",
                              dict(version=state["version"], scope="expert", model="edge",
                                   signature=fingerprint, frozen=self.frozen, loaded_at=time.time()))
                    seen.add(mark)
                except Exception as exc:
                    if isinstance(exc, OSError) and exc.errno in (errno.ESTALE, errno.EINTR):
                        continue
                    evidence = Path(lane["replay"]) if lane else self.root
                    save_json(evidence / "refresh-error.json", {"error": repr(exc)})
                    return
            time.sleep(.15)

    def generate_sessions(self, tokenized_data, generation_config, n_samples_total, **kwargs):
        if n_samples_total != 1:
            raise ValueError("Closed-loop rollout generates one trajectory per session")
        sampler = SessionSampler(generation_config, self.seeds, tokenized_data["input_ids"].device)
        generation_config.temperature = 1.0
        generation_config.top_p = 1.0
        generation_config.top_k = None
        kwargs["logits_processor"] = LogitsProcessorList([*kwargs["logits_processor"], sampler])
        return self.generate(tokenized_data, generation_config, n_samples_total, **kwargs)

    def sample_expert(self, cache, prefix, pos, mask, batch, device, kwargs):
        expert = self.full.expert
        generators = [torch.Generator(device=device).manual_seed(seed ^ 0x374F)
                      for seed in self.seeds]
        if batch != len(generators):
            raise ValueError("Decision batch and RNG streams disagree")
        dims = expert.action_space.get_action_space_dims()

        def noise(dtype):
            return torch.stack([torch.randn(dims, device=device, dtype=dtype, generator=g)
                                for g in generators])

        pairs = cache_pairs(cache)
        x = noise(torch.float32)
        times = torch.linspace(0, 1, 5).tolist()
        rows = []
        for t, next_t in zip(times, times[1:]):
            predicted = velocity(expert, x, x.new_full((batch, 1, 1), t), cache, pos, mask, prefix)
            _, _, center, std = sde_step(predicted, t, times, x, .2, next_sample=x)
            nxt = center + std * math.sqrt(next_t - t) * noise(torch.float32)
            _, lp, _, _ = sde_step(predicted, t, times, x, .2, next_sample=nxt)
            rows.append((x.cpu(), nxt.cpu(), lp.cpu()))
            x = nxt
        pos, mask = pos.cpu(), mask.cpu()
        self.records = []
        for i in range(batch):
            one = slice(i, i + 1)
            trace = [tuple(tensor[one].contiguous().clone() for tensor in step) for step in rows]
            self.records.append(dict(
                pairs=[(k[one].contiguous().clone(), v[one].contiguous().clone()) for k, v in pairs],
                prefix=prefix, pos=pos[:, one].contiguous().clone(), mask=mask[one].contiguous().clone(),
                times=times, rows=trace, old=torch.stack([row[2] for row in trace]).mean(0),
            ))
        return x

    def predict_batch(self, inputs):
        from alpasim_driver.models.alpamayo2_edge_model import (
            ModelPrediction, plan_in_local_frame, select_trajectory,
        )

        model = self.model
        starts = [int(item.ego_pose_history[-1].timestamp_us) for item in inputs]
        prepared = [model._prepare_sample(item, t) for item, t in zip(inputs, starts, strict=True)]
        encoded = [model._helper.prepare_model_inputs(
            item["sample"], self.full.config, self.full.tokenizer, processor=model._processor,
        ) for item in prepared]
        packed = model._helper.to_device(stack_inputs(encoded, self.full.tokenizer.pad_token_id),
                                        model._device)
        self.seeds = [item.inference_seed for item in inputs]
        with torch.inference_mode(), torch.autocast(model._device.type, dtype=model.DTYPE):
            xyz, rot, _, extra = self.full.sample_trajectories_from_data(
                packed, num_traj_sets=1, num_traj_samples=1, max_generation_length=512,
                return_extra=True,
            )
        positions = xyz[:, 0].float().cpu().numpy()
        rotations = rot[:, 0].float().cpu().numpy()
        outputs = []
        for i, (item, t, sample) in enumerate(zip(inputs, starts, prepared, strict=True)):
            point, rotation, origin = positions[i], rotations[i], sample["origin"]
            times = t + np.arange(1, point.shape[1] + 1, dtype=np.uint64) * 100_000
            chosen = select_trajectory(
                candidate_positions=point, candidate_timestamps_us=times,
                previous_plan_in_local=item.previous_plan, pose_local_to_rig_t0=origin,
                strategy=model._strategy,
                max_num_distance_points=model._selection.max_num_distance_points,
                skip_first_n_distance_points=model._selection.skip_first_n_distance_points,
            )
            outputs.append(ModelPrediction(
                candidate_positions=point, candidate_rotations=rotation, selected_index=chosen,
                reasoning_text=str(extra["cot"][i, 0, chosen]) if "cot" in extra else None,
                model_t0_us=t, pose_local_to_rig_t0=origin, waypoint_timestamps_us=times,
                selected_plan=plan_in_local_frame(point[chosen], rotation[chosen], times, origin),
            ))
        return outputs

    def run(self, service, jobs, original):
        buckets = {}
        for idx, job in enumerate(jobs):
            uid = str(UUID(job.session_id))
            route = json.loads((self.root / "sessions" / f"{uid}.json").read_text())
            buckets.setdefault(self.identity(route["policy"]), []).append((idx, job, uid, route))
        outputs = [None] * len(jobs)
        for items in buckets.values():
            policy = items[0][3]["policy"]
            started_at = time.time()
            with self.lock:
                switching = time.monotonic()
                fingerprint = self.activate(policy)
                start = time.monotonic()
                preds = original(service, [item[1] for item in items])
                elapsed = time.monotonic() - start
                traces, self.records = self.records, []
            write_started = time.monotonic()
            for (idx, job, uid, route), pred, trace in zip(items, preds, traces, strict=True):
                outputs[idx] = pred
                replay_root = Path(route["replay"])
                trace.update(scope="expert", model="edge", version=policy["version"], signature=fingerprint)
                if self.writer is not None:
                    self.writer.submit(uid, job.timestamp_us, trace, elapsed, {}, replay_root=replay_root)
                else:
                    dest = replay_root / uid
                    dest.mkdir(exist_ok=True)
                    path = dest / f"{job.timestamp_us}.pt"
                    if path.exists():
                        raise ValueError("Duplicate batched decision")
                    temp = path.with_suffix(".part")
                    torch.save(trace, temp)
                    temp.replace(path)
            with (self.root / "inference.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(started_at=started_at, size=len(items),
                                             version=policy["version"], inference_s=elapsed,
                                             policy_activation_s=start - switching,
                                             replay_write_s=time.monotonic() - write_started)) + "\n")
        return outputs


def main():
    from alpasim_driver.main import EgoDriverService, main as serve

    root = Path(os.environ["ALPAGYM_BATCH_DRIVER"])
    wait_seconds = float(os.environ.get("ALPAGYM_BATCH_WAIT_MS", "0")) / 1000
    init, original = EgoDriverService.__init__, EgoDriverService._run_batch
    close = EgoDriverService.close_session

    def initialize(service, cfg):
        init(service, cfg)
        service._batch_policy = BatchedPolicy(service._model, root)
        if wait_seconds:
            pending_nowait = service._job_queue.get_nowait

            def await_peer():
                if service._worker_stop.is_set():
                    return pending_nowait()
                return service._job_queue.get(timeout=wait_seconds)

            service._job_queue.get_nowait = await_peer

    def run(service, jobs):
        return service._batch_policy.run(service, jobs, original)

    def finish_session(service, request, context):
        writer = service._batch_policy.writer
        if writer is not None:
            writer.flush(str(UUID(request.session_uuid)))
        return close(service, request, context)

    EgoDriverService.__init__ = initialize
    EgoDriverService._run_batch = run
    EgoDriverService.close_session = finish_session
    serve()


if __name__ == "__main__":
    main()
