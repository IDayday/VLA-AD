"""Formal end-to-end, multi-intent online RL with actual NAVSIM V1 feedback.

Starts only after completed SFT. Every scene's 32 exploratory trajectories and
one native anchor are simulated; all scores enter logs without selection.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal

import numpy as np
import torch
from transformers import set_seed
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator

from data39 import ObservationDataset, rl_supervision
from capability39 import evaluate_capabilities
from eval39 import move, validate_native
from gaussian39 import ControlCovariance
from intent39 import MultiIntentEdge
from joint39 import set_four_second_horizon
from learning39 import gradient_norms, parameter_counts
from online39 import Calls, PersistentCompute, init_simulator, mean_gradients, restore, save, simulate
from review39 import atomic
from rl_loss39 import collect, reference, replay
from train39 import BOUNDS

_stop = False


def request_stop(*_):
    global _stop
    _stop = True


def groups(model, settings):
    grouped = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("vlm.model.visual"):
            key = "vision"
        elif name.startswith("vlm.model.projector"):
            key = "projector"
        elif name.startswith("expert"):
            key = "expert"
        elif name.startswith("intent_"):
            key = "intent"
        else:
            key = "language"
        grouped.setdefault(key, []).append(parameter)
    return [dict(params=parameters, lr=settings[key + "_learning_rate"])
            for key, parameters in grouped.items()]


def load_model(path, device, frozen=False):
    model = MultiIntentEdge.from_pretrained(str(path), dtype=torch.float32, attn_implementation="sdpa",
                                           training_stage="joint", qk_gradient_layout=False,
                                           require_complete_weights=False)
    model.install_intents()
    set_four_second_horizon(model)
    model.to(device)
    # The vocabulary projection is not used by this trajectory policy. The
    # visual/projector/language body remains trainable through its prompt KV.
    model.vlm.lm_head.requires_grad_(False)
    model.vlm.lm_head.to("cpu")
    if frozen:
        model.requires_grad_(False)
    # Collection and replay have the same deterministic network mode; eval()
    # does not disable gradients. No stochastic dropout changes replay laws.
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    for name in ["out", "source", "observation-packs", "bank", "metrics"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("rl39.json"))
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        torch.distributed.init_process_group(backend=os.environ.get("R39_DISTRIBUTED_BACKEND", "nccl"))
    set_seed(settings["seed"] + rank)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    source = args.resume / "actor" if args.resume else args.source
    model = load_model(source, device)
    fixed = load_model(args.source, device, frozen=True)
    covariance = ControlCovariance(device, eta=settings["eta"], correlation=settings["correlation"],
                                   harmonics=settings["harmonics"])
    dataset = ObservationDataset(out=args.out, split="train", observation_packs=args.observation_packs,
                                 model_config=model.config, camera_pixel_bounds=BOUNDS, seed=settings["seed"])
    collator = Alpamayo2EdgeCollator(model.config, max_length=8192, pad_to_fixed_length=False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(groups(model, settings), betas=(.9, .95), eps=1e-8,
                                  weight_decay=settings["weight_decay"], fused=True)
    per_epoch = math.ceil(len(dataset) / settings["global_scene_batch"])
    total_updates = settings["epochs"] * per_epoch * settings["ppo_passes"]
    warmup = max(1, math.ceil(total_updates * settings["warmup_fraction"]))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, total_updates - warmup))
        return settings["minimum_lr_ratio"] + (1 - settings["minimum_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    state = dict(batch_step=0, optimizer_steps=0, completed_scenes=0, epoch=0,
                 world_size=world, source_checkpoint=str(args.source))
    if args.resume:
        state = restore(args.resume, optimizer, scheduler, rank)
    counter = PersistentCompute(args.out, rank)
    start = state["batch_step"]
    # Complete any required epoch validation interrupted after checkpoint save.
    if start and start % per_epoch == 0:
        if not (args.out / "public/rl/native-val" / f"step-{start:07d}.json").exists():
            validate_native(model, out=args.out, step=start, observation_packs=args.observation_packs,
                            bounds=BOUNDS, bank=args.bank, metrics=args.metrics, seed=settings["seed"], stage="rl")
        if not (args.out / "public/rl/capability" / f"step-{start:07d}.json").exists():
            evaluate_capabilities(model, out=args.out, step=start, observation_packs=args.observation_packs,
                                  bounds=BOUNDS, bank=args.bank, metrics=args.metrics, stage="rl")
    if rank == 0:
        atomic(args.out / "public/rl/configuration.json", settings)
        atomic(args.out / "public/rl/trainable-parameters.json", parameter_counts(model))
    def prepare(position):
        sample = dataset[int(position)]
        return int(sample["clip_id"]), collator([sample])

    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_simulator, initargs=(args.bank, args.metrics)) as pool, ThreadPoolExecutor(1) as reader:
        for epoch in range(start // per_epoch, settings["epochs"]):
            order = np.random.default_rng([settings["seed"], epoch, 390601]).permutation(len(dataset))
            for batch in range(per_epoch):
                logical = epoch * per_epoch + batch
                if logical < start:
                    continue
                positions = order[batch * settings["global_scene_batch"]:(batch + 1) * settings["global_scene_batch"]]
                records = []
                # Actor weights stay unchanged throughout collection of the
                # whole global batch. Each rank owns only its assigned scenes.
                assigned = list(positions[rank::world])
                reading = reader.submit(prepare, assigned[0]) if assigned else None
                for index, position in enumerate(assigned):
                    number, packed = reading.result()
                    if index + 1 < len(assigned):
                        reading = reader.submit(prepare, assigned[index + 1])
                    data = move(dict(tokenized_data=packed["tokenized_data"], **packed["traj_data"]), device)
                    witnesses, teachers = rl_supervision(args.out, number, settings["seed"], epoch)
                    witnesses = torch.from_numpy(witnesses).to(device)
                    teachers = [(action.to(device), intent.to(device), weight) for action, intent, weight in teachers]
                    generator = torch.Generator(device=device).manual_seed(
                        (settings["seed"] + epoch * 1_000_000_007 + number * 10007 + logical * 7919) % (2**63 - 1))
                    calls = Calls()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        tape, plans, anchor = collect(model, data, witnesses, covariance, generator,
                                                      chunk=settings["expert_chunk"], counter=calls)
                    counter.add("collection", calls, generated_policy_trajectories=33,
                                generated_conditional_trajectories=32, generated_native_anchors=1)
                    future = pool.submit(simulate, (number, np.concatenate((plans, anchor[None]))))
                    calls = Calls()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        reference(fixed, data, tape, covariance, chunk=settings["expert_chunk"], counter=calls)
                    counter.add("reference", calls)
                    records.append((data, tape, teachers, future))
                measured = []
                for data, tape, teachers, future in records:
                    scores = future.result()
                    counter.add("feedback", real_feedback_trajectories=33, simulator_batches=1,
                                simulator_proposals=34)
                    measured.append((data, tape, teachers, scores))
                for update in range(settings["ppo_passes"]):
                    optimizer.zero_grad(set_to_none=True)
                    local_stats = None
                    for data, tape, teachers, scores in measured:
                        rewards = torch.from_numpy(scores[:32, 0].astype(np.float32)).to(device)
                        calls = Calls()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            loss, statistics = replay(
                                model, data, tape, rewards, covariance, teachers, chunk=settings["expert_chunk"],
                                clip=settings["clip"], reference_weight=settings["reference_weight"],
                                router_reference_weight=settings["router_reference_weight"],
                                retention_weight=settings["retention_weight"], counter=calls)
                        loss.backward()
                        counter.add("update", calls, scene_backward_calls=1)
                        statistics.update(training_feedback_pdms=float(scores[:32, 0].mean()),
                                          training_native_anchor_pdms=float(scores[32, 0]))
                        values = np.array(list(statistics.values()), np.float64)
                        local_stats = values if local_stats is None else local_stats + values
                    mean_gradients(parameters, len(positions))
                    norm = torch.nn.utils.clip_grad_norm_(parameters, settings["gradient_clip_norm"])
                    if not torch.isfinite(norm):
                        raise RuntimeError("Non-finite real-training gradient; optimizer step was not applied")
                    if rank == 0 and (logical in (0, 199) or (logical + 1) % per_epoch == 0):
                        atomic(args.out / "public/rl/gradients" / f"step-{state['optimizer_steps'] + 1:07d}.json",
                               dict(batch_step=logical + 1, optimizer_step=state["optimizer_steps"] + 1,
                                    observed_after_gradient_clipping=True, component_norms=gradient_norms(model),
                                    extra_forward_calls=0, extra_backward_calls=0))
                    optimizer.step()
                    scheduler.step()
                    state["optimizer_steps"] += 1
                    diagnostics = torch.tensor(local_stats, device=device, dtype=torch.float32)
                    if world > 1:
                        torch.distributed.all_reduce(diagnostics)
                    diagnostics.div_(len(positions))
                    if rank == 0:
                        atomic(args.out / "public/rl/progress.json", dict(
                            status="training", epoch=epoch + batch / per_epoch, batch_step=logical,
                            optimizer_steps=state["optimizer_steps"], ppo_pass=update + 1,
                            global_scenes_this_batch=len(positions), gradient_norm=float(norm),
                            learning_rates=[group["lr"] for group in optimizer.param_groups],
                            **dict(zip(statistics, diagnostics.cpu().tolist()))))
                state.update(batch_step=logical + 1, epoch=epoch + (batch + 1) / per_epoch,
                             completed_scenes=epoch * len(dataset) + min((batch + 1) * settings["global_scene_batch"], len(dataset)))
                stopping = torch.tensor(int(_stop), device=device, dtype=torch.int32)
                if world > 1:
                    torch.distributed.all_reduce(stopping, op=torch.distributed.ReduceOp.MAX)
                epoch_end = batch + 1 == per_epoch
                if state["batch_step"] == 200 or epoch_end or stopping:
                    save(model, optimizer, scheduler, args.out, state, rank, world,
                         processor=collator.data_processor.processor)
                if stopping:
                    if rank == 0:
                        atomic(args.out / "public/rl/completion.json", dict(status="interrupted", **{k: v for k, v in state.items() if k != "source_checkpoint"}))
                    return
                if epoch_end:
                    validate_native(model, out=args.out, step=state["batch_step"], observation_packs=args.observation_packs,
                                    bounds=BOUNDS, bank=args.bank, metrics=args.metrics, seed=settings["seed"], stage="rl")
                    evaluate_capabilities(model, out=args.out, step=state["batch_step"], observation_packs=args.observation_packs,
                                          bounds=BOUNDS, bank=args.bank, metrics=args.metrics, stage="rl")
    if rank == 0:
        reports = [json.loads(path.read_text()) for path in (args.out / "public/rl/native-val").glob("step-*.json")]
        best = max(reports, key=lambda result: result["metric_sums"][0] / result["scenes"])
        checkpoint_path = args.out / "private/rl" / f"checkpoint-{best['step']:07d}" / "actor"
        atomic(args.out / "private/rl-selected-checkpoint.json", dict(checkpoint=str(checkpoint_path), step=best["step"],
                                                                    criterion="official_validation_native_K1_PDMS"))
        atomic(args.out / "public/rl/selection.json", dict(step=best["step"], criterion="official_validation_native_K1_PDMS",
                                                          pdms=best["metric_sums"][0] / best["scenes"], NavTest_used=False))
        atomic(args.out / "public/rl/completion.json", dict(status="completed", **{k: v for k, v in state.items() if k != "source_checkpoint"}))
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    os.umask(0o077)
    main()
