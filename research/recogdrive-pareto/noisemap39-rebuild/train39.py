"""Formal multi-solution, trainable-VLM SFT using the native Edge trainer.

Requires finished data preparation. This is the actual training entrypoint,
not a probe, verifier or small-sample run. RL is a separate subsequent stage.
"""
import argparse
import json
import os
from pathlib import Path
import signal

import torch
from transformers import TrainerCallback, set_seed
from alpamayo2edge_sft.trainer import Alpamayo2EdgeTrainer, TrainingArguments

from data39 import RebuiltCollator, RebuiltDataset
from eval39 import validate_native
from capability39 import evaluate_capabilities
from intent39 import MultiIntentEdge
from joint39 import set_four_second_horizon
from learning39 import gradient_norms, parameter_counts
from review39 import atomic

BOUNDS = {0: (81920, 98304), 1: (163840, 196608), 2: (81920, 98304),
          3: (81920, 98304), 5: (81920, 98304), 6: (163840, 196608)}


class Progress(TrainerCallback):
    def __init__(self, out, bank, metrics, packs, seed):
        self.out, self.bank, self.metrics, self.packs, self.seed = Path(out), bank, metrics, packs, seed
        self.stop = False
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)

    def request_stop(self, *_):
        self.stop = True

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            atomic(self.out / "public/sft/trainable-parameters.json", parameter_counts(model))

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        step = state.global_step + 1
        if state.is_world_process_zero and (step in (1, 200) or step % 1000 == 0):
            atomic(self.out / "public/sft/gradients" / f"step-{step:07d}.json",
                   dict(step=step, observed_after_gradient_clipping=True, component_norms=gradient_norms(model),
                        extra_forward_calls=0, extra_backward_calls=0))

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop:
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or logs is None:
            return
        values = {key: value for key, value in logs.items() if isinstance(value, (int, float))}
        values.update(step=state.global_step, epoch=state.epoch, status="training")
        atomic(self.out / "public/sft/progress.json", values)

    def on_save(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            atomic(self.out / "private/sft-last-checkpoint.json",
                   dict(checkpoint=str(Path(args.output_dir) / f"checkpoint-{state.global_step}"),
                        step=state.global_step, epoch=state.epoch))
            atomic(self.out / "public/sft/checkpoints" / f"step-{state.global_step:07d}.json",
                   dict(step=state.global_step, epoch=state.epoch, optimizer_and_rng_saved=True))
        if not self.stop:
            validate_native(model, out=self.out, step=state.global_step, observation_packs=self.packs,
                            bounds=BOUNDS, bank=self.bank, metrics=self.metrics, seed=self.seed)
            evaluate_capabilities(model, out=self.out, step=state.global_step, observation_packs=self.packs,
                                  bounds=BOUNDS, bank=self.bank, metrics=self.metrics, stage="sft")


def main():
    parser = argparse.ArgumentParser()
    for name in ["out", "model", "observation-packs", "bank", "metrics"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    seed = 901931
    set_seed(seed)
    # Existing release weights are read directly. No integrity/hash/load-audit
    # gate and no source SFT/RL experiment checkpoint is imported.
    source = args.resume if args.resume else args.model
    model = MultiIntentEdge.from_pretrained(str(source), dtype=torch.float32, attn_implementation="sdpa",
                                           training_stage="joint", qk_gradient_layout=False,
                                           require_complete_weights=False)
    model.install_intents()
    set_four_second_horizon(model)
    datasets = {split: RebuiltDataset(args.out, split, args.observation_packs, model.config,
                                      BOUNDS, seed=seed, global_batch=128) for split in ["train", "val"]}
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if 128 % world:
        raise ValueError("Global row batch 128 must divide over the selected training ranks.")
    training_args = TrainingArguments(
        output_dir=str(args.out / "private/sft"), seed=seed, data_seed=seed,
        num_train_epochs=20, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=128 // world, learning_rate=3.5e-6,
        lr_multiplier={"vlm.model.visual": .1, "vlm.model.projector": .1,
                       "expert": 4., "intent_embedding": 28.5714285714, "intent_policy": 28.5714285714},
        weight_decay=.1, adam_beta1=.9, adam_beta2=.95, adam_epsilon=1e-8,
        max_grad_norm=1., gradient_norm_algorithm="engine", independent_dp_rng=True,
        warmup_steps=.04, lr_scheduler_type="cosine_with_min_lr", lr_scheduler_kwargs={"min_lr_rate": .01},
        optim="adamw_torch_fused", bf16=True, gradient_checkpointing=False,
        dataloader_num_workers=2, dataloader_pin_memory=False, remove_unused_columns=False,
        logging_steps=1, save_strategy="epoch", eval_strategy="epoch", save_total_limit=None,
        report_to="none", ddp_find_unused_parameters=True, logging_nan_inf_filter=False,
        save_safetensors=True, save_only_model=False)
    collator = RebuiltCollator(model.config, max_length=8192, pad_to_fixed_length=False)
    progress = Progress(args.out, args.bank, args.metrics, args.observation_packs, seed)
    trainer = Alpamayo2EdgeTrainer(model=model, args=training_args, train_dataset=datasets["train"],
                                   eval_dataset=datasets["val"], data_collator=collator,
                                   processing_class=collator.data_processor.processor, callbacks=[progress])
    if args.resume:
        resumed = json.loads((args.resume / "trainer_state.json").read_text())
        epoch = resumed.get("epoch", 0.) or 0.
        step = resumed["global_step"]
        if epoch > 0 and abs(epoch - round(epoch)) < 1e-6:
            # This is required epoch evaluation after a real interrupted save,
            # not an extra preflight or repeat of a completed evaluation.
            if not (args.out / "public/sft/native-val" / f"step-{step:07d}.json").exists():
                validate_native(model, out=args.out, step=step, observation_packs=args.observation_packs,
                                bounds=BOUNDS, bank=args.bank, metrics=args.metrics, seed=seed)
            if not (args.out / "public/sft/capability" / f"step-{step:07d}.json").exists():
                evaluate_capabilities(model, out=args.out, step=step, observation_packs=args.observation_packs,
                                      bounds=BOUNDS, bank=args.bank, metrics=args.metrics, stage="sft")
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_state()
    if trainer.is_world_process_zero():
        selection = dict(checkpoints_retained=True)
        evaluations = [entry for entry in trainer.state.log_history if "eval_loss" in entry]
        if evaluations:
            best = min(evaluations, key=lambda item: item["eval_loss"])
            atomic(args.out / "private/sft-selected-checkpoint.json",
                   dict(checkpoint=str(args.out / "private/sft" / f"checkpoint-{best['step']}"),
                        criterion="minimum_native_validation_loss", step=best["step"]))
            selection.update(criterion="minimum_native_validation_loss", step=best["step"],
                             native_validation_loss=best["eval_loss"])
        native = [json.loads(path.read_text()) for path in (args.out / "public/sft/native-val").glob("step-*.json")]
        if native:
            best = max(native, key=lambda item: item["metric_sums"][0] / item["scenes"])
            pdms = best["metric_sums"][0] / best["scenes"]
            atomic(args.out / "private/sft-development-PDMS-best.json",
                   dict(checkpoint=str(args.out / "private/sft" / f"checkpoint-{best['step']}"),
                        criterion="maximum_official_validation_native_K1_PDMS", step=best["step"], pdms=pdms))
            selection["development_native_pdms_best"] = dict(step=best["step"], pdms=pdms,
                                                              split="official_validation_not_NavTest")
        atomic(args.out / "public/sft/selection.json", selection)
        atomic(args.out / "public/sft/completion.json",
               dict(status="interrupted" if progress.stop else "completed", step=trainer.state.global_step,
                    epoch=trainer.state.epoch, seed=seed, native_val_protocol="NAVSIM_V1_K1"))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    os.umask(0o077)
    main()
