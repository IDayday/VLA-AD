"""Prepare the mixed objective from the existing nCoC Hydra configuration."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from screen import STAGE


def configure(variant, roster, output, config_dir, *, deadline=0, resume=None, all_parameters_used=False,
              global_batch=96, micro_batch=1, epochs=None):
    cfg = OmegaConf.load(STAGE.parent / "configs/joint.yaml")
    smoke = variant == "smoke"
    cfg.model._target_ = "partial_joint.PartialJointModel.from_pretrained"
    cfg.model.audit_isolation = smoke
    original = OmegaConf.to_container(cfg.data.train_dataset, resolve=True)
    cfg.data.train_dataset = dict(
        _target_="mixed_data.MixedDataset", _recursive_=False, roster=str(roster),
        global_batch=1 if smoke else global_batch, data_seed=42, shuffle=not smoke, pdm_epoch=not smoke,
        camera_pixel_bounds=original["camera_pixel_bounds"], preprocess=original["preprocess"],
    )
    # train_hf constructs a validation dataset even when eval_strategy is disabled.
    cfg.data.val_dataset = cfg.data.train_dataset
    cfg.data.collator._target_ = "mixed_data.MixedCollator"
    cfg.paths.output_dir = str(output)
    cfg.callbacks.audit._target_ = "stage5_audit.CheckpointAudit"
    if epochs is None:
        epochs = 2 if variant == "multicard-smoke" else 8
    cfg.trainer.num_train_epochs = epochs
    cfg.callbacks.audit.stop_after_epoch = cfg.trainer.num_train_epochs
    if micro_batch not in (1, 2) or (not smoke and (global_batch not in (96, 192, 384)
                                                   or global_batch % (48 * micro_batch))):
        raise ValueError("Unsupported batch layout for the mixed SFT recipe")
    cfg.trainer.per_device_train_batch_size = micro_batch
    cfg.trainer.gradient_accumulation_steps = 1 if smoke else global_batch // (48 * micro_batch)
    if micro_batch == 2:
        cfg.model._target_ = "batched_joint.BatchedJointModel.from_pretrained"
        cfg.data.collator._target_ = "batched_joint.BatchedMixedCollator"
    cfg.trainer.train_sampling_strategy = "sequential"
    cfg.trainer.ddp_timeout = 1200
    if all_parameters_used:
        cfg.trainer.ddp_find_unused_parameters = False
    cfg.trainer.run_name = f"edge1210-mixed-{variant}"
    if variant == "formal":
        cfg.callbacks.audit._target_ = "formal_audit.FormalCheckpointAudit"
        cfg.callbacks.audit.checkpoint_deadline = deadline
        cfg.trainer.resume_from_checkpoint = str(resume) if resume else None
    if smoke:
        cfg.trainer.max_steps = 4
        cfg.trainer.warmup_steps = 0
        cfg.trainer.dataloader_num_workers = 0
        cfg.trainer.save_strategy = "steps"
        cfg.trainer.save_steps = 4
    config_dir.mkdir(parents=True, exist_ok=True)
    target = config_dir / f"{variant}.yaml"
    OmegaConf.save(cfg, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("smoke", "formal", "multicard-smoke"))
    parser.add_argument("roster", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config-dir", type=Path, default=STAGE / "configs")
    args = parser.parse_args()
    print(configure(args.variant, args.roster.resolve(), args.output.resolve(), args.config_dir.resolve()))
