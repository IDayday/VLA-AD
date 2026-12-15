"""Derive the only training config from the archived fourth-batch g2 config."""

from pathlib import Path

from omegaconf import OmegaConf


task = Path(__file__).resolve().parents[1]
batch4 = task.parent / "1127-batch4-edge-navsim-posttraining"
conf = OmegaConf.load(batch4 / "configs/g2.yaml")
conf.model._target_ = "joint.JointModel.from_pretrained"
conf.model.audit_isolation = False
conf.callbacks = {"audit": {"_target_": "joint.Audit", "stop_after_epoch": 4}}
conf.paths.output_dir = str(task / "runs/train")
conf.trainer.num_train_epochs = 4
conf.trainer.eval_strategy = "no"
conf.trainer.run_name = "edge-navsim-frozen-vision-joint"
conf.trainer.dataloader_num_workers = 4
OmegaConf.save(conf, task / "configs/joint.yaml")
