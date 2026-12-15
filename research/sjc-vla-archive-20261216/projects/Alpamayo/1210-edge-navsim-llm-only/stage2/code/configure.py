"""Copy the accepted stage-one hyperparameters and change the text supervision."""

from pathlib import Path

from omegaconf import OmegaConf

from continuation import INITIAL


stage = Path(__file__).resolve().parents[1]
phase1 = stage.parent
batch4 = phase1.parent / "1127-batch4-edge-navsim-posttraining"
recipe, = (batch4 / "vendor").glob("alpamayo-recipes-*")
preprocess = recipe / "recipes/alpamayo2edge_sft/configs/preprocess/nav_cot.yaml"
conf = OmegaConf.load(phase1 / "configs/joint.yaml")
conf.data.train_dataset._target_ = "coc_data.NavsimCoCDataset"
conf.data.train_dataset.label_path = str(stage / "data/train-coc.json")
conf.data.train_dataset.preprocess = OmegaConf.load(preprocess)
conf.paths.output_dir = str(stage / "runs/train")
conf.trainer.num_train_epochs = INITIAL
conf.callbacks.audit.stop_after_epoch = INITIAL
conf.trainer.run_name = "edge-navsim-frozen-vision-autovla-coc"
OmegaConf.save(conf, stage / "configs/coc.yaml")
