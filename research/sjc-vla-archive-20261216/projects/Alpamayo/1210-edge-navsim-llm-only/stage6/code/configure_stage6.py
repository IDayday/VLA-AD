"""Freeze the selected training inputs and create smoke and formal Hydra recipes."""
from collections import Counter
from pathlib import Path
import argparse
import math
from omegaconf import OmegaConf

from source_data import ROOT, read, write, digest
from configure_stage5 import configure as previous

RUN = ROOT / "runs/selected65k-v2-b192-e04"
TRIAL = ROOT / "runs/selected65k-v2-smoke48"
LOCAL = ROOT / "runs/dsw-smoke"


def configure(root, mode, roster, epochs, smoke=False):
    batch = 1 if smoke else 192
    write(root / "roster.json", roster)
    config = previous(mode, root/"roster.json", root/"train", root/"config",
                      global_batch=192,micro_batch=1,epochs=epochs,all_parameters_used=True)
    cfg = OmegaConf.load(config)
    cfg.model._target_ = "weighted_joint.WeightedJointModel.from_pretrained"
    cfg.data.train_dataset._target_ = "weighted_data.WeightedDataset"
    cfg.data.train_dataset.pdm_epoch = False
    cfg.data.train_dataset.global_batch = batch
    cfg.data.train_dataset.shuffle = not smoke
    cfg.data.val_dataset = cfg.data.train_dataset
    cfg.callbacks.audit._target_ = "checkpoint_stage6.WeightedAudit"
    cfg.callbacks.audit.roster = str(root/"roster.json")
    cfg.callbacks.audit.checkpoint_deadline = 0
    cfg.model.audit_isolation = smoke
    cfg.trainer.run_name = f"edge1210-stage6-{mode}"
    cfg.trainer.warmup_steps = 0 if mode != "formal" else 140
    if smoke:
        cfg.trainer.max_steps = 4
    OmegaConf.save(cfg, config)
    rows = len(roster)
    steps = math.ceil(rows/batch)
    receipt = dict(status="PASS",roster=str(root/"roster.json"),roster_sha256=digest(root/"roster.json"),
                   valid_samples_per_epoch=rows,global_batch=batch,optimizer_steps_per_epoch=steps,
                   total_optimizer_steps=4 if smoke else steps*epochs,epochs=epochs,
                   real=sum(r[0]!="simscale4" for r in roster),pdm=sum(r[0]=="simscale4" for r in roster),
                   sampling="shuffle without replacement, once per epoch",seed=42,
                   source_weights={"navsim":1.0,"simscale4":0.5},config_sha256=digest(config))
    write(root/"roster-accepted.json",receipt)
    return config


def prepare():
    current = read(ROOT/"current.json")
    assert current["status"]=="PASS" and current["rows"]==167328
    assert digest(ROOT/current["evidence"])==current["evidence_sha256"]
    sources=[]
    for key in ("navsim","pdm"):
        item=current[key]
        path=ROOT/item["path"]
        assert digest(path)==item["sha256"]
        rows=read(path)
        assert len(rows)==item["rows"]
        sources.extend(rows)
    assert len(sources)==167328 and len({r[2] for r in sources})==167328
    local=[]
    for kind in ("navsim4","navsim6","simscale4"):
        local.extend([r for r in sources if r[0]==kind][:2])
    assert len(local)==6
    configs=[configure(LOCAL,"smoke",local,1,True),
             configure(TRIAL,"multicard-smoke",local*64,2),
             configure(RUN,"formal",sources,4)]
    write(ROOT/"records/prepared.json",dict(status="PASS",current=current,
          current_sha256=digest(ROOT/"current.json"),run=str(RUN),trial=str(TRIAL),local=str(LOCAL)))
    print([str(c) for c in configs],flush=True)


if __name__=="__main__":
    prepare()
