"""Build the stage-seven manifests and training configurations."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

STAGE = Path(__file__).resolve().parents[1]
TASK = STAGE.parent
INDEX = TASK.parent / "1127-batch4-edge-navsim-posttraining/work/index"
BINDING = TASK.parents[1] / "ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def select():
    summary = load(INDEX / "summary.json")
    assert digest(BINDING) == summary["source_sha256"]
    binding = load(BINDING)
    excluded = load(INDEX / "exclusions.json")
    ids, training, short = set(), [], []
    metadata = {}
    groups = {}
    for split, expected in (("TRAIN", 84225), ("TUNE", 17168)):
        source = INDEX / f"{split}.json"
        assert digest(source) == summary["sha256"][split]
        items = load(source)
        rows = [binding["rows"][i] for i in binding["indices"][split]]
        candidates = {row["token"]: row for row in rows}
        tokens = {row[0] for row in items}
        rejected = {token for name, token, _ in excluded if name == split}
        assert len(rows) == len(candidates) and len(items) == len(tokens) == expected
        assert not tokens & ids and not tokens & rejected
        assert tokens | rejected == candidates.keys()
        for token, log, frame in items:
            row = candidates[token]
            assert (log, frame) == (row["log_name"], row["frame_index"])
            metadata[token] = row
        groups[split] = dict(candidates=len(rows), selected=len(items), excluded=len(rejected),
                             sha256=digest(source))
        ids.update(tokens)
        training.extend(items)
        short.extend(items[i * 997 % len(items)] for i in range(41 if split == "TRAIN" else 40))
    assert len(ids) == len(training) == 101393
    test = [binding["rows"][i] for i in binding["indices"]["TEST"]]
    for field in ("token", "log_name", "session"):
        assert not {r[field] for r in metadata.values()} & {r[field] for r in test}
    return sorted(training), short, groups


def configuration(name, train, epochs, steps, world):
    run = STAGE / "runs" / name
    run.mkdir(exist_ok=True)
    cfg = OmegaConf.load(TASK / "configs/joint.yaml")
    for data in (cfg.data.train_dataset, cfg.data.val_dataset):
        data.index_dir = str(STAGE / "data")
        data.split = train
    cfg.paths.output_dir = str(run / "train")
    cfg.model.audit_isolation = world == 1
    cfg.trainer.num_train_epochs = epochs
    cfg.trainer.run_name = f"edge1210-s7-{name}"
    if world == 1:
        cfg.trainer.gradient_accumulation_steps = 1
        cfg.trainer.dataloader_num_workers = 0
    cfg.callbacks.audit = {
        "_target_": "audit_stage7.EpochAudit", "stop_after_epoch": epochs,
        "steps_per_epoch": steps, "expected_total": epochs * steps, "world_size": world,
    }
    OmegaConf.save(cfg, run / "config.yaml")


def main():
    rows, smoke, groups = select()
    data = STAGE / "data"
    for split, items in (("NAVTRAIN", rows), ("MULTICARD", smoke), ("DSW", [smoke[0], smoke[41]])):
        write(data / f"{split}.json", items)
    for log in sorted({row[1] for row in rows}):
        for suffix in ("inputs", "targets"):
            name = f"{log}.{suffix}.pkl"
            link, target = data / name, INDEX / name
            if not target.is_file():
                raise FileNotFoundError(target)
            if not link.is_symlink():
                link.symlink_to(target)
            assert link.resolve() == target.resolve()
    configuration("dsw", "DSW", 1, 2, 1)
    configuration("smoke16", "MULTICARD", 2, 2, 16)
    configuration("navtrain-b64-e06", "NAVTRAIN", 6, 1585, 16)
    write(STAGE / "records/data.json", dict(status="PASS", splits=groups,
          rows=len(rows), sha256=digest(data / "NAVTRAIN.json"),
          binding_sha256=digest(BINDING), rejected_reasons=Counter(x[2] for x in load(INDEX / "exclusions.json"))))


if __name__ == "__main__":
    main()
