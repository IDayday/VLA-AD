"""Freeze TRAIN-only paired labels and a small held-out TUNE raw-image panel."""
import argparse
import json
from pathlib import Path
import shutil
import uuid

import numpy as np

from clean_actor_data import MENU, cohort, clean_labels, ref, signed
from features_data import NAVSIM_INDEX, TASK, read_json
from features_online import RawCases, prompt_and_aux


def runtime_path(path):
    root = TASK / "runtime"
    path = Path(path).resolve()
    if path == root or not path.is_relative_to(root) or not path.relative_to(root).parts[0].startswith("lora_vlm"):
        raise ValueError("Use a runtime/lora_vlm* directory in this task")
    return path


def json_write(path, obj):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def extract(metadata, panel, chosen, split):
    fields = ("raw_path", "sensor_root", "frame_index", "token", "session", "log_name")
    raw = RawCases(max_logs=1)
    observations = {}
    order = sorted(map(int, chosen), key=lambda i: metadata["rows"][int(panel["indices"][i])]["raw_path"])
    for j in order:
        index = int(panel["indices"][j])
        original = metadata["rows"][index]
        if original["population"] != split:
            raise ValueError("Access is limited to TRAIN and held-out TUNE")
        row = {"index": index, **{key: original[key] for key in fields}}
        case, gt = raw.one(row, supervised=True)
        _, aux = prompt_and_aux(case)
        if (not Path(case["images"][0]).is_file() or not np.array_equal(aux, panel["aux"][j])
                or split == "TRAIN" and not np.array_equal(gt, panel["gt"][j])):
            raise ValueError(f"Raw RGB/state/target binding changed at {case['token']}")
        case = json.loads(json.dumps(case, default=lambda x: x.tolist(), allow_nan=False))
        observations[j] = (case, gt, row["session"])
    return [observations[int(index)] for index in chosen]


def prepare(args):
    root = runtime_path(args.output)
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(root)
    temp = root.with_name(f".{root.name}.{uuid.uuid4().hex}")
    temp.mkdir()
    try:
        plan = read_json(MENU / "complete.json")
        metadata = read_json(NAVSIM_INDEX)
        index = signed(NAVSIM_INDEX, plan["source_files_sha256"][str(NAVSIM_INDEX)])
        train = cohort("TRAIN", metadata, plan)
        tune = cohort("TUNE", metadata, plan)
        tuned_sessions = set(tune["sessions"])
        if tuned_sessions.intersection(train["sessions"]):
            raise ValueError("Development and training sessions overlap")
        labels, bank, label_files = clean_labels(plan, train, metadata)
        rng = np.random.default_rng(args.window_seed)
        pair_ids = rng.permutation(len(train["indices"]) // 2)[:args.train_pairs]
        train_indices = (2 * pair_ids[:, None] + np.arange(2)).reshape(-1)
        dev_indices = np.arange(args.dev_scenes)
        train_data = extract(metadata, train, train_indices, "TRAIN")
        dev_data = extract(metadata, tune, dev_indices, "TUNE")
        json_write(temp / "TRAIN.json", [item[0] for item in train_data])
        json_write(temp / "DEV.json", [item[0] for item in dev_data])
        np.savez(temp / "supervision.npz", pair_ids=pair_ids, ids=train["candidate_ids"][train_indices][::2],
                 labels=labels[train_indices].reshape(len(pair_ids), 2, 64, 14), bank=bank,
                 gt=train["gt"][train_indices].reshape(len(pair_ids), 2, 8, 3),
                 dev_gt=np.stack([item[1] for item in dev_data]))
        receipt = {"source_index": index, "cohorts": {k: panel["source"] for k, panel in (("TRAIN", train), ("TUNE", tune))},
                   "label_files": label_files, "train_pairs": len(pair_ids), "dev_scenes": len(dev_data),
                   "window_seed": args.window_seed, "different_sessions_per_pair": True,
                   "paired_actions": 64, "only_training_labels": True,
                   "files": {path.name: ref(path)["sha256"] for path in sorted(temp.iterdir())}}
        json_write(temp / "complete.json", receipt)
        temp.rename(root)
        print(json.dumps(receipt), flush=True)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


class Data:
    def __init__(self, root):
        root = runtime_path(root)
        self.receipt = read_json(root / "complete.json")
        for file, digest in self.receipt["files"].items():
            signed(root / file, digest)
        self.train = read_json(root / "TRAIN.json")
        self.dev = read_json(root / "DEV.json")
        with np.load(root / "supervision.npz", allow_pickle=False) as source:
            self.arrays = {key: source[key] for key in source.files}
        if len(self.train) != 2 * len(self.arrays["pair_ids"]) or not self.dev:
            raise ValueError("Malformed raw pair panel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, choices=range(1, 2049), metavar="[1..2048]", required=True)
    parser.add_argument("--dev-scenes", type=int, choices=range(1, 513), metavar="[1..512]", default=32)
    parser.add_argument("--window-seed", type=int, default=270419)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
