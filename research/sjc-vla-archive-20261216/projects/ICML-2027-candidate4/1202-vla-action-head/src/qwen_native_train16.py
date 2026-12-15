"""Run the registered Qwen native training and its independent extra-seed TUNE check."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


TASK = Path(__file__).resolve().parents[1]
WRAPPER = "src/qwen_native_train16.py"
TRAINER = "src/qwen_native_train.py"
PRIMARY_RECIPE = Path("config/qwen-native-tiles-scratch.json")
EXTRA_RECIPE = Path("config/qwen-native-tiles-extra-seeds.json")
PRIMARY_ROOT = Path("runtime/qwen_native_tiles_scratch")
EXTRA_ROOT = Path("runtime/qwen_native_tiles_extra_seeds")
ROUTE_ROOT = Path("runtime/qwen_native_tiles_16lane")
EXTRA_TUNE = Path("results/qwen-native-tune-extra-seeds")
CONTRACT = Path("research/qwen_native_extra_seeds.md")
ORIGINAL = {
    PRIMARY_RECIPE: "5e9a7dc9d289ff23a84a299de14edb2796ed68491fbdaf1435ac8ab7ca71813d",
    Path(TRAINER): "b69d9f00792b820e4f54b606de0b6c247fb88277fa352f3a1e459ae4e737c32e",
}
SEED_MAP = {270781: (270783, "s3"), 270782: (270784, "s4")}
FULL_ROWS = {"TRAIN": 85813, "TUNE": 17475}


def sha(path):
    with (TASK / path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads((TASK / path).read_bytes())


def write_once(path, value):
    path = TASK / path
    from smooth_choice_verify import atomic
    atomic(path, value)


def extra_from_primary(primary):
    extra = []
    for trial in primary["trials"]:
        seed, suffix = SEED_MAP[trial["seed"]]
        extra.append({**trial, "seed": seed, "name": trial["name"].rsplit("-", 1)[0] + "-" + suffix})
    return {"common": primary["common"], "trials": extra}


def recipes():
    if any(sha(path) != expected for path, expected in ORIGINAL.items()):
        raise ValueError("The registered main Qwen native trainer or recipe changed")
    primary, extra = read(PRIMARY_RECIPE), read(EXTRA_RECIPE)
    if extra != extra_from_primary(primary):
        raise ValueError("The supplementary recipe may change only the two registered seeds and trial suffixes")
    return primary, extra


def corpus_receipts(config):
    from qwen_native import native_path
    from qwen_native_features import LAYOUT, WIDTH

    corpus = native_path(TASK / config["common"]["corpus"])
    docs = {split: read(corpus / split / "complete.json") for split in FULL_ROWS}
    for split, doc in docs.items():
        root = corpus / split
        if (doc["format"], doc["width"], doc["rows"], doc["engineering"], doc["is_full"],
                doc["labels_connected_only_for_train"]) != (LAYOUT, WIDTH, FULL_ROWS[split], False, True, split == "TRAIN"):
            raise ValueError(f"Incorrect full native input receipt for {split}")
        if set(doc["files"]) != {p.name for p in root.glob("*.npy")}:
            raise ValueError(f"Unexpected native array in {split}")
        if split == "TUNE" and set(doc["files"]) != {"token.npy", "index.npy", "z.npy", "mask.npy", "aux.npy"}:
            raise ValueError("TUNE must remain observation-only")
    return corpus, docs


def validate_extra(path):
    if Path(path).resolve() != TASK / EXTRA_RECIPE:
        raise ValueError("The supplementary jobs require the registered extra-seed recipe")
    _, extra = recipes()
    corpus_receipts(extra)
    return extra


def route(mask, visible_count):
    cards = [p.strip() for p in mask.split(",")] if mask is not None else [str(i) for i in range(visible_count)]
    if visible_count != 16 or len(cards) != 16 or len(set(cards)) != 16 or any(not p or p.startswith("-") for p in cards):
        raise ValueError("A 16-card allocation with distinct visible devices is required")
    return {"registered": cards[:8], "supplementary": cards[8:]}


def allocation(mask, visible_count):
    primary, extra = recipes()
    lanes = route(mask, visible_count)
    commands = {
        "registered": [TRAINER, "--recipe", str(PRIMARY_RECIPE), "--out", str(PRIMARY_ROOT), "--devices", "8"],
        "supplementary": [WRAPPER, "grid-extra"],
    }
    result = {}
    for (role, command), config in zip(commands.items(), (primary, extra), strict=True):
        devices = lanes[role]
        trials = config["trials"]
        result[role] = {
            "argv": [sys.executable, "-u", "-B", *command],
            "CUDA_VISIBLE_DEVICES": ",".join(devices),
            "trial_devices": {t["name"]: g for t, g in zip(trials, devices, strict=True)},
            "seeds": sorted({t["seed"] for t in trials}),
            "official_selection_eligible": role == "registered",
        }
    return result


def extra_trial(args):
    import qwen_native_train

    # The original trial owns optimization, native provenance, checkpoints and atomic publication.
    with patch.object(qwen_native_train, "validate_recipe", validate_extra):
        qwen_native_train.trial(args)


def extra_grid():
    import continuous_grid

    validate_extra(EXTRA_RECIPE)
    argv = [WRAPPER, "--grid", str(EXTRA_RECIPE), "--out", str(EXTRA_ROOT), "--devices", "8", "--trainer", WRAPPER]
    with patch.object(sys, "argv", argv):
        continuous_grid.main()
    audit_extra()


def extra_models():
    from collections import defaultdict

    import numpy as np
    from qwen_final_evaluation import resource_table, world_binding
    from qwen_isolated_final import POLICY, checkpoint
    from qwen_native_features import LAYOUT

    config = validate_extra(EXTRA_RECIPE)
    corpus, docs = corpus_receipts(config)
    tokens_file = corpus / "TUNE/token.npy"
    tokens = np.load(tokens_file, allow_pickle=False)
    if (sha(tokens_file) != docs["TUNE"]["files"]["token.npy"] or tokens.dtype.kind != "U"
            or tokens.shape != (FULL_ROWS["TUNE"],) or set(tokens.tolist()) != set(world_binding("TUNE"))):
        raise ValueError("Supplementary trials must predict the full official TUNE key set")
    tokens = sorted(tokens.tolist())
    roster = read(EXTRA_ROOT / "receipt.json")
    names = {t["name"] for t in config["trials"]}
    if (len(roster["completed"]) != len(names) or set(roster["completed"]) != names or roster["failures"]
            or len(set(roster["devices"])) != 8 or Path(roster["grid"]).resolve() != TASK / EXTRA_RECIPE):
        raise ValueError("Incomplete supplementary training roster")
    signatures = defaultdict(list)
    models = {}
    for trial in config["trials"]:
        name = trial["name"]
        metrics = config["common"] | trial
        run = EXTRA_ROOT / name
        receipt = read(run / "complete.json")
        prediction = TASK / run / "TUNE-plans.json"
        checkpoint_names = {"weights.pt", "weights-013000.pt"}
        digest = sha(prediction)
        signature = [receipt["first_exposure_sha256"], receipt["full_exposure_sha256"], receipt["scene_exposures"]]
        if (receipt["status"] != "complete" or receipt["recipe"] != metrics or receipt["recipe_sha256"] != sha(EXTRA_RECIPE)
                or receipt["spec"] != POLICY or receipt["initial_sha256"] is not None or receipt["native_format"] != LAYOUT
                or receipt["native_bridge_sha256"] != ORIGINAL[Path(TRAINER)] or receipt["train"] != docs["TRAIN"]
                or receipt["tune"] != docs["TUNE"] or receipt["predictions_sha256"] != digest
                or receipt["scene_exposures"] != 2 * 48 * 26000 or metrics["steps"] != 26000
                or set(receipt["native_checkpoint_files"]) != checkpoint_names
                or receipt["checkpoint_sha256"] != receipt["native_checkpoint_files"]["weights.pt"]
                or any(not re.fullmatch(r"[0-9a-f]{64}", x) for x in signature[:2])):
            raise ValueError(f"Invalid supplementary training receipt for {name}")
        for file, expected in receipt["source_sha256"].items():
            if sha(Path("src") / file) != expected:
                raise ValueError(f"Changed supplementary training dependency {file}")
        for file, step in [("weights.pt", 26000), ("weights-013000.pt", 13000)]:
            artifact = checkpoint(TASK / run / file, receipt["native_checkpoint_files"][file], step)
            if artifact != {"visual": LAYOUT, "method": "static-bank", "representation_sha256": docs["TRAIN"]["representation_sha256"]}:
                raise ValueError(f"Supplementary checkpoint used a different representation for {name}")
        resource_table(prediction, tokens)
        signatures[str(trial["seed"])].append(signature)
        models[name] = {"arm": trial["objective"], "seed": trial["seed"], "step": metrics["steps"],
                        "checkpoint_sha256": receipt["checkpoint_sha256"],
                        "training_receipt_sha256": sha(run / "complete.json"),
                        "tune_predictions": {"path": str(prediction), "sha256": digest}}
    if (any(len(rows) != 4 or any(row != rows[0] for row in rows[1:]) for rows in signatures.values())
            or len({rows[0][1] for rows in signatures.values()}) != 2):
        raise ValueError("Supplementary objectives must share exposure within seed and vary between seeds")
    return models, tokens, dict(signatures), docs


def audit_extra():
    from qwen_native_features import LAYOUT

    models, tokens, signatures, docs = extra_models()
    value = {"status": "QWEN_NATIVE_SUPPLEMENTARY_TRAINING_VERIFIED", "official_selection_eligible": False,
             "arms": len(models), "labels": "static-bank", "native_format": LAYOUT, "signatures": signatures,
             "sources": source_shas(), "train_rows": docs["TRAIN"]["rows"], "tune_rows": len(tokens),
             "tune_token_file_sha256": docs["TUNE"]["files"]["token.npy"], "models": models}
    for name in ("native-matched-exposure.json", "supplementary-training-audit.json"):
        path = EXTRA_ROOT / name
        if (TASK / path).exists():
            if read(path) != value:
                raise ValueError(f"Previously accepted supplementary receipt changed: {path}")
        else:
            write_once(path, value)
    print(f"Verified {len(models)} supplementary heads and {len(tokens)} official TUNE prediction keys", flush=True)


def audit_extra_score():
    from qwen_final_evaluation import audit_tune

    audit_extra()
    proof = EXTRA_ROOT / "supplementary-training-audit.json"
    models = read(proof)["models"]
    from qwen_final_evaluation import world_binding
    tokens = sorted(world_binding("TUNE"))
    results, receipts = audit_tune(TASK / EXTRA_TUNE, set(models), tokens, models)
    rows = {name: {"arm": m["arm"], "seed": m["seed"], "pdms": results["v1"][name]["value"],
                   "epdms": results["v2"][name]["value"]} for name, m in models.items()}
    value = {"status": "QWEN_NATIVE_SUPPLEMENTARY_TUNE_VERIFIED", "official_selection_eligible": False,
             "split": "TUNE", "rows": len(tokens), "models": rows, "scores": receipts,
             "training_audit_sha256": sha(proof), "units": "percentage_points"}
    write_once(EXTRA_TUNE / "supplementary-tune-audit.json", value)
    print(f"Verified separate completed v1/v2 TUNE scores for all {len(models)} supplementary heads", flush=True)


def source_shas():
    return {str(path): sha(path) for path in (*ORIGINAL, EXTRA_RECIPE, CONTRACT, Path(WRAPPER), Path("src/continuous_grid.py"))}


def launch():
    import torch

    groups = allocation(os.getenv("CUDA_VISIBLE_DEVICES"), torch.cuda.device_count())
    config, _ = recipes()
    corpus_receipts(config)
    if any((TASK / path).exists() for path in (PRIMARY_ROOT, EXTRA_ROOT, ROUTE_ROOT)):
        raise FileExistsError("A Qwen native output or 16-card route root already exists")
    (TASK / ROUTE_ROOT).mkdir()
    plan = {"host": socket.gethostname(), "device_count": 16, "families": groups, "sources": source_shas(),
            "compute_pool_node": os.getenv("COMPUTE_POOL_NODE"), "compute_pool_task": os.getenv("COMPUTE_POOL_TASK")}
    write_once(ROUTE_ROOT / "allocation.json", plan)

    def run_group(spec):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=spec["CUDA_VISIBLE_DEVICES"])
        return subprocess.run(spec["argv"], cwd=TASK, env=environment, check=False).returncode

    with ThreadPoolExecutor(max_workers=2) as executor:
        codes = dict(zip(groups, executor.map(run_group, groups.values()), strict=True))
    write_once(ROUTE_ROOT / "complete.json", {"status": "complete" if not any(codes.values()) else "failed",
               "return_codes": codes, "allocation_sha256": sha(ROUTE_ROOT / "allocation.json")})
    if any(codes.values()):
        raise SystemExit(1)


def main():
    if sys.argv[1:2] == ["--recipe"]:
        parser = argparse.ArgumentParser(description="Supplementary trial invoked by the existing grid runner")
        parser.add_argument("--recipe", type=Path, required=True)
        parser.add_argument("--trial", required=True)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--device", default="cuda")
        args = parser.parse_args()
        if args.out.resolve() != TASK / EXTRA_ROOT / args.trial:
            raise ValueError("A supplementary trial may only publish to its registered isolated run directory")
        extra_trial(SimpleNamespace(**vars(args)))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "grid-extra", "audit-extra", "audit-extra-score"))
    action = parser.parse_args().action
    {"launch": launch, "grid-extra": extra_grid, "audit-extra": audit_extra, "audit-extra-score": audit_extra_score}[action]()


if __name__ == "__main__":
    main()
