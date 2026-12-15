"""Use the frozen static head optimization with explicitly native input provenance."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import torch

import continuous_grid
from qwen_backbone_train import train
from qwen_native import TASK, native_path
from qwen_native_features import LAYOUT, WIDTH
from qwen_native_pack import read_json, sha
from train_direct import dump

SINGLE_VIEW = TASK / "config/qwen-backbone-scratch.json"
OBJECTIVES = {"rank_levels", "levels", "single_level", "distill"}


def validate_recipe(path):
    config = read_json(path)
    common, trials = config["common"], config["trials"]
    original = read_json(SINGLE_VIEW)
    corpus = native_path(common["corpus"])
    if common["stage"] != "scratch" or common["init"] is not None:
        raise ValueError("Native comparison is scratch only")
    if not common["engineering"]:
        if common != {**original["common"], "corpus": str(Path(common["corpus"]))}:
            raise ValueError("Native formal common settings must match the already registered single-view run")
        if trials != [row for row in original["trials"] if row["objective"] in OBJECTIVES]:
            raise ValueError("Changed formal seeds, objective settings, or exposure")
    for split in ("TRAIN", "TUNE"):
        info = read_json(corpus / split / "complete.json")
        if (info["format"], info["width"], info["engineering"]) != (LAYOUT, WIDTH, common["engineering"]):
            raise ValueError("Expected only the correctly matched native corpus")
    return config


def trial(args):
    config = validate_recipe(args.recipe)
    if sum(row["name"] == args.trial for row in config["trials"]) != 1:
        raise ValueError("Unknown native trial")
    dest = native_path(args.out)
    if dest.exists():
        raise FileExistsError(dest)
    temp = dest.with_name(f"qwen_native_tmp_{dest.name}-{uuid.uuid4().hex}")
    patched = SimpleNamespace(recipe=args.recipe, trial=args.trial, out=temp, device=args.device)
    try:
        with patch("qwen_backbone_train.runtime_path", native_path):
            train(patched)
        proof = read_json(temp / "complete.json")
        if proof["spec"]["input_width"] != WIDTH or proof["initial_sha256"] is not None:
            raise RuntimeError("Native training did not remain scratch with the frozen head specification")
        checkpoints = {}
        for weights in sorted(temp.glob("weights*.pt")):
            artifact = torch.load(weights, map_location="cpu", weights_only=True)
            artifact["provenance"]["visual"] = LAYOUT
            torch.save(artifact, weights)
            checkpoints[weights.name] = sha(weights)
        proof.update(native_format=LAYOUT, checkpoint_sha256=checkpoints["weights.pt"],
                     native_checkpoint_files=checkpoints, native_bridge_sha256=sha(Path(__file__)))
        dump(temp / "complete.json", proof)
        temp.rename(dest)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def grid(args):
    config = validate_recipe(args.recipe)
    dest = native_path(args.out)
    command = [__file__, "--grid", str(args.recipe), "--out", str(dest), "--devices", str(args.devices),
               "--trainer", str(Path(__file__).resolve())]
    with patch.object(sys, "argv", command):
        continuous_grid.main()
    exposures = defaultdict(list)
    for item in config["trials"]:
        run = dest / item["name"]
        proof = read_json(run / "complete.json")
        expected = config["common"] | item
        if (proof["recipe"] != expected or proof["recipe_sha256"] != sha(args.recipe)
                or proof["native_format"] != LAYOUT
                or not all(sha(run / file) == digest for file, digest in proof["native_checkpoint_files"].items())
                or proof["predictions_sha256"] != sha(run / "TUNE-plans.json")):
            raise ValueError("Native grid artifact or registered configuration changed")
        exposures[item["seed"]].append((proof["first_exposure_sha256"], proof["full_exposure_sha256"],
                                        proof["scene_exposures"]))
    if any(len(set(values)) != 1 for values in exposures.values()):
        raise ValueError("Objective arms do not have the same scene and action exposure")
    dump(dest / "native-matched-exposure.json", dict(arms=len(config["trials"]), labels="static-bank",
                                                     native_format=LAYOUT, signatures=exposures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trial")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--devices", type=int)
    args = parser.parse_args()
    if (args.trial is None) == (args.devices is None):
        parser.error("Supply exactly one of --trial or --devices")
    (trial if args.trial else grid)(args)


if __name__ == "__main__":
    main()
