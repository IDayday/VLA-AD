"""Bind completed LoRA training receipts and run each complete online model."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from continuous import ContinuousActor
from features_data import read_json
from lora_vlm import FORMAT, RawLoRA
from lora_vlm_data import ref, runtime_path, signed
import raw_vlm


def verify(reference):
    return signed(Path(reference["path"]), reference["sha256"])


def bind_run(root, base):
    root = runtime_path(root)
    done = root / "complete.json"
    release = read_json(done)
    if release["status"] != "complete":
        raise ValueError(f"Incomplete training run {root}")
    profile_ref = verify(release["profile"])
    if Path(profile_ref["path"]) != root / "profile.json":
        raise ValueError("Training profile location changed")
    profile = read_json(Path(profile_ref["path"]))
    cfg = profile["recipe"]
    if profile["public_vlm"] != base or profile["gpus"] != 16:
        raise ValueError("Expected accepted real 16-card LoRA training from the frozen public VLM")
    epoch = cfg["epochs"]
    last = root / f"epoch-{epoch:04d}"
    weights = verify(release["deployment_weights"])
    if Path(weights["path"]) != last / "weights.pt" or verify(release["last_epoch"]) != ref(last / "receipt.json"):
        raise ValueError("Evaluation requires the actual final epoch and its receipt")
    rows = []
    for index in range(1, epoch + 1):
        path = root / f"epoch-{index:04d}/receipt.json"
        receipt = read_json(path)
        if (receipt["profile_sha256"] != profile_ref["sha256"] or receipt["epoch"] != index
                or not receipt["replica_parameters_equal"] or receipt["ddp_world"] != 16
                or receipt["training_images"] != profile["train_images_per_epoch"]
                or receipt["updates"] != profile["updates_per_epoch"]):
            raise ValueError(f"Invalid completed DDP epoch {path}")
        rows.append({"receipt": ref(path), "exposure": receipt["exposure_sha256"]})
    last_receipt = read_json(last / "receipt.json")
    frozen = {item["name"]: item["sha256"] for item in last_receipt["files"]}
    if frozen["weights.pt"] != weights["sha256"]:
        raise ValueError("Final checkpoint disagrees with the epoch receipt")
    pkg = torch.load(weights["path"], map_location="cpu", weights_only=True)
    provenance = pkg["provenance"]
    if (pkg["architecture"] != FORMAT or pkg["adapter"] != cfg["adapter"]
            or provenance["epoch"] != epoch or provenance["profile_sha256"] != profile_ref["sha256"]
            or provenance["public_vlm"] != base or provenance["initial_actor"] != profile["initial_actor"]):
        raise ValueError("Final LoRA checkpoint provenance differs from the training receipts")
    zero_b = all(not bool(torch.count_nonzero(value)) for key, value in pkg["lora"].items() if key.endswith(".b"))
    if zero_b != (cfg["lora_lr"] == 0):
        raise ValueError("The registered learning rate and measured adapter updates disagree")
    return {
        "kind": "lora", "run_complete": ref(done), "train_profile": profile_ref, "epochs": rows, "weights": weights,
        "lora_lr": cfg["lora_lr"], "updated": not zero_b, "initial_actor": profile["initial_actor"],
        "pairing": {"mode": profile["mode"], "data": profile["data"],
                    "recipe_without_lora_lr": {key: value for key, value in cfg.items() if key != "lora_lr"},
                    "images_per_epoch": profile["train_images_per_epoch"], "updates_per_epoch": profile["updates_per_epoch"]},
    }


def verify_pair(arms):
    loras = [arm for arm in arms.values() if arm["kind"] == "lora"]
    zeros = [arm for arm in loras if not arm["updated"]]
    adapted = [arm for arm in loras if arm["updated"]]
    for no_update in zeros:
        for updated in adapted:
            match = ("initial_actor", "pairing")
            if any(no_update[key] != updated[key] for key in match) or (
                [row["exposure"] for row in no_update["epochs"]] != [row["exposure"] for row in updated["epochs"]]
            ):
                raise ValueError("LoRA-vs-head pair must share training input, initial actor, recipe and every epoch's exposure")


def frozen_actor(path):
    artifact = ref(path.resolve())
    model = torch.load(artifact["path"], map_location="cpu", weights_only=True)
    if model["architecture"] != "continuous_actor" or model["spec"]["input_width"] != 1536:
        raise ValueError("Expected a frozen raw1536 ContinuousActor baseline")
    return {"kind": "frozen", "weights": artifact}


def update_digest(h, token, payload, aux):
    h.update(token.encode("ascii"))
    for name in ("pixel_values", "input_ids", "attention_mask", "position_ids"):
        array = payload[name].detach().contiguous()
        if array.dtype == torch.bfloat16:
            array = array.view(torch.uint16)
        h.update(json.dumps([name, list(array.shape), str(array.dtype)], separators=(",", ":")).encode())
        h.update(memoryview(array.numpy()))
    h.update(np.asarray(aux, dtype="<f4").tobytes())


class Online:
    """One full resident raw VLM, with either the exact LoRA package or a frozen actor."""

    def __init__(self, arm, base, device, scratch, *, frozen_reference=False):
        artifact = verify(arm["weights"])
        pkg = torch.load(artifact["path"], map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.digest = None
        if arm["kind"] == "lora":
            if pkg["architecture"] != FORMAT or pkg["provenance"]["public_vlm"] != base:
                raise ValueError("LoRA deployment requires the exact base model")
        if arm["kind"] == "lora" and not frozen_reference:
            self.model = RawLoRA(device, scratch, pkg["spec"], pkg["adapter"]).eval()
            self.model.restore(pkg)
            self.actor = self.model.actor
            inputs = self.model.frontend.inputs
        else:
            with patch.object(raw_vlm, "runtime_path", runtime_path):
                self.model = raw_vlm.RawVLM(device, runtime=scratch)
            self.actor = ContinuousActor(**pkg["spec"]).to(device).eval()
            self.actor.load_state_dict(pkg["head"] if frozen_reference else pkg["state_dict"], strict=True)
            inputs = self.model.inputs
        self.adapted_wrapper = arm["kind"] == "lora" and not frozen_reference
        self.original_prepare = inputs.prepare
        inputs.prepare = self.observe

    def observe(self, case):
        payload, aux = self.original_prepare(case)
        if self.digest is None:
            raise ValueError("An image audit digest must be supplied for each observation")
        update_digest(self.digest, case["token"], payload, aux)
        return payload, aux

    @torch.inference_mode()
    def one(self, case, *, include_features=False):
        self.digest = hashlib.sha256()
        if self.adapted_wrapper:
            z, mask, aux = self.model.features(case)
        else:
            data = self.model.feature_tensors(case)
            z, mask, aux = (data[key] for key in ("z", "mask", "aux"))
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            plan = self.actor(z[None].float(), mask[None], aux[None])[0].float().cpu().numpy()
        if plan.shape != (8, 3) or not np.isfinite(plan).all():
            raise ValueError(f"Malformed single plan at {case['token']}")
        return (plan, self.digest.hexdigest(),
                (z.cpu(), mask.cpu(), aux.cpu()) if include_features else None)
