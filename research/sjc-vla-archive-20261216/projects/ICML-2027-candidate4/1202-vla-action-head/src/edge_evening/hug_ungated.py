"""Load the released 94/92 weights and vary only the frozen action readout."""

import argparse
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_consensus import predict_batch
from local_controls import commands, NOMINEE
from transfer_local import SOURCE, TASK
from transfer_new import digest, read, unchanged


PACKAGE = TASK / "delivery/edge-g2-94-92"
RESEARCH = TASK / "research/edge-hug-control-diagnostic.md"
ALIAS = "local-same-epsilon-ungated"
HOME = TASK / "runtime/edge-evening/policies" / ALIAS
FROZEN = HOME / "policy.json"


def identity():
    policy = PACKAGE / "policy.json"
    cfg = read(policy)
    freeze = SOURCE / "frozen-policy.json"
    tune = SOURCE / "tune-confirmation/official/TUNE/paired.json"
    receipt = read(tune)
    if (cfg["policy"] != NOMINEE or read(freeze)["single_nomination"] != NOMINEE
            or receipt["status"] != "TUNE_EXISTING_SPLIT_FOUR_FIXED_READOUTS_ACCEPTED"
            or (receipt["rows"], receipt["recordings"]) != (17475, 32)
            or receipt["common_forecasts"] != digest(tune.with_name("exports.json"))):
        raise ValueError("Wrong proposal package, original selection, or fixed TUNE confirmation")
    assets = {str(p.relative_to(TASK)): digest(p) for p in (
        policy, PACKAGE / "predict.py", PACKAGE / "edge_g2_core.py", PACKAGE / "verification.json",
        freeze, tune, RESEARCH, Path(commands.__code__.co_filename), Path(predict_batch.__code__.co_filename))}
    for arm, entry in cfg["weights"].items():
        w = PACKAGE / entry["path"]
        if digest(w) != entry["sha256"]:
            raise ValueError(f"Changed supplied {arm} weights")
        assets[str(w.relative_to(TASK))] = entry["sha256"]
    return assets


def bind():
    assets = identity()
    data = {"name": ALIAS, "rules": {"epsilon": .008, "direct_fraction": 1 / 3, "always": True}, "assets": assets}
    if FROZEN.is_file():
        prior = read(FROZEN)
        if {k: v for k, v in prior.items() if k != "registered_utc"} != data:
            raise ValueError("The unsigned geometry was not used in preregistration")
    else:
        data["registered_utc"] = datetime.now(timezone.utc).isoformat()
        unchanged(FROZEN, data)
    plugin = Path(__file__).resolve()
    unchanged(HOME / "hug-entry.json", {"kind": "custom", "method": ALIAS, "plugin": str(plugin), "plugin_sha256": digest(plugin),
                                       "weights": str(FROZEN), "weights_sha256": digest(FROZEN)})


class Readout:
    def __init__(self, checkpoint):
        self.mode = "same-epsilon-ungated"
        data = read(checkpoint)
        if data["name"] != ALIAS or data["assets"] != identity():
            raise ValueError("The shared model or frozen external readout changed")
        spec = spec_from_file_location("edge_g2_hug_bundle", PACKAGE / "predict.py")
        api = module_from_spec(spec)
        spec.loader.exec_module(api)
        self.bundle, self.core = api.load_policy(), api.core

    @torch.inference_mode()
    def details(self, z, query, aux):
        obs = self.bundle.observations(z, query, aux)
        proposals, logits = self.bundle.proposals(*obs)
        heads = torch.stack([h(*obs) for h in self.bundle.direct], 1)
        mean = self.core.decode(self.core.encode(heads).mean(1))
        plans, scores = torch.cat((proposals, mean[:, None]), dim=1).numpy(), logits.sigmoid().numpy()
        options, gate, _, slot, winner = commands(plans, scores)
        options.update(predict_batch(plans, scores, ["hard-behavior", "drivor-mean"]))
        return {"options": options, "gate": gate, "slot": slot, "winner": winner}

    def __call__(self, z, query, aux):
        return torch.from_numpy(self.details(z, query, aux)["options"][self.mode])


def load_policy(checkpoint_path=FROZEN, device=None):
    return Readout(checkpoint_path)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action", choices=("bind",))
    arg.parse_args()
    bind()
