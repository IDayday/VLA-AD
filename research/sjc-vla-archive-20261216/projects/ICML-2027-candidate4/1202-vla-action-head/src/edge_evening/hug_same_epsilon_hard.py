"""Run the exact epsilon-matched hard comparator with the native HUGSIM controller."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import torch


TASK = Path(__file__).resolve().parents[2]
POLICIES = TASK / "runtime/edge-evening/policies"
ALIAS = "local-same-epsilon-hard"
SOURCE = POLICIES / "local-same-epsilon-ungated/isolated/policy.json"
PROGRAM = Path(__file__).with_name("hug_fixed_readout.py")
HOME = POLICIES / ALIAS
CONTROLLER = "corrected_heading_v1"


class HardReadout:
    def __init__(self, weights):
        import hashlib
        import json

        d = json.loads(Path(weights).read_bytes())
        for k in ("source", "program"):
            file = TASK / d[k]["path"]
            if hashlib.sha256(file.read_bytes()).hexdigest() != d[k]["sha256"]:
                raise ValueError("Changed original epsilon-matched candidate identity")
        if d["rule"] != "same-epsilon-hard" or d["epsilon"] != .008:
            raise ValueError("Expected the exact hard action comparator")
        spec = spec_from_file_location("frozen_local_hug_policy", TASK / d["program"]["path"])
        plugin = module_from_spec(spec)
        spec.loader.exec_module(plugin)
        self.same = plugin.load_policy(TASK / d["source"]["path"])

    @torch.inference_mode()
    def __call__(self, z, query, aux):
        return torch.from_numpy(self.same.details(z, query, aux)["options"]["same-epsilon-hard"])


def load_policy(checkpoint_path, device=None):
    return HardReadout(checkpoint_path)


def bind():
    from transfer_new import digest, unchanged
    from hug_fixed_readout import read

    base = read(SOURCE.parent / "hug-entry.json")
    if base["weights_sha256"] != digest(SOURCE) or base["plugin_sha256"] != digest(PROGRAM):
        raise ValueError("The accepted ungated actor identity changed")
    files={k:{"path":str(p.relative_to(TASK)),"sha256":digest(p)} for k,p in (("program",PROGRAM),("source",SOURCE))}
    weights=HOME/"policy.json"
    unchanged(weights,{**files,"rule":"same-epsilon-hard","epsilon":.008})
    plugin=Path(__file__).resolve()
    unchanged(HOME/"hug-entry.json",{"kind":"custom","method":ALIAS,"plugin":str(plugin),"plugin_sha256":digest(plugin),
                                     "weights":str(weights),"weights_sha256":digest(weights)})


def main():
    import hug

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("launch","worker")); p.add_argument("controller",choices=(CONTROLLER,))
    p.add_argument("arm",choices=(ALIAS,)); p.add_argument("stage",choices=("smoke","full")); p.add_argument("--rank",type=int,default=0)
    args=p.parse_args()
    bind()
    with patch.object(hug,"__file__",str(Path(__file__).resolve())):
        (hug.launch if args.action=="launch" else hug.work)(args)


if __name__=="__main__":
    main()
