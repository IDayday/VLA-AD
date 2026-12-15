"""Freeze and launch full G2 HUGSIM using checked weights and local input bindings."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from contract import EDGE, HERE, TASK, file_ref, protocol, read, sha
from run import output_path
from transfer_contract import write_json


def g2_identity():
    sys.path.insert(0, str(EDGE))
    from sft_contract import sft_identity
    return sft_identity(verify_weights=True)


def local_file(value):
    path = Path(value).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(TASK):
        raise ValueError(f"Frozen custom policy source belongs to this task: {value}")
    return path


def bind_custom(value, run):
    manifest = read(local_file(value))
    if (manifest["status"] != "CUSTOM_HUGSIM_POLICY_FROZEN_FROM_INTERNAL_DESIGN"
            or manifest["full_design_freeze_sha256"] != run["full_design_freeze_sha256"]):
        raise ValueError("Custom head needs an independent frozen internal selection")
    entries = {}
    for name in ("plugin", "weights", "selection_evidence"):
        path = local_file(manifest[name])
        if sha(path) != manifest[name + "_sha256"]:
            raise ValueError(f"Frozen custom policy dependency changed: {path}")
        entries[name], entries[name + "_sha256"] = str(path), manifest[name + "_sha256"]
    return {"kind": "custom", "method": manifest["method"], **entries}


def prepare(root, custom):
    manifest = protocol(False)
    manifest["native_g2_identity"] = g2_identity()
    extra = [file_ref(HERE / "formal.py"), file_ref(HERE / "run.sh"),
             file_ref(TASK / "research/edge-hugsim-freeze.md")]
    manifest["sources"] += extra + manifest["asset_audit"]["bound_sources"]
    if custom:
        manifest["models"]["main"] = bind_custom(custom, manifest)
        manifest["sources"] += [file_ref(custom), file_ref(Path(manifest["models"]["main"]["plugin"])),
                                file_ref(Path(manifest["models"]["main"]["selection_evidence"]))]
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "protocol.json", manifest)
    return manifest


def launch(root):
    manifest = read(root / "protocol.json")
    if manifest["engineering"] or manifest["native_g2_identity"] != g2_identity():
        raise ValueError("The frozen full-scene G2 expert binding did not verify")
    subprocess.run(["bash", str(HERE / "run.sh"), "launch", "--out", str(root)], cwd=TASK, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "launch"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--custom", type=Path, help="Internal DESIGN-locked custom main-head manifest")
    args = parser.parse_args()
    out = output_path(args.out)
    if args.phase == "prepare":
        evidence = prepare(out, args.custom)
        print(json.dumps({"scenarios": evidence["num_scenarios"], "models": evidence["models"],
                          "protocol_sha256": sha(out / "protocol.json")}, sort_keys=True), flush=True)
    else:
        launch(out)
