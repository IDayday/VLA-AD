"""Expose the frozen HUGSIM protocol as a filesystem dependency for the public queue."""

import argparse
from pathlib import Path

from contract import FULL_FREEZE, read, sha
from formal import g2_identity, launch, prepare
from run import output_path
from transfer_contract import write_json


READY = "FULL_G2_HUGSIM_PROTOCOL_FROZEN"
COMPLETE = "HUGSIM_STRICT_S0_PAIRED_NATIVE_COMPLETE"


def bind(root):
    plan = root / "protocol.json"
    if plan.is_file():
        protocol = read(plan)
        if protocol["native_g2_identity"] != g2_identity():
            raise ValueError("Existing protocol has a different native G2 checkpoint")
    else:
        protocol = prepare(root, custom=None)
    freeze = sha(FULL_FREEZE)
    if protocol["engineering"] or protocol["full_design_freeze_sha256"] != freeze:
        raise ValueError("Existing HUGSIM protocol has a different TRAIN decision")
    write_json(root / "frozen-ready.json", {"status": READY, "protocol_sha256": sha(plan),
                                           "full_design_freeze_sha256": freeze})


def verify_and_run(root):
    protocol = sha(root / "protocol.json")
    ready = read(root / "frozen-ready.json")
    if (ready["status"] != READY or ready["protocol_sha256"] != protocol
            or ready["full_design_freeze_sha256"] != sha(FULL_FREEZE)):
        raise ValueError("HUGSIM launch and frozen policy bindings differ")
    complete = root / "complete.json"
    if complete.is_file():
        proof = read(complete)
        if proof["status"] != COMPLETE or proof["protocol_sha256"] != protocol:
            raise ValueError("Existing HUGSIM evaluation is different")
        return
    launch(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "launch"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (bind if args.phase == "prepare" else verify_and_run)(output_path(args.out))
