"""Register one controlled closed-loop follow-up after the already fixed HUG pair."""

from dispatch import A, B, submit
from hug_locomotion import ALIAS


CONTROLLER = "corrected_heading_v1"
MENU = "runtime/edge-evening/policies/" + ALIAS
RUN = "src/edge_evening/hug_locomotion_runner.py"
ACCEPT = "src/edge_evening/hug_locomotion_accept.py"
RECENT = "runtime/edge-evening/hugsim/" + CONTROLLER
OUT = RECENT + "/" + ALIAS
STUDY = "runtime/edge-local-locomotion"


if __name__ == "__main__":
    submit("hug-signed-longitudinal-one-followup", B, 16, 80, 345, -12,
           [f"{RECENT}/{a}/full/complete.json" for a in ("local-nominee","local-hard-behavior","local-same-epsilon-ungated")]
           + [STUDY+"/paired.json", MENU+"/heldout-parity.json", MENU+"/hug-entry.json", OUT+"/smoke/complete.json"],
           [RUN, "src/edge_evening/hug_locomotion.py", "src/edge_evening/hug_fixed_readout.py", "src/edge_evening/hug.py",
            "src/edge_hugsim/run.py", "src/edge_hugsim/actor.py", STUDY+"/deployment/physical_primitives.py"],
           [RUN,"launch",CONTROLLER,ALIAS,"full"])
    submit("hug-signed-longitudinal-one-accept", A,0,10,18,-24,[OUT+"/full/complete.json"],
           [ACCEPT,"src/edge_evening/hug_pairs.py","src/edge_evening/hug_locomotion.py"],[ACCEPT])
