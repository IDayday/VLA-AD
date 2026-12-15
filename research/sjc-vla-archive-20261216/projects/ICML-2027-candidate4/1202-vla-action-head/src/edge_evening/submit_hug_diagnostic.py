"""Run the ungated full comparator and its registered post-rollout diagnostics."""

from dispatch import A, B, submit


CONTROLLER = "corrected_heading_v1"
HUG = "src/edge_evening/hug.py"
AUDIT = "src/edge_evening/hug_control_audit.py"
SELECT = "src/edge_evening/hug_counterfactual.py"
RECENT = "runtime/edge-evening"
HISTORY = RECENT + "/hugsim/" + CONTROLLER
PRIMARY = HISTORY + "/local-nominee/full/complete.json"
HARD = HISTORY + "/local-hard-behavior/full/complete.json"
ARM = "local-same-epsilon-ungated"
BIND = RECENT + "/policies/" + ARM
RESULT = RECENT + "/hug-control-diagnostic"


if __name__ == "__main__":
    submit("hug-same-epsilon-ungated-corrected-full", B, 16, 80, 345, -15,
           [PRIMARY, HARD, BIND + "/hug-entry.json", BIND + "/held-out-parity.json", HISTORY + "/" + ARM + "/smoke/complete.json"],
           [HUG, "src/edge_hugsim/run.py", "src/edge_hugsim/actor.py", "src/edge_hugsim/proposal_followup.py", "src/edge_evening/hug_ungated.py",
            "src/edge_evening/local_controls.py", "delivery/edge-g2-94-92/predict.py", "delivery/edge-g2-94-92/edge_g2_core.py"],
           [HUG, "launch", CONTROLLER, ARM, "full"])
    for name, node in (("local-hard-behavior", A), (ARM, B), ("winner", A), ("world-point-v2", B), ("compact-nominee", A)):
        submit("hug-control-audit-" + name, node, 0, 10, 18, -24, [PRIMARY, HISTORY + "/" + name + "/full/complete.json"],
               [AUDIT, "src/edge_evening/hug_pairs.py"], [AUDIT, name])
    submit("hug-registered-divergence-selection", A, 0, 2, 8, -25, [RESULT + "/paired-local-hard-behavior.json"],
           [SELECT, AUDIT, "src/edge_evening/hug_ungated.py", "src/edge_evening/hug_cf_actor.py", HUG], [SELECT, "select"])
