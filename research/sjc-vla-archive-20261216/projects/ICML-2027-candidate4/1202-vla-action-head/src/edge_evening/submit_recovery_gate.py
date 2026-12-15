"""Run the two matched source gates while reusing the registered paired observations."""

from dispatch import A, B, submit


SCRIPT = "src/edge_evening/recovery_gate.py"
ROOT = "runtime/edge-recovery-gate"
CODE = [SCRIPT, "src/edge_evening/dispatch.py", "src/edge_evening/local_controls.py",
        "src/edge_recovery/source_program.py", "src/edge_student/model.py", "delivery/edge-g2-94-92/predict.py",
        "delivery/edge-g2-94-92/edge_g2_core.py"]


if __name__ == "__main__":
    for role, node in (("fit", B), ("design", B), ("confirm", A)):
        submit("recovery-gate-" + role, node, 0, 10, 18, -23,
               [ROOT + "/preregistered.json", f"runtime/edge-source-recovery/captures/{role}/complete.json"], CODE,
               [SCRIPT, "capture", "--role", role])
    submit("recovery-gate-train", B, 0, 4, 12, -25, [ROOT + "/source/fit/complete.json"], CODE, [SCRIPT, "fit"])
    submit("recovery-gate-calibrate", B, 0, 4, 12, -25, [ROOT + "/trained/trained.json", ROOT + "/source/design/complete.json"],
           CODE, [SCRIPT, "calibrate"])
    submit("recovery-gate-confirm-c", A, 0, 4, 12, -25, [ROOT + "/frozen-policy.json", ROOT + "/source/confirm/complete.json"],
           CODE, [SCRIPT, "confirm"])
