"""Use existing teacher weights and source states without a new accelerator run."""

from dispatch import A, B, submit


PROGRAM = "src/edge_evening/matched_teacher_reference.py"
HOME = "runtime/edge-matched-teacher-reference"
BIND = HOME + "/source-freeze.json"
CODE = [PROGRAM, "src/edge_evening/local_consensus.py", "src/edge_evening/hug_fixed_readout.py",
        "src/edge_evening/local_native.py", "src/edge_evening/source_sequence_score.py", "src/score_policies.py", "src/score_navsim.py",
        "src/edge_full_controls/features.py", "delivery/edge-g2-94-92/predict.py", "delivery/edge-g2-94-92/edge_g2_core.py"]


if __name__ == "__main__":
    submit("matched-teacher-reference-A", A, 0, 10, 22, -23, [BIND], CODE, [PROGRAM,"A"])
    for role, node in (("fit", B), ("design", B), ("confirm", A)):
        submit("matched-teacher-offset-"+role,node,0,10,22,-23,
               [BIND,f"runtime/edge-source-recovery/captures/{role}/complete.json"],CODE,[PROGRAM,"offset","--split",role])
    for role,node in (("design", B),("confirm",A)):
        start = [BIND] if role=="design" else [BIND,HOME+"/frozen-B.json"]
        folder = HOME + "/evaluations/" + role
        opts = ["--split",role]
        submit("matched-teacher-reference-"+role,node,0,12,27,-23,start,CODE,[PROGRAM,"export",*opts])
        for protocol,worker in (("v1",A),("v2",B)):
            submit(f"matched-teacher-reference-{role}-{protocol}",worker,0,24,155,-24,[folder+"/exports.json"],
                   CODE,[PROGRAM,"score",*opts,"--protocol",protocol])
        submit("matched-teacher-reference-"+role+"-pair",node,0,5,20,-25,
               [folder+"/"+v+"-verified.json" for v in ("v1","v2")],CODE,[PROGRAM,"pair",*opts])
