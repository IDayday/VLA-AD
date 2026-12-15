"""Run the complete source audit and matched native geometry panel on spare CPU."""

from dispatch import A, B, submit
from local_locomotion import PARTS, ROOT, TASK
from transfer_new import read


CODE = "src/edge_evening/local_locomotion.py"
R = str(ROOT.relative_to(TASK))
DEPENDENCIES = [CODE, "src/edge_evening/physical.py", "src/edge_evening/hug_fixed_readout.py", "src/edge_evening/local_native.py",
                "src/edge_evening/source_sequence_score.py", "src/edge_full_controls/features.py", "src/score_policies.py",
                "src/score_navsim.py", "src/score_candidates.py"]


if __name__ == "__main__":
    for part in range(PARTS):
        submit(f"local-locomotion-source-a-{part}", (A,B)[part%2], 0, 10, 22, -23, [R+"/freeze.json"],
               DEPENDENCIES, [CODE, "A", "--part", str(part)])
    parts = [f"{R}/A/part-{part}.json" for part in range(PARTS)]
    submit("local-locomotion-audit-a", B, 0, 4, 12, -26, parts, DEPENDENCIES, [CODE, "A-combine"])
    if read(ROOT/"source-support.json")["status"] == "SOURCE_ACTION_SUPPORT_DESIGN_CONFIRM":
        receipts = []
        for role, node in (("design", B), ("confirm", A)):
            folder = f"{R}/evaluations/{role}"
            args = ["--split",role]
            submit(f"local-locomotion-{role}", node, 0, 6, 16, -25, [R+"/source-support.json"],
                   DEPENDENCIES, [CODE, "export", *args])
            for protocol, worker in (("v1", A), ("v2", B)):
                submit(f"local-locomotion-{role}-{protocol}", worker, 0, 24, 150, -24,
                       [folder+"/exports.json"], DEPENDENCIES, [CODE, "score", *args, "--protocol",protocol])
                receipts.append(folder + f"/{protocol}-verified.json")
        submit("local-locomotion-pair", B, 0, 4, 20, -26, receipts, DEPENDENCIES, [CODE, "pair"])
