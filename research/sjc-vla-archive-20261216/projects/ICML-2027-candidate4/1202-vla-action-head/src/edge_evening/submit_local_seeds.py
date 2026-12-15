"""Schedule this fixed readout experiment using the existing CPU allocations."""

from dispatch import A, B, submit


SCRIPT = "src/edge_evening/local_seed_robustness.py"
RUNTIME = "runtime/edge-local-consensus/seed-robustness"
CODE = [SCRIPT, "src/edge_evening/local_controls.py", "src/edge_evening/local_consensus.py",
        "src/edge_evening/credible_ties.py", "src/edge_evening/menu.py", "src/edge_proposals/model.py",
        "src/edge_student/model.py", "src/edge_proposals/full_eval.py", "src/edge_full_controls/features.py",
        "src/score_policies.py", "src/score_candidates.py", "src/score_navsim.py"]


if __name__ == "__main__":
    for split, export_node in (("TEST", B), ("confirm", A)):
        tag = "local-seeds-" + split.lower()
        base = RUNTIME + "/" + split
        args = ["--split", split]
        submit(tag + "-export", export_node, 0, 12, 34, -22, [RUNTIME + "/frozen-policy.json"], CODE, [SCRIPT, "export", *args])
        for version, node in (("v1", A), ("v2", B)):
            submit(tag + "-" + version, node, 0, 24, 155, -23, [base + "/exports.json"], CODE,
                   [SCRIPT, "score", *args, "--protocol", version])
        submit(tag + "-pair", export_node, 0, 4, 20, -30, [base + "/v1-verified.json", base + "/v2-verified.json"], CODE,
               [SCRIPT, "pair", *args])
