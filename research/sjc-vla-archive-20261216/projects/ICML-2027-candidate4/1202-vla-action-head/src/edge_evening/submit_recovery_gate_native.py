"""Submit a native replay only when the fixed source C criterion has passed."""

import argparse

from dispatch import A, B, submit
from recovery_gate_native import admitted, ROOT, TASK
from transfer_new import digest, read, unchanged


DIRECTORY = str(ROOT.relative_to(TASK))
SOURCE_RESULT = DIRECTORY + "/source-paired.json"
SCRIPT = "src/edge_evening/recovery_gate_native.py"
THIS = "src/edge_evening/submit_recovery_gate_native.py"
CODE = [SCRIPT, THIS, "src/edge_evening/recovery_gate.py", "src/edge_evening/official.py", "src/edge_evening/recovery_matched_pairs.py",
        "src/edge_evening/dispatch.py", "src/score_policies.py", "src/score_navsim.py"]


def launch():
    source = TASK / SOURCE_RESULT
    receipt = read(source)
    if receipt["status"] == "SOURCE_GATE_STOPPED":
        unchanged(ROOT / "native-dispatch.json", {"status": "STOPPED_WITH_SOURCE_RESULTS", "source": digest(source)})
        return
    admitted()
    jobs = []
    for split, node, variants in (("TEST", B, (("v1", A), ("v2", B))), ("NAVHARD", A, (("navhard", B),))):
        key = "recovery-gate-native-" + split.lower()
        folder = f"{DIRECTORY}/official/{split}"
        submit(key + "-export", node, 0, 5, 16, -25, [SOURCE_RESULT], CODE, [SCRIPT, "export", split])
        jobs.append(key + "-export")
        for protocol, worker in variants:
            submit(key + "-" + protocol, worker, 0, 24, 150, -24, [folder + "/exports.json"], CODE,
                   [SCRIPT, "score", split, "--protocol", protocol])
            jobs.append(key + "-" + protocol)
        submit(key + "-pair", node, 0, 4, 24, -29, [folder + "/" + v + "-verified.json" for v, _ in variants],
               CODE, [SCRIPT, "pair", split])
        jobs.append(key + "-pair")
    unchanged(ROOT / "native-dispatch.json", {"status": "REGISTERED_AFTER_POSITIVE_SOURCE_C", "source": digest(source),
                                              "jobs": ["c4-e4-" + k for k in jobs]})


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action", choices=("register", "launch"))
    if arg.parse_args().action == "register":
        submit("recovery-gate-native-decision", A, 0, 2, 8, -26, [SOURCE_RESULT], CODE, [THIS, "launch"])
    else:
        launch()
