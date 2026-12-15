"""Join the fallback A's only full HUG run to its real NAVSIM and Waymo evidence."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from anchor_explore import digest, read, unchanged
from bc_expand import bind
from hug_panel_replication import paired
from hug_same_hardware_controls import A_NAME, A_PACKAGE, ROOT, RUNTIME, fitted, register
from hug_search import episode


def report():
    lock = register()
    path = RUNTIME / A_NAME / "full"
    accepted = path / "complete.json"
    outcome = read(accepted)
    native = (outcome["scenes"],outcome["reconstructions"],outcome["devices"],outcome["controller"])
    if native != (436,81,16,fitted.CONTROLLER) or outcome["protocol_sha256"]!=digest(path/"protocol.json"):
        raise ValueError("The exact fallback A must finish all corrected-heading episodes")
    rows = read(Path(lock["population"]["path"]))
    arms = (A_NAME, fitted.B, "expert")
    populations = defaultdict(list)
    for row in rows:
        populations["full"].append(row["scenario_id"])
        populations[row["dataset"]].append(row["scenario_id"])
    per_case = {k:dict(episode(RUNTIME/k/"full/episodes"/k/t/"accepted.json") for t in populations["full"]) for k in arms}
    evaluation = {name:{"scenes":len(ids),
                        "A":{m:float(np.mean([per_case[A_NAME][t]["metrics"][m] for t in ids]))
                             for m in ("hdscore","rc","pdms","nc","dac","ttc","c")},
                        "A_minus":{x:paired(per_case,A_NAME,x,ids) for x in arms[1:]}} for name,ids in populations.items()}
    frozen = A_PACKAGE/"evidence.json"
    associated = read(frozen)
    unchanged(ROOT/"fallback-A"/"full-native-transfer.json",{"HUG":bind(accepted),"controlled_motion_benchmarks":bind(frozen),
              "A_NAVTEST":associated["NAVTEST"],"A_Waymo":associated["Waymo"],"A_NavHard":associated["NavHard"],
              "other_native_signatures":{k:bind(RUNTIME/k/"full/complete.json") for k in arms[1:]},
              "same_observation_protocol":fitted.CONTROLLER,"all_closed_loop_rows":evaluation,
              "distinct_physical_nodes_and_different_weights_in_comparison":True,"one_predeclared_run_no_HUG_selection":True})
    print(evaluation["full"],flush=True)


if __name__ == "__main__":
    report()
