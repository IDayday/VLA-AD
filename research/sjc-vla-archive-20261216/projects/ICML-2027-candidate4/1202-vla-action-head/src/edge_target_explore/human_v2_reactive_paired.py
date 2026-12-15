"""Pair the five exact v2-only actors with the fixed A and B across three official protocols."""

from pathlib import Path

import numpy as np
import pandas as pd

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import array, bind
import human_anchor_alpha as pairing
from human_same_anchor_study import ROOT as A_ROOT
from human_v2_reactive import FULL, HARD, HOME, LOW, ORIGINAL
from navhard_selector_fit import intervals

A = "e10-a00"
B = "proposal-ensemble-se2-mean"
FIXED = "v2-e40-a00"


def encoded(prior, plan):
    receipts = {arm: {} for arm in (*ORIGINAL, LOW, FULL, A, B)}
    for arm in ORIGINAL:
        case = prior["original_v1_and_NavHard"][arm]
        receipts[arm].update({"v1": case["v1"]["native"], "navhard": case["NavHard"]["native"],
                             "v2": bind(HOME / "fixed-hard-v2/complete.json")})
    for arm in (LOW, FULL):
        case = plan["exact_roles"][arm]
        receipts[arm].update({"v1": case["v1_receipt"], "v2": case["v2_receipt"], "navhard": case["NavHard_receipt"]})
    for name, file in (("v1", A_ROOT / "initial/TEST/v1/complete.json"),
                       ("v2", A_ROOT / "selected-transfer/v2/complete.json"),
                       ("navhard", A_ROOT / "initial/NAVHARD/navhard/complete.json")):
        receipts[A][name] = bind(file)
    receipts[B] = pairing.prepare()["past"][B]
    if plan["exact_roles"][HARD]["NavHard_receipt"] != receipts[FIXED]["navhard"]:
        raise ValueError("Nomination did not reuse the originally executed hard command")
    return receipts


def verify_per_scene(receipt, arm, protocol):
    p = TASK / receipt["path"]
    if bind(p) != receipt:
        raise ValueError("A frozen actual native score artifact has changed")
    stamp = read(p)
    forecast = stamp["predictions"][arm]
    if digest(Path(forecast["file"])) != forecast["sha256"] or not stamp["full_split_covered"] or stamp["protocol"] != protocol:
        raise ValueError("Native output did not bind a real complete matching benchmark prediction")
    csv = p.parent / arm / "per-scene.csv.gz"
    case = stamp["models"][arm]
    if digest(csv) != case["files_sha256"][csv.name]:
        raise ValueError("The official per-request observations changed")
    table = pd.read_csv(csv, dtype={"token": str}).set_index("token")
    return stamp, case, table, bind(csv)


def main():
    old = HOME / "hard-v2-accepted.json"
    selected = HOME / "selection.json"
    registered = encoded(read(old), read(selected))
    sources, values, test_sha, native_values = {}, {}, {}, {}
    tokens = array("TEST", "token").astype(str)
    logs = array("TEST", "session").astype(str)
    if (len(tokens), len(set(tokens)), len(set(logs))) != (12146, 12146, 44):
        raise ValueError("Incompatible official NAVTEST recorded observations")
    for protocol in ("v1", "v2"):
        values[protocol] = {}
        for name, items in registered.items():
            stamp, metrics, table, evidence = verify_per_scene(items[protocol], name, protocol)
            if stamp["scenes"] != 12146 or not table.index.is_unique or set(table.index) != set(tokens):
                raise ValueError("The official NAVTEST actors have mismatched observation membership")
            cases = table.loc[tokens, "score"].to_numpy() * 100
            if not np.isclose(cases.mean(), metrics["value"], atol=1e-8, rtol=0):
                raise ValueError("The official native NAVTEST mean cannot be reconstructed")
            if protocol == "v2" and metrics["metric_counts"]["two_frame_extended_comfort"] != 10040:
                raise ValueError("Wrong complete native v2 EC coverage")
            test_sha.setdefault(name, {})[protocol] = stamp["predictions"][name]["sha256"]
            values[protocol][name] = cases
            sources.setdefault(name, {})[protocol] = evidence
            native_values.setdefault(name, {})[protocol] = float(cases.mean())
    if any(v["v1"] != v["v2"] for v in test_sha.values()):
        raise ValueError("Actual native v1 and v2 do not share an identical prediction")
    references = (A, B, FIXED)
    earlier = (*ORIGINAL, LOW, FULL)
    effects = {protocol: {arm: {ref: intervals(r[arm] - r[ref], logs) for ref in references if ref != arm}
                          for arm in earlier} for protocol, r in values.items()}
    pairing.ENDPOINTS = references
    pairing.MIDDLE = earlier
    paths = {name: TASK / doc["navhard"]["path"] for name, doc in registered.items()}
    for name, doc in registered.items():
        native, item, _, matrix = verify_per_scene(doc["navhard"], name, "navhard")
        if native["groups"] != 225 or native["scenes"] != 5912:
            raise ValueError("Wrong exact NavHard validation roster")
        native_values[name]["navhard"] = {key: item[key] for key in ("value", "stage1", "stage2")}
        sources[name]["navhard"] = matrix
    effects["navhard"] = pairing.paired_navhard(paths)
    for key in earlier:
        effects["navhard"][key].pop(key, None)
    unchanged(HOME / "paired-three-native-protocols.json", {"original_qualification": bind(old), "nomination": bind(selected),
              "all_prediction_receipts": registered, "all_native_outcome_matrices": sources,
              "same_NAVTEST_prediction_each_v1_and_v2": {name: entry["v1"] for name, entry in test_sha.items()},
              "native_values": native_values, "paired_differences": effects, "NAVTEST": {"frames": 12146, "recordings": 44, "v2_EC": 10040},
              "NavHard": {"requests": 5912, "groups": 225, "recordings": 34, "cross_frame_EC_retained": True}})
    print("paired actual native 44 recordings and 34 recordings", flush=True)


if __name__ == "__main__":
    main()
