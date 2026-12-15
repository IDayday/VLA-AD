"""Independently replay the exact two-role 93-point fallback on all three populations."""

import argparse

from anchor_explore import read, unchanged
from bc_expand import bind
from human_final_shared_release import verify_population
from human_floor_pair import A, OUT
from navhard_selector_actor import checked


def evaluate(split):
    doc = read(OUT / "exact-model-evidence.json")
    model_path = checked(doc["models"])
    contract = read(model_path)
    raw = doc["official"]
    local = {}
    for role, settings in raw.items():
        hug = settings["HUG_primary"] if role == "A" else settings["HUG"]
        entry = read(checked(hug["protocol"]))["models"][contract["roles"][role]]
        weights = bind(checked({"path": entry["weights"], "sha256": entry["weights_sha256"]}))
        if role == "A":
            if settings["model"] != A:
                raise ValueError("Exact historical joint A required")
            score = checked(settings["Waymo_native"])
            predicted = checked(read(score)["predictions"])
            waymo = {"native": bind(score), "forecast": bind(predicted), "features": read(predicted)["paired_feature_manifest"]}
            local[role] = {"exact_policy": weights, "NAVTEST_v1": settings["NAVTEST_v1"], "Waymo": waymo}
        else:
            local[role] = {"exact_policy": weights, "NAVTEST_v1": settings["native"]["v1"],
                           "NavHard": settings["native"]["navhard"], "Waymo": settings["Waymo"]}
    verify_population(OUT, split, contract, local)


def complete():
    document = OUT / "exact-model-evidence.json"
    initial = read(document)
    checks = {}
    for split, n, roles in (("test", 12146, {"A", "B"}), ("navhard", 5912, {"B"}), ("wod", 479, {"A", "B"})):
        out = OUT / ("parity-" + split + ".json")
        proof = read(out)
        if (proof["real_observations"] != n or proof["config"] != initial["models"] or set(proof["roles"]) != roles
                or any(v["changed_commands"] != 0 or v["max_abs_m_or_rad"] != 0. for v in proof["roles"].values())):
            raise ValueError("Required independent role and real input replay is incomplete")
        checks[split] = bind(out)
    unchanged(OUT / "independent-all-model-parity.json", {"unchanged_fallback": bind(document), "proofs": checks,
              "actual_role_replays": {"NAVTEST": "A+B all 12,146", "NavHard": "B all 5,912", "Waymo": "A+B all 479"},
              "exact_same_original_native_outputs": True})
    print(OUT / "independent-all-model-parity.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("TEST", "NAVHARD", "WOD", "complete"))
    stage = parser.parse_args().stage
    if stage == "complete":
        complete()
    else:
        evaluate(stage)
