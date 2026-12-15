"""Freeze the formal re-ranking rule before opening any development score."""

import argparse

from credit_inertia import DEV, EVIDENCE, GRID, MODES, SPECS, TASK, identity, publish, read


RULE = EVIDENCE / "formal-rule.json"
SELECTED = EVIDENCE / "formal-weights.json"
DEV_SCORE = EVIDENCE / "TUNE-dev-selection.json"
HARD = TASK.parents[1] / "ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/NAVHARD_CASES.json"
CONFIRM = TASK / "evidence/native/tune-panels/confirmation.json"


def protocol():
    return {
        "status": "PASS", "source": "one frozen spatial_vlm-projected-ensemble K64 observation menu",
        "beta_grid": list(GRID), "methods": list(MODES), "only_selection_split": "TUNE-dev (1577 scenes)",
        "primary_metric": "official v2.2 ePDMS", "ordering": "maximum ePDMS then smallest beta, per method",
        "minimum_relative_pdms": -0.001, "minimum_relative_noec": -0.001,
        "baseline_and_fallback": "beta zero and same fixed unmodified K64 argmax",
        "tie_epsilon": 1e-12,
        "panels": {
            "TUNE-confirmation": {"size": 15859, "manifest_sha256": identity(CONFIRM), "versions": ["v1.1", "v2.2"]},
            "TEST": {"size": 12146, "manifest_sha256": identity(TASK / "cache/vlm-manifests/TEST.json"),
                     "versions": ["v1.1", "v2.2"]},
            "NAVHARD": {"size": 5912, "groups": 225, "manifest_sha256": identity(HARD), "versions": ["v2.2"]},
        },
        "selector_code_sha256": identity(TASK / "src/credit_inertia_select.py"),
        "dev_manifest_sha256": identity(DEV), "weights_source_sha256": identity(SPECS),
        "same_observation_methods": ["history-previous-vla", "history-ctra"],
        "strong_stateless_baseline": "strongest eligible method among history-previous-vla and history-ctra on TUNE-dev only",
        "stateful_control": "online-memory: separately reported, with reset at observation or branch boundaries",
        "native_reporting": "PDMS, noEC, ePDMS, EC, NC, DAC, TTC, ego progress, brake and distance, paired component changes",
        "navhard_reporting": "official weighted two-stage and 225 paired groups; v2.2 only",
        "navhard_strict_predecessor": "must be the t−0.5 tick within the request's own valid four-frame history; no fabricated prior plan",
        "navhard_state_memory": "only issued previous actions within one verified branch and current history; no cross-branch memory",
        "result_access": "seal official target score receipts; open only on the project owner's instruction",
    }


def select():
    registered = read(RULE)
    if registered != protocol():
        raise RuntimeError("Formal rule changed after registration")
    summary = read(DEV_SCORE)
    source = EVIDENCE / "registration.json"
    if (summary["status"], summary["scope"], summary["registration_sha256"]) != ("PASS", "TUNE-dev", identity(source)):
        raise RuntimeError("Only accepted original development results can yield formal beta")
    from credit_inertia_predict import BETA_NAMES

    base = summary["scores"]["base"]["all"]
    if base["observations"] != 1577:
        raise RuntimeError("The full registered dev panel is required")
    policies = {}
    for mode in MODES:
        considered = [(beta, f"{mode}-{label}" if beta else "base") for beta, label in zip(GRID, BETA_NAMES, strict=True)]
        eligible = []
        for beta, name in considered:
            metrics = summary["scores"][name]["all"]
            if metrics["observations"] != 1577:
                raise RuntimeError("A development policy has incomplete coverage")
            if (metrics["pdms"] >= base["pdms"] + registered["minimum_relative_pdms"] - 1e-12 and
                    metrics["noec"] >= base["noec"] + registered["minimum_relative_noec"] - 1e-12):
                eligible.append((beta, name, metrics["epdms"]))
        best = max(value for _, _, value in eligible)
        beta, name, quality = min(item for item in eligible if item[2] >= best - registered["tie_epsilon"])
        policies[mode] = {"beta": beta, "development_policy": name, "eligible": len(eligible), "dev_epdms": quality}
    independent = registered["same_observation_methods"]
    top = max(policies[mode]["dev_epdms"] for mode in independent)
    strongest = min((mode for mode in independent if policies[mode]["dev_epdms"] >= top - registered["tie_epsilon"]),
                    key=lambda mode: (policies[mode]["beta"], mode))
    publish(SELECTED, {"status": "PASS", "rule_sha256": identity(RULE), "dev_only_source_sha256": identity(DEV_SCORE),
                       "policies": policies, "strongest_stateless": strongest})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "select"))
    args = parser.parse_args()
    if args.phase == "register":
        publish(RULE, protocol())
    else:
        select()
