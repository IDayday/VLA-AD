"""Open a completed formal panel and preserve its reproducibility and paired score ledger."""

import argparse
from datetime import UTC, datetime
import sys

import numpy as np

from credit_inertia import EVIDENCE, TASK, identity, publish, read
from credit_inertia_formal_data import SCOPES, SELECTED, locked, population
from credit_inertia_formal_predict import POLICIES
from credit_inertia_formal_report import ROOT, verify_table


LABELS = {
    "base": "current K64 argmax, beta zero",
    "history-ctra": "strict current four-frame request, physical reference",
    "history-previous-vla": "strict current four-frame request, reconstructed prior VLA",
    "online-memory": "online branch-local previous plan memory",
}


def rename(policies):
    return {policy: {key: {
        "absolute": value["arm"], "beta0": value["IL"], "delta": value["difference"],
        "ci95": value["ci95"], "eligible": value["eligible"],
        "valid_bootstrap_draws": value["valid_bootstrap_draws"],
    } for key, value in metrics.items()} for policy, metrics in policies.items()}


def additional_components(scope, tokens, rows, versions):
    sys.path.insert(0, str(TASK / "src/native"))
    import score
    from paired_native import contrasts, groups

    directory = ROOT / scope
    base_split = scope.split("-")[0]
    is_hard = base_split == "NAVHARD"
    if is_hard:
        _, mapping, _ = score.population("NAVHARD", "v2.2")
        clusters = [f"{a}/{b}" for a, b in mapping]
    else:
        clusters = [row["session"] for row in rows]
    output = {}
    for version in versions:
        fields = score.V2_FIELDS if version == "v2.2" else score.V1_FIELDS
        table, refs = verify_table(directory / version, base_split, version, tokens, fields, is_hard)
        if is_hard:
            names = (*fields, "score_stage_one", "score_stage_two")
            matrix = {name: groups(table[name], mapping, fields) for name in POLICIES}
            for item in refs:
                observed = matrix[item["name"]][:, :len(fields)].mean(axis=0)
                expected = [item["expected"]["weighted_metrics"][name] for name in fields]
                np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
        else:
            names = fields
            matrix = {name: table[name][list(fields)].to_numpy() for name in POLICIES}
        comparisons = {name: contrasts([matrix[name]], [matrix["base"]], clusters, names, 10000, 20261202)
                       for name in POLICIES[1:]}
        baseline = {key: float(np.nanmean(matrix["base"][:, j])) if np.isfinite(matrix["base"][:, j]).any() else None
                    for j, key in enumerate(names)}
        output[version] = {"beta0": baseline, "policy_minus_beta0": rename(comparisons)}
    return output


def unseal(scope):
    rule, weights = locked()
    root = ROOT / scope
    receipt_path = root / "COMPLETE.json"
    receipt = read(receipt_path)
    report_path = root / "SEALED-REPORT.json"
    stamp = {"scope": scope, "report_sha256": identity(report_path), "completion_sha256": identity(receipt_path),
             "weights_sha256": identity(SELECTED)}
    expected = rule["panels"][scope]
    if (receipt["status"], receipt["scope"], receipt["observations"], receipt["report_sha256"],
            receipt["formal_weights_sha256"], receipt["policies"]) != (
            "PASS", scope, expected["size"], stamp["report_sha256"], stamp["weights_sha256"], list(POLICIES),
    ):
        raise RuntimeError("Incomplete or changed native result envelope")
    if scope == "NAVHARD" and receipt["groups"] != expected["groups"]:
        raise RuntimeError("Partial NavHard coverage cannot be opened")
    if scope != "TUNE-confirmation":
        verified_confirmation = EVIDENCE / "opened-TUNE-confirmation.json"
        if not verified_confirmation.is_file() or read(verified_confirmation)["stamp"]["weights_sha256"] != stamp["weights_sha256"]:
            raise RuntimeError("The shared frozen confirmation must open first")
    output = EVIDENCE / f"opened-{scope}.json"
    if output.is_file():
        if read(output)["stamp"] != stamp:
            raise RuntimeError("The recorded unseal is bound to a different file")
        print(f"{scope} unseal already recorded", flush=True)
        return
    operation = EVIDENCE / f"unseal-{scope}.json"
    if operation.is_file():
        material = read(operation)
        if material["stamp"] != stamp:
            raise RuntimeError("The recorded unseal began with a different formal envelope")
    else:
        material = {"status": "PASS", "opened_at_utc": datetime.now(UTC).isoformat(), "stamp": stamp}
        publish(operation, material)
    opened = material["opened_at_utc"]
    score = read(report_path)
    rows = population(scope)
    tokens = [row["token"] for row in rows]
    if score["status"] != "PASS" or score["observations"] != len(tokens) or score["scope"] != scope:
        raise RuntimeError("The scored report differs from the frozen row envelope")
    components = additional_components(scope, tokens, rows, expected["versions"])
    arms = {name: {"label": label, "beta": weights["policies"].get(name, {"beta": 0.0})["beta"]}
            for name, label in LABELS.items()}
    publish(output, {"status": "PASS", "opened_at_utc": opened, "stamp": stamp,
            "source_report": str(report_path), "source_completion": str(receipt_path),
            "source_scoring_files": [{"path": item["path"], "sha256": item["sha256"]} for item in score["native_sources"]],
            "policies": arms, "paired_unit": score["paired_unit"], "paired_units": score["paired_units"],
            "observations": score["observations"], "reference_support": score["reference_support"],
            "primary_policy_minus_beta0": rename(score["paired_metrics"]), "native_components": components,
            "observed_hazard_and_motion": score["row_diagnostics"]})
    print(f"{scope} opened under registered weights; ledger {output.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=SCOPES)
    unseal(parser.parse_args().scope)
