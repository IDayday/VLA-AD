"""Make a paired report on the full, frozen public World4Scorer NAVTEST comparison."""

import argparse
from datetime import UTC, datetime
import sys

import numpy as np

from credit_inertia import TASK, identity, publish, read
from credit_inertia_agentinput_export import load_arrays
from credit_inertia_formal_data import population
from credit_inertia_select import no_ec
from world4scorer_public import EVIDENCE, ROOT
from world4scorer_public_control import POLICIES


NATIVE = TASK / "evidence/native/world4scorer-public"


def report(version):
    sys.path.insert(0, str(TASK / "src/native"))
    import score
    from paired_native import contrasts, load_scores, native_rows

    directory = NATIVE / version
    pred = ROOT / "full/predictions/PASS.json"
    accepted = read(pred)
    route = ROOT / "full/predictions/routing.npz"
    if (accepted["status"], accepted["rows"], accepted["routing_sha256"],
            accepted["policy_manifest_sha256"]) != (
            "PASS", 12146, identity(route), identity(pred.parent / "POLICIES.json")):
        raise ValueError("Full scientific report must come from the frozen independent policy predictions")
    routing = load_arrays(route)
    tokens = routing["token"].tolist()
    if len(tokens) != 12146 or routing["names"].tolist() != list(POLICIES):
        raise ValueError("Unexpected frozen targets or policy names")
    rows = {row["token"]: row["session"] for row in population("TEST")}
    units = [rows[token] for token in tokens]
    fields = score.V2_FIELDS if version == "v2.2" else score.V1_FIELDS
    refs = native_rows(directory, POLICIES, "TEST", version, tokens)
    matrix, results = {}, {}
    names = (*fields, "noEC") if version == "v2.2" else fields
    for spec in refs:
        values = load_scores(spec, tokens, tokens, fields, False).loc[tokens]
        np.testing.assert_allclose(values["score"].mean(), spec["expected"]["score"], rtol=0, atol=1e-12)
        matrix[spec["name"]] = (np.column_stack((values[list(fields)].to_numpy(), no_ec(values))) if version == "v2.2"
                                else values[list(fields)].to_numpy())
    comparison_pairs = [(arm, "base") for arm in POLICIES[1:]]
    comparison_pairs += [(win, "online") for win in POLICIES[2:]]
    comparison_pairs += [(win, "window-1") for win in POLICIES[3:]]
    for arm, control in comparison_pairs:
        results[f"{arm}_minus_{control}"] = contrasts([matrix[arm]], [matrix[control]], units, names, 10000, 20261202)
    result = {"status": "PASS", "scope": "full NAVTEST", "observations": len(tokens), "version": version,
              "arm_order": list(POLICIES), "model_family": "public World4Scorer, no VLM",
              "checkpoint": read(EVIDENCE / "assets.json")["navsim_checkpoint"],
              "units": "fraction", "bootstrap_unit": "source recording", "bootstrap_units": len(set(units)),
              "coverage": accepted, "sources": refs, "paired": results, "author_scores_are_external_reference": True,
              "v1_protocol": "additional PDMS for the same v2-weight-selected plans" if version == "v1.1" else None}
    sealed = directory / "SEALED-REPORT.json"
    publish(sealed, result)
    publish(directory / "COMPLETE.json", {"status": "PASS", "version": version, "rows": len(tokens),
            "report_sha256": identity(sealed), "prediction_receipt_sha256": identity(pred)})
    print(f"World4Scorer {version}: sealed all {len(tokens)} native NAVTEST scores for {len(POLICIES)} policies", flush=True)


def open_result(version):
    directory = NATIVE / version
    preflight = read(ROOT / "gate/predictions/PASS.json")
    path = directory / "COMPLETE.json"
    proof = read(path)
    report_path = directory / "SEALED-REPORT.json"
    if (preflight["status"], preflight["rows"], proof["status"], proof["rows"], proof["version"],
            proof["report_sha256"]) != ("PASS", 128, "PASS", 12146, version, identity(report_path)):
        raise ValueError("Only an accepted full report can be opened")
    identity_record = {"version": version, "native_complete_sha256": identity(path), "report_sha256": identity(report_path)}
    stamp = EVIDENCE / f"open-{version}.json"
    if not stamp.exists():
        publish(stamp, {"opened_at_utc": datetime.now(UTC).isoformat(), "identity": identity_record})
    opened = read(stamp)
    if opened["identity"] != identity_record:
        raise ValueError("Full evaluator results changed after opening")
    publish(EVIDENCE / f"opened-{version}.json", {**read(report_path), **opened})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("report", "open"))
    p.add_argument("--version", choices=("v1.1", "v2.2"), required=True)
    args = p.parse_args()
    (report if args.phase == "report" else open_result)(args.version)
