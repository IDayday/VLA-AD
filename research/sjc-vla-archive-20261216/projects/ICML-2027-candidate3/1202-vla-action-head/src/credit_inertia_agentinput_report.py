"""Verify and summarize frozen native scores from the official AgentInput request."""

import argparse
from datetime import UTC, datetime
from pathlib import Path
import sys

import numpy as np

from credit_inertia import TASK, identity, publish, read
from credit_inertia_agentinput import FIXED_STRENGTH
from credit_inertia_agentinput_export import BASE, load_arrays, requests
from credit_inertia_agentinput_score import POLICIES
from credit_inertia_formal_data import SCOPES, SELECTED, locked
from credit_inertia_select import DAC, HARD_BRAKE, NC, OBSERVED_BRAKE, TTC, no_ec


ROOT = TASK / "evidence/native/agentinput-inertia-v1"
EVIDENCE = TASK / "evidence/agentinput-inertia-v1"
FREEZE = EVIDENCE / "FORMAL-FREEZE.json"
ASSESS = ("TUNE-dev", *SCOPES)
EC = "two_frame_extended_comfort"


def formal_contract():
    rule, weights = locked()
    if weights["policies"]["history-previous-vla"]["beta"] != FIXED_STRENGTH:
        raise ValueError("Official AgentInput change must retain the original beta")
    sources = ("credit_inertia_agentinput.py", "credit_inertia_agentinput_export.py",
               "credit_inertia_agentinput_score.py", "credit_inertia_agentinput_report.py",
               "credit_inertia_agentinput.sh", "native/score_many.py", "native/paired_native.py")
    return {"status": "PASS", "protocol": "official AgentInput", "execution_uses_official_rig_and_fixed_0.5s": True,
            "strengths": dict(zip(POLICIES, (0., FIXED_STRENGTH), strict=True)),
            "earlier_frame": "previous front image within the four-slot request and planar constant-delta padding",
            "comparison_panels": rule["panels"], "source_weights_sha256": identity(SELECTED),
            "never_select_from_perturbed_development_or_target": True,
            "source_sha256": {name: identity(TASK / "src" / name) for name in sources},
            "disclosure": "liDAR-to-ego is the fixed verified identity for this dataset; it is not delivered by AgentInput"}


def validate(scope):
    if read(FREEZE) != formal_contract():
        raise RuntimeError("Changed release AgentInput configuration")
    preds = BASE / scope / "predictions"
    p = read(preds / "PASS.json")
    if (p["status"], p["scope"], p["strict_beta"], p["frozen_beta_source_sha256"],
        p["motion_sha256"], p["policy_manifest_sha256"], p["observation_receipt_sha256"],
        p["strict_ec_receipt_sha256"]) != (
            "PASS", scope, FIXED_STRENGTH, identity(SELECTED), identity(preds / "motion.npz"),
            identity(preds / "POLICIES.json"), identity(preds.parent / "observation/PASS.json"),
            identity(preds.parent / "strict-ec/PASS.json")):
        raise ValueError("Unexpected official AgentInput prediction envelope")
    return p, preds


def report(scope):
    sys.path.insert(0, str(TASK / "src/native"))
    import score
    from paired_native import contrasts, groups, load_scores, native_rows

    pred, path = validate(scope)
    rows = requests(scope)
    tokens = [row["token"] for row in rows]
    motion = load_arrays(path / "motion.npz")
    if motion["token"].tolist() != tokens or motion["policy"].tolist() != list(POLICIES):
        raise ValueError("Motion output changed formal policy/token order")
    split = scope.split("-")[0]
    hard = split == "NAVHARD"
    root = ROOT / scope
    if hard:
        _, mapping, _ = score.population(split, "v2.2")
        if len(mapping) != 225:
            raise ValueError("NavHard official aggregation group coverage changed")
        unit = [f"{a}/{b}" for a, b in mapping]
    else:
        unit = [row["session"] for row in rows]
    versions = ("v2.2",) if hard else ("v1.1", "v2.2")
    comparisons, sources, diagnostics = {}, [], {}

    def paired(data, names):
        return contrasts([data[POLICIES[1]]], [data[POLICIES[0]]], unit, names, 10000, 20261202)

    for version in versions:
        fields = score.V2_FIELDS if version == "v2.2" else score.V1_FIELDS
        refs = native_rows(root / version, POLICIES, split, version, tokens)
        tables = {item["name"]: load_scores(item, tokens, tokens, fields, hard).loc[tokens] for item in refs}
        native_fields = (*fields, "score_stage_one", "score_stage_two") if hard else fields
        if hard:
            data = {name: groups(table, mapping, fields) for name, table in tables.items()}
            for ref in refs:
                official = ref["expected"]
                expected = [official["weighted_metrics"][field] for field in fields] + [official["stage_one"], official["stage_two"]]
                np.testing.assert_allclose(data[ref["name"]].mean(axis=0), expected, rtol=0, atol=1e-12)
        else:
            data = {name: table[list(fields)].to_numpy() for name, table in tables.items()}
            for ref in refs:
                np.testing.assert_allclose(tables[ref["name"]]["score"].mean(), ref["expected"]["score"],
                                           rtol=0, atol=1e-12)
        comparisons[version] = paired(data, native_fields)
        sources.extend(refs)
        if version == "v2.2":
            non_ec = {name: no_ec(frame) for name, frame in tables.items()}
            values = {name: groups(frame.assign(score=non_ec[name]), mapping, ("score",)) if hard else non_ec[name][:, None]
                      for name, frame in tables.items()}
            comparisons["v2.2_noEC"] = paired(values, ("noEC", "stage_one", "stage_two") if hard else ("noEC",))
            baseline = tables["base"]
            strata = {"all": np.ones(len(tokens), dtype=bool),
                      "baseline_native_risk": ((baseline[TTC] < 1) | (baseline[NC] < 1)).to_numpy(),
                      "observed_braking": motion["observed_ax"] <= OBSERVED_BRAKE}
            for j, name in enumerate(POLICIES):
                table = tables[name]
                brake = motion["min_ax_first_second"][:, j]
                stats = {key: table[key].to_numpy() for key in ("score", NC, DAC, TTC, EC, "ego_progress")}
                stats.update(noEC=non_ec[name], min_ax_first_second_mps2=brake, hard_brake=brake <= HARD_BRAKE,
                             executed_arc_m_4s=motion["executed_arc_m_4s"][:, j],
                             action_changed=motion["action_id"][:, j] != motion["action_id"][:, 0])
                diagnostics[name] = {subgroup: {"rows": int(mask.sum()), **{
                    key: float(np.nanmean(values[mask])) if np.isfinite(values[mask]).any() else None
                    for key, values in stats.items()}} for subgroup, mask in strata.items()}
    result = {"status": "PASS", "scope": scope, "observations": len(tokens),
              "paired_unit": "official NavHard group" if hard else "source recording", "paired_units": len(set(unit)),
              "reference_support": pred["reference_support"], "protocol": "official AgentInput",
              "native": comparisons, "native_sources": sources, "row_diagnostics": diagnostics,
              "row_diagnostics_are_unweighted_on_navhard": hard, "formal_freeze_sha256": identity(FREEZE),
              "prediction_receipt_sha256": identity(path / "PASS.json")}
    dest = root / "SEALED-REPORT.json"
    publish(dest, result)
    publish(root / "COMPLETE.json", {"status": "PASS", "scope": scope, "observations": len(tokens),
            "groups": len(unit) if hard else None, "protocol": "official AgentInput",
            "formal_freeze_sha256": identity(FREEZE), "report_sha256": identity(dest)})
    print(f"{scope} native completion sealed under official AgentInput ({len(tokens)} requests)", flush=True)


def open_report(scope):
    validate(scope)
    root = ROOT / scope
    done = read(root / "COMPLETE.json")
    report_path = root / "SEALED-REPORT.json"
    if (done["status"], done["scope"], done["formal_freeze_sha256"], done["report_sha256"], done["protocol"]) != (
            "PASS", scope, identity(FREEZE), identity(report_path), "official AgentInput"):
        raise ValueError("Official AgentInput result has not passed full native verification")
    expected = len(requests(scope))
    if done["observations"] != expected or (scope == "NAVHARD" and done["groups"] != 225):
        raise ValueError("An incomplete native panel cannot be opened")
    if scope in ("TEST", "NAVHARD"):
        confirm = read(EVIDENCE / "opened-TUNE-confirmation.json")
        if confirm["stamp"]["formal_freeze_sha256"] != done["formal_freeze_sha256"]:
            raise ValueError("Open the same official AgentInput confirmation first")
    receipt_path = EVIDENCE / f"unseal-{scope}.json"
    stamp = {**done, "completion_sha256": identity(root / "COMPLETE.json")}
    if not receipt_path.is_file():
        publish(receipt_path, {"opened_at_utc": datetime.now(UTC).isoformat(), "stamp": stamp})
    receipt = read(receipt_path)
    if receipt["stamp"] != stamp:
        raise ValueError("The open ledger has a different sealed source")
    result = read(report_path)
    publish(EVIDENCE / f"opened-{scope}.json", {**result, **receipt})
    print(f"{scope} official AgentInput opened from verified native reports", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "report", "open"))
    p.add_argument("--scope", choices=ASSESS)
    args = p.parse_args()
    if args.phase == "freeze":
        publish(FREEZE, formal_contract())
    elif args.scope is None:
        p.error("Select an explicitly registered panel")
    elif args.phase == "report":
        report(args.scope)
    else:
        open_report(args.scope)
