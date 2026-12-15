"""Build the registered paired report inside the sealed formal score directory."""

import argparse
from pathlib import Path
import sys

import numpy as np

from credit_inertia import CACHE, TASK, identity, publish, read
from credit_inertia_formal_data import SCOPES, SELECTED, locked, population
from credit_inertia_formal_predict import POLICIES
from credit_inertia_select import DAC, HARD_BRAKE, NC, OBSERVED_BRAKE, TTC, no_ec


ROOT = TASK / "evidence/native/credit_inertia-formal"
EC = "two_frame_extended_comfort"


def verify_table(directory, split, version, tokens, fields, raw_hard):
    from paired_native import load_scores, native_rows

    registers = native_rows(directory, POLICIES, split, version, tokens)
    return {item["name"]: load_scores(item, tokens, tokens, fields, raw_hard).loc[tokens] for item in registers}, registers


def paired_rows(frame, names, sessions):
    from paired_native import contrasts

    base = frame["base"]
    return {name: contrasts([values], [base], sessions, names, 10000, 20261202)
            for name, values in frame.items() if name != "base"}


def report(scope):
    sys.path.insert(0, str(TASK / "src/native"))
    import score
    from paired_native import groups

    rule, selected = locked()
    root = ROOT / scope
    output = CACHE / "formal" / scope / "predictions"
    proof_path = output / "PASS.json"
    proof = read(proof_path)
    log = output / "motion.npz"
    if (proof["status"], proof["scope"], proof["motion_sha256"], proof["formal_weights_sha256"]) != (
            "PASS", scope, identity(log), identity(SELECTED)):
        raise RuntimeError("Only the matching formal prediction envelope can be reported")
    rows = population(scope)
    tokens = [r["token"] for r in rows]
    split = scope.split("-")[0]
    hard = split == "NAVHARD"
    with np.load(log, allow_pickle=False) as src:
        if src["token"].tolist() != tokens or src["policy"].tolist() != list(POLICIES):
            raise ValueError("Unexpected formal motion diagnostics")
        motion = {key: src[key] for key in ("action_id", "min_ax_first_second", "executed_arc_m_4s", "observed_ax")}
    v2, second = verify_table(root / "v2.2", split, "v2.2", tokens, score.V2_FIELDS, hard)
    v1, first = ({}, []) if hard else verify_table(root / "v1.1", split, "v1.1", tokens, score.V1_FIELDS, False)
    base = v2["base"]
    chosen_risk = ((base[TTC] < 1) | (base[NC] < 1)).to_numpy()
    doc = {}
    names = ("ePDMS", "noEC", "EC", "NC", "DAC", "TTC", "EP") + (() if hard else ("PDMS",))
    independent = {}
    if hard:
        _, mapping, _ = score.population(split, "v2.2")
        group_labels = [f"{a}/{b}" for a, b in mapping]
        independent_names = ("two_stage_ePDMS", "ePDMS_stage_one", "ePDMS_stage_two",
                             "two_stage_noEC", "noEC_stage_one", "noEC_stage_two")
    else:
        group_labels = [r["session"] for r in rows]
        independent_names = names
    for j, name in enumerate(POLICIES):
        metrics = v2[name]
        scores = [metrics["score"].to_numpy(), no_ec(metrics), metrics[EC].to_numpy(),
                  metrics[NC].to_numpy(), metrics[DAC].to_numpy(), metrics[TTC].to_numpy(), metrics["ego_progress"].to_numpy()]
        if hard:
            numeric = groups(metrics, mapping, ("score",))
            non_ec = groups(metrics.assign(score=scores[1]), mapping, ("score",))
            official = second[j]["expected"]
            np.testing.assert_allclose(numeric.mean(axis=0), [official[key] for key in ("score", "stage_one", "stage_two")],
                                       rtol=0, atol=1e-12)
            independent[name] = np.column_stack((numeric, non_ec))
        else:
            scores.append(v1[name]["score"].to_numpy())
            independent[name] = np.column_stack(scores)
        brake = motion["min_ax_first_second"][:, j]
        components = dict(zip(names, scores, strict=True)) | {
            "min_ax_first_second_mps2": brake,
            "hard_brake_fraction": brake <= HARD_BRAKE,
            "executed_arc_m_4s": motion["executed_arc_m_4s"][:, j],
            "action_changed": motion["action_id"][:, j] != motion["action_id"][:, 0],
        }
        strata = {"base_native_risk": chosen_risk, "observed_braking": motion["observed_ax"] <= OBSERVED_BRAKE,
                  "all": np.ones(len(tokens), dtype=bool)}
        doc[name] = {stratum: {"rows": int(mask.sum()), **{
            key: float(np.nanmean(values[mask])) if np.isfinite(values[mask]).any() else None
            for key, values in components.items()
        }} for stratum, mask in strata.items()}
    report = {
        "status": "PASS", "scope": scope, "observations": len(tokens), "units": "fraction or explicitly indicated meters and m/s²",
        "rule": proof["formal_weights_sha256"], "strongest_stateless": selected["strongest_stateless"],
        "prediction_envelope_sha256": identity(proof_path), "native_sources": first + second,
        "paired_unit": "official NavHard group" if hard else "source recording", "paired_units": len(set(group_labels)),
        "paired_metrics": paired_rows(independent, independent_names, group_labels),
        "row_diagnostics": doc, "row_diagnostics_scope": "unweighted row diagnostics on NavHard" if hard else "native rows",
        "reference_support": proof["reference_support"], "frozen_versions": rule["panels"][scope]["versions"],
        "target_score_access": "sealed" if scope in ("TEST", "NAVHARD") else "confirmation",
    }
    path = root / "SEALED-REPORT.json"
    publish(path, report)
    publish(root / "COMPLETE.json", {"status": "PASS", "scope": scope, "observations": len(tokens),
            "policies": list(POLICIES), "report_sha256": identity(path), "formal_weights_sha256": identity(SELECTED),
            "groups": len(set(group_labels)) if hard else None})
    print(f"{scope} sealed {len(tokens)} rows under {len(POLICIES)} registered policies", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=SCOPES)
    report(parser.parse_args().scope)
