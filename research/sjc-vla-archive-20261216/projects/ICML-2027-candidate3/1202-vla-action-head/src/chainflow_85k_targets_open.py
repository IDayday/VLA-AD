"""Record completed ChainFlow targets and pair them with the opened local controls."""

import argparse
from datetime import UTC, datetime
import sys

from chainflow_85k import as_json, digest, published, read
from chainflow_85k_targets import DEFINITION, EVIDENCE, NATIVE, TASK, archive


def open_result(scope):
    sys.path.insert(0, str(TASK / "src/native"))
    import score
    from paired_native import contrasts, decode, native_rows

    target = NATIVE / scope
    complete = target / "COMPLETE.json"
    proof = read(complete)
    outputs = archive(scope) / "PREDICTIONS.npz"
    if (proof["status"], proof["scope"], proof["rows"], proof["prediction_sha256"]) != (
            "PASS", scope, DEFINITION[scope][0], digest(outputs)):
        raise RuntimeError("Only the accepted complete public-model benchmark can be opened")
    control = TASK / "evidence/credit_inertia" / f"opened-{scope}.json"
    if read(control)["status"] != "PASS":
        raise RuntimeError("Wait to pair until the same-population controls can be opened")
    stamp = {"public_completion_sha256": digest(complete), "control_ledger_sha256": digest(control),
             "public_checkpoint_sha256": proof["weights_sha256"]}
    final = EVIDENCE / f"target-{scope.lower()}-opened.json"
    if final.is_file():
        if read(final)["identity"] != stamp:
            raise RuntimeError("The previous comparison has a different completed envelope")
        return
    journal = EVIDENCE / f"target-{scope.lower()}-open-stamp.json"
    if journal.is_file():
        recorded = read(journal)
        if recorded["identity"] != stamp:
            raise RuntimeError("Opening is bound to different sources")
    else:
        recorded = {"opened_at_utc": datetime.now(UTC).isoformat(), "identity": stamp}
        published(journal, as_json(recorded))
    comparisons = {}
    for version in DEFINITION[scope][2]:
        cases, mapping, population = score.population(scope, version)
        tokens = list(cases)
        native = proof["native"][version]
        if digest(target / version / "summary.json") != native["sha256"]:
            raise ValueError("A released baseline native score file moved after acceptance")
        public = native_rows(target / version, ["chainflow-vla-85k"], scope, version, tokens)[0]
        internal = TASK / "evidence/native/credit_inertia-formal" / scope / version
        controls = native_rows(internal, ["base", "history-previous-vla"], scope, version, tokens)
        fields = score.V1_FIELDS if version == "v1.1" else score.V2_FIELDS
        chainflow = decode(public, tokens, cases, mapping, fields)
        if mapping is None:
            table = read(population)
            sessions = {row["token"]: row["session"] for row in table["rows"] if row["token"] in cases}
            units = [sessions[token] for token in tokens]
            targets = fields
        else:
            units = [f"{a}/{b}" for a, b in mapping]
            targets = (*fields, "stage_one", "stage_two")
        contrasts_by_control = {}
        for spec in controls:
            fixed = decode(spec, tokens, cases, mapping, fields)
            pairs = contrasts([chainflow], [fixed], units, targets, 10000, 20261202)
            contrasts_by_control[spec["name"]] = {
                name: {"chainflow": pair["arm"], "control": pair["IL"], "delta": pair["difference"],
                       "interval95": pair["ci95"], "eligible": pair["eligible"]}
                for name, pair in pairs.items()
            }
        comparisons[version] = {"unit": "official NavHard group" if mapping else "source recording",
                                 "units": len(set(units)), "native": public, "controls": controls,
                                 "public_minus_control": contrasts_by_control}
    published(final, as_json({"status": "PASS", "scope": scope, "rows": proof["rows"], **recorded, "results": comparisons}))
    print(f"{scope} published-model native comparison accepted; report {final.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=tuple(DEFINITION), required=True)
    open_result(parser.parse_args().scope)
