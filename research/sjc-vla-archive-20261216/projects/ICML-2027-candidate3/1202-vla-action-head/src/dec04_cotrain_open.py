"""Open the registered 1,024-command holdouts after checking every native arm and split."""
import json
from pathlib import Path
import sys

import numpy as np

from cotrain_history import HOME, NAMES, SIZES, TASK, contract
from credit_inertia_select import no_ec
from navhard_recording_clusters import parents
from residual_panel import read, sha

sys.path.insert(0, str(TASK / "src/native"))
import paired_native as pn

NATIVE = TASK / "evidence/native/cotrain-history-v1"
DEST = TASK / "evidence/resume-1204/cotrain-independent"
SCOPES = {"TUNE-confirmation": "tune-confirmation", "TEST": "navtest", "NAVHARD": "navhard"}


def check(scope, selected):
    source = HOME / scope
    policy = read(source / "POLICY-PASS.json")
    coverage = read(source / "COVERAGE.json")
    native = NATIVE / scope
    split = scope.split("-")[0]
    versions = ["v2.2"] if split == "NAVHARD" else ["v1.1", "v2.2"]
    ids = policy["names"]
    expected = {f"h{i}-base-00000" for i in range(2)}
    for head in NAMES:
        for choices in selected[head].values():
            expected.update(v["policy"] for v in choices.values())
    sources = {}
    for path in (source / "POLICY-PASS.json", source / "COVERAGE.json", source / "POLICIES.json",
                 native / "PASS.json", HOME / "TUNE-dev/SELECTION.json"):
        sources[str(path.relative_to(TASK))] = sha(path)
    canonical = {ver: {"policies": len(expected), "tokens": SIZES[scope]} for ver in versions}
    if (set(ids), len(ids), policy["status"], policy["contract"], coverage["status"], coverage["contract"],
        coverage["predictions_sha256"], coverage["versions"], coverage["groups"],
        coverage["native_receipt_sha256"], policy["predictions_sha256"]) != (
        expected, len(expected), "PASS", contract(scope), "PASS", contract(scope), sha(source/"POLICIES.json"),
        canonical, 225 if split == "NAVHARD" else None, sha(native/"PASS.json"), sha(source/"POLICIES.json")):
        raise ValueError(f"Coverage or registered arm mismatch on {scope}")
    for version in versions:
        directory = native / version
        seal = read(directory / "seal.json")
        summary = read(directory / "summary.json")
        if (set(summary["policies"]), seal["policy_manifest_sha256"], summary["seal_sha256"],
                summary["tokens"]) != (expected, sha(source / "POLICIES.json"), sha(directory/"seal.json"), SIZES[scope]):
            raise ValueError(f"Native seal differs on {scope}/{version}")
        for p in seal["policies"]:
            if sha(Path(p["path"])) != p["predictions_sha256"] or sha(directory/(p["name"]+".csv")) != summary["policies"][p["name"]]["csv_sha256"]:
                raise ValueError(f"Changed prediction or native score for {p['name']}")
        for name in ("summary.json","seal.json"):
            sources[str((directory/name).relative_to(TASK))] = sha(directory/name)
    return ids, versions, sources


def publish(scope, checks, selected):
    ids, versions, sources = checks
    result = {}
    for version in versions:
        split, tokens, cases, mapping, sessions, _ = pn.cohort(SCOPES[scope], version)
        if mapping is None:
            units = [sessions[token] for token in tokens]
        else:
            groups = parents()[4]
            units = [row["session"] for row in groups]
            if len(groups) != 225 or len(set(units)) != 34:
                raise ValueError("NavHard grouping or source-recording mapping changed")
        fields = pn.score.V1_FIELDS if version == "v1.1" else pn.score.V2_FIELDS
        raw = {}
        metrics = ["score"]
        if version == "v2.2":
            metrics.append("without_ec")
        for spec in pn.native_rows(NATIVE / scope / version, ids, split, version, tokens):
            frame = pn.load_scores(spec, tokens, cases, fields, mapping is not None).loc[tokens].copy()
            if version == "v2.2":
                frame["without_ec"] = no_ec(frame)
            raw[spec["name"]] = (frame[metrics].to_numpy() if mapping is None else
                                 pn.groups(frame, mapping, metrics)[:, :len(metrics)])
        if any(not np.isfinite(a).all() for a in raw.values()):
            raise ValueError("Nonfinite primary metric")
        effects = {}
        for i, head in enumerate(NAMES):
            base = f"h{i}-base-00000"
            effects[head] = {}
            for method, options in selected[head].items():
                effects[head][method] = {}
                for criterion, arm in options.items():
                    name = arm["policy"]
                    stats = pn.contrasts([raw[name]], [raw[base]], units, metrics, 10000, 20261204)
                    effects[head][method][criterion] = {"policy":name,"beta":arm["beta"],"paired":stats}
        result[version] = {"rows": len(tokens), "groups": len(mapping) if mapping else None,
                           "recordings":len(set(units)), "scores":{k:dict(zip(metrics,a.mean(0).tolist())) for k,a in raw.items()},
                           "versus_family_base": effects}
    output = {"status":"PASS", "split":scope, "units":"fraction", "draws":10000, "bootstrap_unit":"source recording",
              "development_selection_sha256":sha(HOME/"TUNE-dev/SELECTION.json"), "sources":sources,"results":result}
    path = DEST / (scope+".json")
    if path.exists() and read(path) != output:
        raise ValueError("Existing opening disagrees")
    if not path.exists():
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(output,indent=2)+"\n")
        tmp.replace(path)
    print(scope, [(k, round(100*v["score"],3)) for k,v in result["v2.2"]["scores"].items()],flush=True)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    selection = read(HOME/"TUNE-dev/SELECTION.json")
    dispatch = read(HOME/"TUNE-dev/FORMAL-DISPATCH.json")
    if (selection["result"], dispatch["result"], dispatch["selection_sha256"]) != (
            "UPGRADE","UPGRADE",sha(HOME/"TUNE-dev/SELECTION.json")):
        raise ValueError("Unregistered formal comparison")
    checks = {scope:check(scope,selection["selected"]) for scope in SCOPES}
    for scope, checked in checks.items():
        publish(scope,checked,selection["selected"])
