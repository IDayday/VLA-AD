"""Count distinct target rollouts with and without free credit for repeated source probes."""
import hashlib
import json
from pathlib import Path

import numpy as np


TASK = Path(__file__).resolve().parents[1]
BOARDS = {"initial195": ("", "all195"), "wide195": ("wide195", "all195"),
          "blind54": ("blind54", "all54"), "crossing": ("crossing", "all_crossings")}


def run():
    results = {}
    for board, (folder, population) in BOARDS.items():
        root = TASK / "results/motion-label-transport" / folder
        source = root / "blind-path-fingerprints.json"
        fingerprints = json.loads(source.read_text())["rows"]
        summary = json.loads((root / "summary.json").read_text())
        costs = summary["populations"][population]["real_scoring_costs"]
        with np.load(root/"blind-predictions.npz") as pred, np.load(root/"verified-contacts.npz") as gold:
            assert np.array_equal(pred["id"], gold["id"])
            labels = {str(ident):(pred["prediction"][i], gold["actual"][i]) for i,ident in enumerate(pred["id"])}
        cases = []
        for row in fingerprints:
            paths = row["trajectory_sha256"]
            probes = set(paths[:2])
            item = {"id": row["id"]}
            for scope, end in (("native_vla", 7), ("all_targets", 28)):
                targets = set(paths[2:end])
                new_indices = [paths.index(tag,2,end) for tag in sorted(targets-probes)]
                predicted, actual = (values[:,new_indices] for values in labels[row["id"]])
                covered = predicted!=0
                item[scope] = {
                    "direct_from_zero": 2 * len(targets),
                    "also_a_source": 2 * len(targets & probes),
                    "direct_with_source_credit": 2 * len(targets - probes),
                    "certified_unique_nonprobe": int(covered.sum()),
                    "unique_nonprobe_wrong": int((covered & ((predicted==1)!=(actual==1))).sum()),
                }
            cases.append(item)
        totals = {}
        for scope in ("native_vla", "all_targets"):
            totals[scope] = {name: sum(r[scope][name] for r in cases) for name in cases[0][scope]}
            archived = costs[scope]["deduplicated_exhaustive_target_calls"]["mean"]
            assert abs(totals[scope]["direct_with_source_credit"] / len(cases) - archived) < 1e-8
        results[board] = {"cases": len(cases), "totals": totals, "per_case": cases,
                          "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    path = TASK / "results/delivery-audit/target-accounting.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print({name: row["totals"] for name, row in results.items()})


if __name__ == "__main__":
    run()
