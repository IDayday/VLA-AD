"""Measure how the supplied sequence-start flag changes recovery of the online gain."""
import numpy as np

from dec04_branch_recovery import estimate, parents, pn
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha


def calculate(scope, split):
    directory = ROOT / "evidence/native/three-references-v1" / scope / "v2.2"
    dataset, tokens, cases, mapping, sessions, _ = pn.cohort(split, "v2.2")
    arms = ["base", "reconstructed-all", "reconstructed-common", "exact-base", "actual-recurrent"]
    fields = pn.score.V2_FIELDS
    outcomes = {
        r["name"]: pn.decode(r, tokens, cases, mapping, fields)[:, fields.index("score")]
        for r in pn.native_rows(directory, arms, dataset, "v2.2", tokens)
    }
    if mapping is None:
        recordings = [sessions[t] for t in tokens]
        previous = read(ROOT / "results/three-references-v1" / scope / "paired-two-increments.json")
        common = previous["matched_recovery_fraction"]
        expected = [common["point"], *common["recording_ci95"]]
    else:
        recordings = [r["session"] for r in parents()[4]]
        common = read(ROOT / "evidence/resume-1204/navhard-common-starts.json")["recording_fraction"]
        expected = [common["fraction"], *common["interval"]]
    denominator = outcomes["actual-recurrent"] - outcomes["base"]
    estimates = {arm: estimate(outcomes[arm] - outcomes["base"], denominator, recordings)
                 for arm in ["reconstructed-all", "reconstructed-common"]}
    seen = estimates["reconstructed-common"]
    np.testing.assert_allclose([seen["fraction"], *seen["interval"]], expected, rtol=0, atol=1e-13)
    for values in estimates.values():
        if values["positive_denominator"] != values["draws"]:
            raise ValueError("Nonpositive online gain in a recording resample")
    return {"native_summary_sha256": sha(directory / "summary.json"), "requests": len(tokens),
            "units": len(denominator), "recordings": len(set(recordings)),
            "native_scores": {k: float(x.mean()) for k, x in outcomes.items()}, "recovery": estimates}


if __name__ == "__main__":
    cohorts = {k: calculate(k, s) for k, s in [
        ("TUNE-confirmation", "tune-confirmation"), ("TEST", "navtest"), ("NAVHARD", "navhard")]}
    atomic_json(ROOT / "evidence/resume-1204/unflagged-common-recovery.json",
                {"status": "PASS", "beta": 0.01, "recording_seed": 20261202, "cohorts": cohorts})
    for key, item in cohorts.items():
        print(key, [(a, round(100*x["fraction"], 2), [round(100*v, 2) for v in x["interval"]])
                    for a, x in item["recovery"].items()])
