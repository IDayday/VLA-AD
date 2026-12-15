"""Compare the completed HUGSIM strict policies across matched reconstructions."""

import argparse
import json
from pathlib import Path

import numpy as np

from contract import POPULATION, read, sha
from run import output_path
from transfer_contract import write_json


def compare(root):
    proof_file = root / "complete.json"
    proof = read(proof_file)
    arms = ("expert", "bc", "main")
    if ((proof["status"], proof["scenarios"], proof["reconstructions"], proof["devices"])
            != ("HUGSIM_STRICT_S0_PAIRED_NATIVE_COMPLETE", 436, 81, 16)
            or proof["arms"] != dict.fromkeys(arms, 436) or sha(root / "protocol.json") != proof["protocol_sha256"]):
        raise ValueError("The full three-arm strict simulation has not been accepted")
    protocol = read(root / "protocol.json")
    if sha(POPULATION) != protocol["population_sha256"]:
        raise ValueError("The frozen HUGSIM population has changed")
    cases = read(POPULATION)
    metrics = ("hdscore", "pdms")
    values = {}
    for arm in arms:
        data = []
        for case in cases:
            scenario = case["scenario_id"]
            folder = root / "episodes" / arm / scenario
            native = folder / "COMPLETE.json"
            accepted = read(folder / "accepted.json")
            if (accepted["scenario_id"] != scenario or accepted["status"] != "ACCEPTED_STRICT_HUGSIM_EPISODE"
                    or sha(native) != accepted["official_receipt_sha256"]):
                raise ValueError(f"Changed native HUGSIM episode {arm}/{scenario}")
            official = read(native)["raw_official_scores"]
            data.append([official[key] for key in metrics])
        values[arm] = np.asarray(data)
        expected = [proof["metrics"][arm][key] for key in metrics]
        if not np.allclose(values[arm].mean(axis=0), expected, rtol=0, atol=1e-12):
            raise ValueError(f"Episode values no longer reproduce the accepted HUGSIM mean for {arm}")
    unique, ix = np.unique([case["reconstruction"] for case in cases], return_inverse=True)
    draws = np.random.default_rng(270995).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=10000)
    groups = draws @ np.bincount(ix)
    comparisons = {}
    for student, control in (("main", "expert"), ("main", "bc"), ("bc", "expert")):
        delta = values[student] - values[control]
        sums = np.stack([np.bincount(ix, weights=column) for column in delta.T], axis=1)
        ci = np.quantile(draws @ sums / groups[:, None] * 100, [0.025, 0.975], axis=0).T
        comparisons[f"{student}_minus_{control}"] = {key: {"difference_points": float(delta[:, i].mean() * 100),
                                                               "reconstruction_bootstrap95": ci[i].tolist()}
                                                       for i, key in enumerate(metrics)}
    result = {"status": "HUGSIM_RECONSTRUCTION_PAIRED_COMPARISONS_COMPLETE", "scenarios": len(cases),
              "reconstructions": len(unique), "draws": 10000, "bootstrap_seed": 270995,
              "native_result_sha256": sha(proof_file), "comparisons": comparisons}
    path = root / "paired-heads.json"
    if not path.exists():
        write_json(path, result)
    elif read(path) != result:
        raise ValueError("Existing HUGSIM reconstruction comparisons differ")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(output_path(parser.parse_args().root)), sort_keys=True), flush=True)
