"""Compare frozen World4Scorer point and multi-proposal policies on identical scenes."""

import argparse
import json

import numpy as np
import pandas as pd

from full_eval import EXPECTED, RESULTS, verify_lock
from navhard_pairing import BINDING, HARD_MAPPING, METRICS, load_cohort, load_mapping, official_rows
from point_external_followup import FREEZE, OUTPUT, verify_selection
from source import OUT as CONTROLS, read, sha
from test_pairing import scene_scores
from train import json_file


def native_inputs(split, protocol, point):
    bone = point["bone"]
    own = OUTPUT / split
    world = RESULTS / split / bone
    control = CONTROLS / "benchmark-v1" / split / bone
    point_top, world_top, control_top = (read(x / "complete.json") for x in (own, world, control))
    if (point_top["freeze_sha256"] != sha(FREEZE) or world_top["nomination"] != verify_lock()["nomination"]):
        raise ValueError("External evaluation policy does not match its earlier DESIGN binding")
    paths = (own / protocol, world / f"world4s-full-{bone}-{split.lower()}-{protocol}",
             control / f"edge-full-{bone}-{split.lower()}-{protocol}")
    hashes = (point_top["protocols"][protocol]["receipt_sha256"], world_top["receipts"][protocol]["receipt_sha256"],
              control_top["protocols"][protocol]["native_receipt_sha256"])
    methods = (point["method"], world_top["nomination"]["method"], "drivor-v1")
    results = []
    for folder, expected, method in zip(paths, hashes, methods, strict=True):
        file = folder / "complete.json"
        result = read(file)
        if (sha(file) != expected or (result["status"], result["split"], result["protocol"], result["scenes"],
                                     result["full_split_covered"]) != ("complete", split, protocol, EXPECTED[split], True)
                or (split == "NAVHARD" and (result["groups"], result["hard_mapping_sha256"]) != (225, sha(HARD_MAPPING)))):
            raise ValueError(f"Unverified native full coverage for {folder}")
        selected = [key for key in result["models"] if key.rsplit("-", 1)[0] == method]
        results.append((folder, result, selected))
    return results, hashes


def pairing(named, labels, columns):
    def points(values):
        return dict(zip(columns, (values.mean(axis=0) * 100).tolist(), strict=True))

    point = np.stack(list(named["point"].values())).mean(axis=0)
    outputs = {}
    for name in ("winner", "drivor-v1"):
        other = np.stack(list(named[name].values())).mean(axis=0)
        match = {key.rsplit("-", 1)[1] for key in named["point"]} == {key.rsplit("-", 1)[1] for key in named[name]}
        delta = point - other
        intervals = {}
        for unit, groups in labels.items():
            unique, ix = np.unique(groups, return_inverse=True)
            draws = np.random.default_rng(270994).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=10000)
            weights = np.bincount(ix)
            sums = np.stack([np.bincount(ix, weights=column) for column in delta.T], axis=1)
            ci = np.quantile((draws @ sums) * 100 / (draws @ weights)[:, None], [0.025, 0.975], axis=0).T
            intervals[unit] = {"groups": len(unique), "intervals95": dict(zip(columns, ci.tolist(), strict=True))}
        outputs[name] = {"points": points(other), "point_minus_reference": points(delta),
                         "matched_training_seeds": match, "grouped_bootstrap": intervals}
    return {"point_points": points(point), "point_by_seed": {a: points(b) for a, b in named["point"].items()},
            "comparators": outputs}


def test_pairs(point):
    all_data = {}
    canonical = None
    for protocol in ("v2", "v1"):
        native, hashes = native_inputs("TEST", protocol, point)
        data = {role: {key: scene_scores(folder, receipt, key) for key in names}
                for role, (folder, receipt, names) in zip(("point", "winner", "drivor-v1"), native, strict=True)}
        if protocol == "v2":
            canonical = next(iter(data["point"].values()))["log_name"]
        for group in data.values():
            for frame in group.values():
                if not frame.index.equals(canonical.index) or (protocol == "v2" and not frame["log_name"].equals(canonical)):
                    raise ValueError("Native NAVTEST inputs do not share all scenario and recording identities")
        source = canonical.str.rsplit("_", n=2).str[0]
        if source.nunique() != 44 or canonical.nunique() != 136:
            raise ValueError("Unexpected full NAVTEST recording group sizes")
        arrays = {role: {name: frame[["score"]].to_numpy() for name, frame in group.items()} for role, group in data.items()}
        all_data[protocol] = {"native_sha256": hashes, **pairing(arrays, {"source_recordings": source, "log_segments": canonical}, ("value",))}
    return all_data


def hard_pairs(point):
    native, hashes = native_inputs("NAVHARD", "navhard", point)
    cohort = load_cohort(BINDING.read_bytes(), "NAVHARD")
    mapping = load_mapping(HARD_MAPPING.read_bytes(), cohort, cohort)
    folder, _, names = native[0]
    rows = pd.read_csv(folder / names[0] / "per-scene.csv.gz", usecols=["token", "log_name"], dtype={"token": str}).set_index("token")
    sources = rows["log_name"].str.rsplit("_", n=2).str[0]
    groups = np.array([(sources[a], sources[b]) for a, b in mapping])
    if len(set(groups[:, 0])) != 34 or not np.array_equal(groups[:, 0], groups[:, 1]):
        raise ValueError("NavHard stage-one pairs must have the same original recording")
    data = {role: {key: official_rows(folder, receipt, key, set(cohort), mapping) for key in names}
            for role, (folder, receipt, names) in zip(("point", "winner", "drivor-v1"), native, strict=True)}
    return {"navhard": {"native_sha256": hashes, **pairing(data, {"mapping_groups": np.arange(len(groups)),
                         "source_recordings": groups[:, 0]}, METRICS)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=EXPECTED)
    split = parser.parse_args().split
    point = verify_selection()
    result = {"status": "POINT_EXTERNAL_FOLLOWUP_PAIRED_COMPLETE", "source_frozen_sha256": sha(FREEZE),
              "population": split, "points_method": point["method"], "scenes": EXPECTED[split], "draws": 10000,
              "seed": 270994, "protocols": (test_pairs if split == "TEST" else hard_pairs)(point)}
    json_file(OUTPUT / split / "paired-controls.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
