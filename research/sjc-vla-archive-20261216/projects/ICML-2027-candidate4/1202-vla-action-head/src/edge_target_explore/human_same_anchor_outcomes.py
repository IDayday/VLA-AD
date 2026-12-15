"""Accept all shared-human NavHard configurations and the selected A closed loop."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from human_same_anchor_study import ROOT
from human_same_anchor_transfer import TRANSFER
from navhard_selector_fit import intervals

NATIVE_B = TASK / "runtime/edge-target-explore/ensemble-navhard-exact/native/complete.json"
HUG = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1"
B = "proposal-ensemble-se2-mean"


def navhard():
    from official import BINDING, HARD_MAPPING, load_cohort, load_mapping

    lock = read(TRANSFER / "frozen.json")
    location = ROOT / lock["phase"] / "NAVHARD"
    manifest = read(location / "exports.json")
    shortlist = read(ROOT / "v1-accepted.json")
    primary = location / "navhard/complete.json"
    adults = {primary: read(primary), NATIVE_B: read(NATIVE_B)}
    worlds = load_cohort(BINDING.read_bytes(), "NAVHARD")
    mapping = load_mapping(HARD_MAPPING.read_bytes(), worlds, worlds)
    ordered = list(worlds)
    index = {token: i for i, token in enumerate(ordered)}
    combinations = [
        (np.asarray([index[token] for token in first]),
         tuple(np.asarray([index[token] for token in branch]) for branch in zip(*second, strict=True)))
        for first, second in mapping.items()
    ]
    outputs = {}
    recordings = None
    for path, members in ((primary, shortlist["eligible"]), (NATIVE_B, (B,))):
        official = adults[path]
        if (not official["full_split_covered"] or official["scenes"] != len(index) or len(index) != 5912
                or official["groups"] != len(combinations) or len(combinations) != 225):
            raise ValueError("Missing native NavHard requests or grouped windows")
        for name in members:
            actual = official["predictions"][name]
            if path == primary and (actual["sha256"] != manifest["forecasts"][name]["sha256"]
                                    or digest(TASK / manifest["forecasts"][name]["path"]) != actual["sha256"]):
                raise ValueError("A actual commands do not match the full native receipt")
            if digest(Path(actual["file"])) != actual["sha256"]:
                raise ValueError("The native actual command file changed")
            metrics = official["models"][name]
            source = path.parent / name / "per-scene.csv.gz"
            if digest(source) != metrics["files_sha256"][source.name]:
                raise ValueError("The complete native per-request scores changed")
            data = pd.read_csv(source, dtype={"token": str}).set_index("token")
            if set(data.index) != set(ordered) or not data.index.is_unique:
                raise ValueError("Wrong physical simulation population")
            frame = data.loc[ordered]
            value, weight = frame.score.to_numpy(), frame.weight.to_numpy()
            stage1 = np.stack([value[ix] for ix, _ in combinations])
            stage2 = np.stack([[np.average(value[ix], weights=weight[ix]) for ix in p] for _, p in combinations])
            group_values = np.column_stack(((stage1 * stage2).mean(1), stage1.mean(1), stage2.mean(1))) * 100
            if not np.allclose(group_values.mean(0), [metrics[k] for k in ("value", "stage1", "stage2")],
                               atol=1e-8, rtol=0):
                raise ValueError("Cannot reproduce native EC and stage grouping")
            logs = [frame.iloc[first[0]].log_name.rsplit("_", 2)[0] for first, _ in combinations]
            if len(set(logs)) != 34 or (recordings is not None and logs != recordings):
                raise ValueError("Expected exact same 34 original recordings")
            recordings = logs
            outputs[name] = (group_values, actual["sha256"], bind(source))
    names = shortlist["eligible"]
    qualified = [name for name in names if outputs[name][0][:, 0].mean() >= 45]
    chosen = max(qualified, key=lambda name: shortlist["tested"][name]["value"]) if qualified else lock["name"]
    result = {
        "coverage": {"requests": 5912, "groups": 225, "recordings": 34},
        "A_NAVSIM_v1_screen": bind(ROOT / "v1-accepted.json"),
        "A_NavHard_native": bind(primary),
        "B_NavHard_native": bind(NATIVE_B),
        "same_group_protocol_EC_included": True,
        "full_configs_evaluated": len(names),
        "ruling": {"qualified_v1_and_NavHard": qualified, "retain_A_if_none": lock["name"], "proposed_A": chosen},
        "rows": {},
    }
    for name, (scores, forecast, log) in outputs.items():
        diff = scores - outputs[B][0]
        raw = {
            "v1": shortlist["tested"][name]["value"] if name != B else 93.41191771477301,
            "native_forecast_sha256": forecast,
            "native_matrix": log,
        }
        for j, key in enumerate(("NavHard", "stage1", "stage2")):
            raw[key] = float(scores.mean(0)[j])
            raw[key + "_minus_B"] = intervals(diff[:, j], np.asarray(recordings))
        result["rows"][name] = raw
    unchanged(TRANSFER / "navhard-accepted.json", result)
    print(chosen, {name: (r["v1"], r["NavHard"]) for name, r in result["rows"].items()}, flush=True)


def hug():
    source = str(TASK / "src/edge_evening")
    if source not in sys.path:
        sys.path.insert(0, source)
    from hug_pairs import METRICS, episode
    from hug_transfer_decomposition import IDENTITY, summarize

    lock = read(TRANSFER / "frozen.json")
    a = lock["arm"]
    controls = (B, "expert", "anchor-bc-mean-pure-control", "six-hard-mean")
    rows, proof = {}, {}
    for arm in (a, *controls):
        root = HUG / arm / "full"
        done, protocol = root / "complete.json", root / "protocol.json"
        receipt = read(done)
        if (receipt["scenes"] != 436 or receipt["reconstructions"] != 81
                or receipt["controller"] != "corrected_heading_v1"):
            raise ValueError("Incorrect corrected-heading HUG population")
        if arm == a:
            authority = read(protocol)
            claimed = authority["models"][a]
            if (claimed["plugin_sha256"] != lock["actor"]["sha256"] or claimed["weights_sha256"] != lock["weights"]["sha256"]
                    or receipt["protocol_sha256"] != digest(protocol)):
                raise ValueError("The real A actor did not match its formal NAVTEST identity")
        leaves = sorted((root / "episodes" / arm).glob("*/*/accepted.json"))
        with ThreadPoolExecutor(8) as tasks:
            rows[arm] = dict(tasks.map(episode, leaves))
        if len(rows[arm]) != 436 or not np.isclose(np.mean([r["metrics"]["hdscore"] for r in rows[arm].values()]),
                                                   receipt["scores"]["hdscore"], atol=1e-12, rtol=0):
            raise ValueError("Native summary and scenario rows disagree")
        proof[arm] = {"native": bind(done), "protocol": bind(protocol), "scores": receipt["scores"]}
    keys = sorted(rows[a])
    conditions = [tuple(rows[a][key][field] for field in IDENTITY) for key in keys]
    recordings = np.asarray([row[-1] for row in conditions])
    dataset = np.asarray([x.split("/", 1)[0] for x in recordings])
    parts = {s: dataset == s for s in np.unique(dataset)}
    parts["all"] = np.ones(len(keys), dtype=bool)
    if len(set(recordings)) != 81 or len(parts) != 5:
        raise ValueError("Wrong reconstruction strata")
    matrix = {}
    for arm, history in rows.items():
        if set(history) != set(keys) or [tuple(history[key][field] for field in IDENTITY) for key in keys] != conditions:
            raise ValueError("Raw HUG observations, seed, controller or initial state differ")
        matrix[arm] = np.asarray([[history[key]["metrics"][m] for m in METRICS] for key in keys])
    actual = matrix[a]
    differences = {}
    for arm in controls:
        ref = matrix[arm]
        route = (actual[:, 1] - ref[:, 1]) * (actual[:, -1] + ref[:, -1]) / 2
        quality = (actual[:, -1] - ref[:, -1]) * (actual[:, 1] + ref[:, 1]) / 2
        delta = actual[:, 0] - ref[:, 0]
        if not np.allclose(route + quality, delta, atol=4e-7, rtol=0):
            raise ValueError("The official HUG route/quality product did not close")
        data = np.column_stack((delta, quality, route))
        differences[arm] = {k: summarize(data[picked], recordings[picked], np.random.default_rng(271160))
                            for k, picked in parts.items()}
    unchanged(TRANSFER / "hug-accepted.json", {
        "A": a, "same_A_as_native_NAVTEST": bind(TRANSFER / "frozen.json"),
        "controller": "corrected_heading_v1", "episodes": 436, "reconstructions": 81,
        "runs": proof, "A_minus_fixed_native_comparators": differences,
        "identical_initial_conditions_and_pairing": True,
    })
    print(a, proof[a]["scores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("navhard", "hug"))
    {"navhard": navhard, "hug": hug}[parser.parse_args().suite]()
