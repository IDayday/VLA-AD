"""Bind each new actual HUG rollout to its own native qualification and pair scenarios."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from hug_pairs import METRICS, episode
from hug_transfer_decomposition import IDENTITY, summarize
from human_v2_reactive import HARD, HOME, HUG_ROOT

B = "proposal-ensemble-se2-mean"
ORIGINAL_REPEAT = TASK / "runtime/edge-target-explore/six-hard-closure/B-independent-replay/corrected_heading_v1"
JOINT_HARD_REPEAT = TASK / "runtime/edge-target-explore/six-hard-closure/same-hardware/hard-replay/corrected_heading_v1"


def obtain(home, name):
    directory = home / name / "full"
    trace = directory / "complete.json"
    config = directory / "protocol.json"
    record = read(trace)
    if (record["scenes"], record["reconstructions"], record["controller"], record["devices"]) != (436, 81, "corrected_heading_v1", 16):
        raise ValueError("Wrong exact native closed-loop test population")
    if record["protocol_sha256"] != digest(config):
        raise ValueError("Changed native configuration after actual online output")
    registered = read(config)
    files = sorted((directory / "episodes" / name).glob("*/*/accepted.json"))
    with ThreadPoolExecutor(9) as workers:
        rows = dict(workers.map(episode, files))
    if len(rows) != 436 or not np.isclose(np.mean([x["metrics"]["hdscore"] for x in rows.values()]),
                                         record["scores"]["hdscore"], atol=1e-12, rtol=0):
        raise ValueError("Raw physical episode receipts cannot reproduce aggregate HUG")
    devices = [read(directory / f"worker-{rank:03d}" / (name + ".device.json"))["uuid"] for rank in range(16)]
    if len(set(devices)) != 16:
        raise ValueError("Native release used a different or incomplete physical layout")
    return rows, {"official": bind(trace), "protocol": bind(config), "controller": record["controller"],
                  "online_head": registered["models"][name], "ordered_16_devices": devices, "scores": record["scores"]}


def report(kind):
    authority = HOME / ("HUG-" + kind + "-release.json")
    declared = read(authority)
    arm = declared["full_nomination"]
    definitions = {
        "incumbent-B": (HUG_ROOT, B), "incumbent-B-repeat": (ORIGINAL_REPEAT, B),
        "incumbent-joint-hard-matched-node": (JOINT_HARD_REPEAT, "six-hard-mean"),
        "native-G2-expert": (HUG_ROOT, "expert"), "same-three-human-BC-direct": (HUG_ROOT, "anchor-bc-mean-pure-control"),
    }
    if kind == "interpolated" and (HUG_ROOT / HARD / "full/complete.json").is_file():
        definitions["same-v2-only-hard"] = (HUG_ROOT, HARD)
    raw, signed = obtain(HUG_ROOT, arm)
    proof = read(HOME / (kind + "-ready.json"))
    measured = signed["online_head"]
    if (proof["closure_identity"] != bind(authority) or proof["weights_sha256"] != measured["weights_sha256"]
            or digest(Path(measured["weights"])) != measured["weights_sha256"] or digest(Path(measured["plugin"])) != measured["plugin_sha256"]):
        raise ValueError("Actual simulated actor differs from the frozen native benchmark head")
    order = sorted(raw)
    conditions = [tuple(raw[t][r] for r in IDENTITY) for t in order]
    groups = np.asarray([c[-1] for c in conditions])
    datasets = np.asarray([s.split("/", 1)[0] for s in groups])
    parts = {s: datasets == s for s in np.unique(datasets)}
    parts["all"] = np.ones(len(order), dtype=bool)
    current = np.asarray([[raw[t]["metrics"][k] for k in METRICS] for t in order])
    pairs, evaluated = {}, {}
    for label, (home, other) in definitions.items():
        rows, stamp = obtain(home, other)
        if set(rows) != set(order) or [tuple(rows[t][r] for r in IDENTITY) for t in order] != conditions:
            raise ValueError("The actual HUG runs did not start on the same image, ego state, scene and seed")
        targets = np.asarray([[rows[t]["metrics"][k] for k in METRICS] for t in order])
        delta = current[:, 0] - targets[:, 0]
        route = (current[:, 1] - targets[:, 1]) * (current[:, -1] + targets[:, -1]) / 2
        quality = (current[:, -1] - targets[:, -1]) * (current[:, 1] + targets[:, 1]) / 2
        if not np.allclose(delta, route + quality, atol=4e-7, rtol=0):
            raise ValueError("Raw native HUG product components do not sum on the matched physical trajectories")
        sample = np.column_stack((delta, quality, route))
        pairs[label] = {k: summarize(sample[mask], groups[mask], np.random.default_rng(271160)) for k, mask in parts.items()}
        evaluated[label] = {**stamp, "same_hardware_uuid_and_rank": stamp["ordered_16_devices"] == signed["ordered_16_devices"]}
    unchanged(HOME / ("HUG-" + kind + "-accepted.json"), {
        "arm": arm, "original_native_NAVSIM_binding": bind(authority), "verified_fmt_hdg": signed, "scenes": 436, "reconstructions": 81,
        "same_initial_conditions": True, "matched_native": evaluated, "route_quality_decomposition_and_paired_CI": pairs,
        "observed_HUG_HD_at_least_0_45": signed["scores"]["hdscore"] >= .45,
    })
    print(arm, signed["scores"]["hdscore"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("hard", "interpolated"))
    report(parser.parse_args().kind)
