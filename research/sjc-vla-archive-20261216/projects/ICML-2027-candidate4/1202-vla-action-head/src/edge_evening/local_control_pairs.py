"""Pair each new local geometry control with the original frozen policy."""

import argparse

import numpy as np
import pandas as pd

import official
from local_controls import NOMINEE, OUTPUTS, ROOT, SPLITS, local_home
from transfer_new import digest, read, unchanged


def inputs(home, protocol, split):
    version = home / f"native-{protocol}"
    path = version / "complete.json"
    native = read(path)
    verified = read(home / f"{protocol}-verified.json")
    ex = read(home / "exports.json")
    required = SPLITS[split]
    if (verified.get("native", verified.get("native_sha256")) != digest(path)
            or native["scenes"] != required or verified["rows"] != required or ex["rows"] != required
            or {k: v["sha256"] for k, v in native["predictions"].items()} != ex["files"]):
        raise ValueError(f"Different native pairing input at {home} {protocol}")
    if split != "confirm" and (not native["full_split_covered"] or
                               verified["export_sha256"] != digest(home / "exports.json")):
        raise ValueError(f"The formal forecast population changed at {home}")
    return version, path, native, ex, verified


def scores(bundle, label, roster=None, mapping=None):
    folder, _, native, export, _ = bundle
    arm = export["aliases"][label]
    if mapping is not None:
        return 100 * official.official_rows(folder, native, arm, roster, mapping)
    csv = folder / arm / "per-scene.csv.gz"
    binding = native["models"][arm]
    if digest(csv) != binding["files_sha256"][csv.name]:
        raise ValueError(f"The native per-scene rows changed for {label}")
    frame = pd.read_csv(csv, dtype={"token": str}).set_index("token").sort_index()
    if (len(frame) != native["scenes"] or not frame.index.is_unique or not frame["score"].between(0, 1).all()
            or not np.isclose(frame["score"].mean() * 100, binding["value"], atol=1.e-8, rtol=0)
            or (roster is not None and not frame.index.equals(roster))):
        raise ValueError(f"Incorrect original or control roster at {csv}")
    return frame


def paired(split):
    where = ROOT / ("evaluations" if split == "confirm" else "official") / split
    earlier = local_home(split)
    hard = split == "NAVHARD"
    metrics = official.METRICS if hard else ("score",)
    protocols = ("navhard",) if hard else ("v2", "v1")
    if hard:
        cohort = official.load_cohort(official.BINDING.read_bytes(), split)
        mapping = official.load_mapping(official.HARD_MAPPING.read_bytes(), cohort, cohort)
        if (len(cohort), len(mapping)) != (5912, 225):
            raise ValueError("Unexpected NavHard official mapping")
    names = (NOMINEE, "hard-behavior", "drivor-mean", "six-components")
    result = {}
    for protocol in protocols:
        old, new = inputs(earlier, protocol, split), inputs(where, protocol, split)
        full = {**{name: old for name in names}, **{name: new for name in OUTPUTS}}
        if hard:
            log = {token: row["log_name"].rsplit("_", 2)[0] for token, row in cohort.items()}
            recording_pairs = np.array([(log[a], log[b]) for a, b in mapping])
            if not np.array_equal(recording_pairs[:, 0], recording_pairs[:, 1]):
                raise ValueError("NavHard first-stage pair moved recordings")
            recordings = recording_pairs[:, 0]
            realized = {arm: scores(packet, arm, set(cohort), mapping) for arm, packet in full.items()}
        else:
            ref = scores(old, NOMINEE)
            if protocol == "v2":
                roster = ref.index
                recordings = ref.log_name.str.rsplit("_", n=2).str[0].to_numpy()
            rows = {k: scores(v, k, roster) for k, v in full.items()}
            if split == "confirm" and protocol == "v2" and any(
                row["two_frame_extended_comfort"].notna().sum() != 5750 for row in rows.values()
            ):
                raise ValueError("The local geometry control lost source C cross-frame coverage")
            realized = {k: 100 * frame[["score"]].to_numpy() for k, frame in rows.items()}
        rg, ix, count = np.unique(recordings, return_inverse=True, return_counts=True)
        groups = len(rg)
        if groups != {"confirm": 23, "TEST": 44, "NAVHARD": 34}[split]:
            raise ValueError("Unexpected number of independent source recordings")
        draws = np.random.default_rng(271106).multinomial(groups, np.full(groups, 1 / groups), size=10000)
        denom = (draws @ count)[:, None]
        contrasts = {}
        for control in OUTPUTS:
            delta = realized[NOMINEE] - realized[control]
            sums = np.stack([np.bincount(ix, weights=column) for column in delta.T], axis=1)
            ci = np.quantile((draws @ sums) / denom, [0.025, 0.975], axis=0).T
            contrasts[control] = {key: {"diff": float(avg), "ci95": limits.tolist()}
                                  for key, avg, limits in zip(metrics, delta.mean(0), ci, strict=True)}
        result[protocol] = {"original": digest(old[1]), "controls": digest(new[1]),
                            "means_pp": {k: dict(zip(metrics, v.mean(0).tolist(), strict=True)) for k, v in realized.items()},
                            "nominee_minus_control": contrasts}
    unchanged(where / "paired.json", {"status": "LOCAL_GEOMETRY_CONTROLS_PAIRED", "split": split,
              "rows": SPLITS[split], "recordings": groups, "official_groups": len(mapping) if hard else None,
              "geometry": digest(where / "geometry.json"), "results": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=tuple(SPLITS))
    paired(p.parse_args().split)
