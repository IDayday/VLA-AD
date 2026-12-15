"""Count the registered severe events in verified native v2 request rows."""

import argparse
import csv
import gzip
import math

import numpy as np

from opportunity import SAFETY
from source_panel import ROOT, bind, once, read, sha


PROTOCOLS = {"TEST": "v2", "NAVHARD": "navhard"}
ANCHOR = "drivor-mean"


def read_events(path, count):
    events = {}
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            values = [float(row[name]) for name in SAFETY]
            if row["token"] in events or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError(f"Invalid safety row in {path}")
            events[row["token"]] = [v <= 0.5 for v in values]
    if len(events) != count:
        raise ValueError(f"Incomplete native safety coverage in {path}")
    return events


def summarize(split):
    protocol = PROTOCOLS[split]
    home = ROOT / "official" / split
    native_home = home / f"native-{protocol}"
    signature = home / f"{protocol}-verified.json"
    native_path = native_home / "complete.json"
    native, signed = read(native_path), read(signature)
    if (signed["native_sha256"] != sha(native_path) or signed["export_sha256"] != sha(home / "exports.json")
            or signed["rows"] != native["scenes"] or not native["full_split_covered"]
            or signed["groups"] != native["groups"]):
        raise ValueError("Native request rows are not bound to the full target roster")
    models, roster = {}, None
    for arm, proof in native["models"].items():
        path = native_home / arm / "per-scene.csv.gz"
        if sha(path) != proof["files_sha256"][path.name]:
            raise ValueError(f"Changed native safety metrics for {arm}")
        rows = read_events(path, signed["rows"])
        if roster is None:
            roster = sorted(rows)
        if sorted(rows) != roster:
            raise ValueError(f"Changed native safety roster for {arm}")
        models[arm] = np.array([rows[token] for token in roster], dtype=bool)
    events = {arm: models[physical] for arm, physical in signed["aliases"].items()}
    anchor = events[ANCHOR].any(axis=1)
    severity = {}
    for arm, metrics in events.items():
        bad = metrics.any(axis=1)
        severity[arm] = {"severe": int(bad.sum()), "added_vs_anchor": int((bad & ~anchor).sum()),
                         "avoided_vs_anchor": int((anchor & ~bad).sum()),
                         "component_counts": dict(zip(SAFETY, metrics.sum(axis=0).tolist(), strict=True))}
    contrasts = {}
    idm = events["learned-idm"].any(axis=1)
    for name in ("learned-logged", "learned-logged-at-idm-gate", "six-components"):
        comparison = events[name].any(axis=1)
        contrasts[name] = {"added_by_idm": int((idm & ~comparison).sum()),
                           "avoided_by_idm": int((comparison & ~idm).sum())}
    once(home / "safety.json", {"status": "VERIFIED_NATIVE_REQUEST_SAFETY_DIAGNOSTIC", "split": split,
                               "protocol": protocol, "requests": signed["rows"],
                               "official_groups": signed["groups"], "verified": bind(signature),
                               "severe_event_component_max": 0.5, "arms": severity,
                               "direct_idm_comparisons": contrasts})
    print(split, signed["rows"], "native request safety rows per arm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", nargs="+", choices=tuple(PROTOCOLS))
    for target in parser.parse_args().split:
        summarize(target)
