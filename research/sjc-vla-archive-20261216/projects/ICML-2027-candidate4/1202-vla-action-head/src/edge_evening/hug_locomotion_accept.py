"""Bind each repair flag to an accepted physical HUG episode and its original paired score."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from hug_pairs import main as pair_hug, OUT as SCORECARD, RECENT
from hug_locomotion import ALIAS, STUDY
from transfer_new import digest, read, unchanged


def diagnostics(folder):
    accepted = read(folder / "accepted.json")
    trace = folder / "EDGE_TRACE.json"
    if accepted["trace_sha256"] != digest(trace):
        raise ValueError("The applied repair trace changed")
    data = read(trace)["steps"]
    if accepted["frames"] != len(data):
        raise ValueError("Missing an actual closed-loop command")
    total = [row["conditional_longitudinal_projection"] for row in data]
    for row in total:
        if row["triggered"]:
            if row["negative_segments_before"] <= 0 or row["negative_segments_after"] != 0:
                raise ValueError("A triggered command did not remove negative signed segments")
        elif row["negative_segments_before"] != row["negative_segments_after"]:
            raise ValueError("The untriggered command changed")
    return accepted["scenario_id"], {"steps": len(total), "triggered": sum(x["triggered"] for x in total),
            "negative_segments_before": sum(x["negative_segments_before"] for x in total),
            "negative_segments_after": sum(x["negative_segments_after"] for x in total), "native": accepted["official_receipt_sha256"]}


def main():
    controller = "corrected_heading_v1"
    home = RECENT / controller / ALIAS / "full"
    full = home / "complete.json"
    leaves = list((home / "episodes" / ALIAS).glob("*/*/accepted.json"))
    proof = read(full)
    if (len(leaves), proof["scenes"], proof["devices"], proof["reconstructions"]) != (436,436,16,81):
        raise ValueError("Conditional geometry needs official full 436 verification")
    with ThreadPoolExecutor(8) as pool:
        cases = dict(pool.map(diagnostics, (p.parent for p in leaves)))
    pair_hug()
    cross = read(SCORECARD / "paired.json")["protocols"][controller]
    if cross["proofs"][ALIAS] != digest(full):
        raise ValueError("HUGSIM repair native score doesn't bind the real full traces")
    out = {"arm": ALIAS, "native": digest(full), "scenes": len(cases), "reconstructions": 81, "controller": controller,
           "scores": cross["scores"][ALIAS], "relative_to_original": cross["comparisons"][ALIAS+" minus local-nominee"],
           "triggered_episodes": sum(m["triggered"]>0 for m in cases.values()),
           "episode_mean_trigger_fraction": float(np.mean([r["triggered"]/r["steps"] for r in cases.values()])),
           "counts": {k:sum(v[k] for v in cases.values()) for k in ("steps","triggered","negative_segments_before","negative_segments_after")},
           "episodes": cases}
    unchanged(STUDY / "hugsim-native-paired.json", out)
    print(json.dumps({k:v for k,v in out.items() if k!="episodes"}),flush=True)


if __name__ == "__main__":
    main()
