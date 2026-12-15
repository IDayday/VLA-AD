"""Re-evaluate measured HUG transfer outside the reconstructions used by each search panel."""

import json
import numpy as np

from recording_selection import TASK, digest


def main():
    source = TASK / "runtime/edge-target-explore"
    directory = TASK / "results/evening-scorecard/hugsim/episodes/corrected_heading_v1"
    names = ("anchor-bc-mean-joint-a33", "anchor-bc-mean-pure-control")
    ledgers = {}
    for name in names:
        data = json.loads((directory / f"{name}.json").read_bytes())
        if digest(TASK / data["source"]) != data["proof"]:
            raise ValueError("The per-episode registry points at a different native run")
        ledgers[name] = data["episodes"]
    ids = sorted(ledgers[names[0]])
    if len(ids) != 436 or set(ids) != set(ledgers[names[1]]):
        raise ValueError("Unequal HUGSIM populations")
    identity = ("first","scenario","seed","session_seed","controller","reconstruction")
    for case in ids:
        if any(ledgers[names[0]][case][field] != ledgers[names[1]][case][field] for field in identity):
            raise ValueError("Different initial observation, seed, or reconstruction")
    reconstruction = np.array([ledgers[names[0]][case]["reconstruction"] for case in ids])
    measured = np.array([[ledgers[n][case]["metrics"]["hdscore"] for n in names] for case in ids])
    panels = {}
    sources = {}
    for label, path in (("four_first_readouts",source/"hug-panel.json"),
                        ("two_references",source/"anchor-probe/hug-roster.json")):
        current = json.loads(path.read_bytes())["scenes"]
        for row in current:
            if ledgers[names[0]][row["scenario_id"]]["reconstruction"] != row["reconstruction"]:
                raise ValueError("Selection roster disagrees with native episode identity")
        panels[label] = {r["reconstruction"] for r in current}
        sources[label] = digest(path)
    if len(panels["four_first_readouts"]) != 16 or len(panels["two_references"]) != 32:
        raise ValueError("Unexpected number of tuning reconstructions")
    checks = {}
    for label, omitted in (("outside_the_32_reference_reconstructions",panels["two_references"]),
                           ("outside_both_explicit_panels",set.union(*panels.values()))):
        mask = np.array([r not in omitted for r in reconstruction])
        groups, ix, n = np.unique(reconstruction[mask],return_inverse=True,return_counts=True)
        x = measured[mask]
        delta = x[:,0] - x[:,1]
        draws = np.random.default_rng(271150).multinomial(len(groups),np.full(len(groups),1/len(groups)),10000)
        ci = np.quantile(draws @ np.bincount(ix,weights=delta) / (draws @ n),[.025,.975])
        checks[label] = {"episodes": len(x), "reconstructions": len(groups), "removed_reconstructions": len(omitted),
                         "mixed": float(x[:,0].mean()), "pure": float(x[:,1].mean()), "difference": float(delta.mean()),
                         "ci95": ci.tolist(), "by_source": {
                             domain: int(sum(r.startswith(domain+"/") for r in reconstruction[mask]))
                             for domain in ("kitti360","nuscenes","pandaset","waymo")}}
    result = {"scope": "Post-hoc removal of entire reconstructions from the two explicit HUGSIM search panels. Other earlier full-suite observations informed study development.",
              "panels": sources, "native_ledger_sha256": {n:digest(directory/f"{n}.json") for n in names},
              "checks": checks}
    path = TASK/"results/evening-scorecard/matched-reference-transfer/reconstruction-holdout.json"
    if path.is_file() and json.loads(path.read_bytes()) != result:
        raise ValueError("Frozen reconstruction-held-out comparison changed")
    path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(checks)


if __name__ == "__main__":
    main()
