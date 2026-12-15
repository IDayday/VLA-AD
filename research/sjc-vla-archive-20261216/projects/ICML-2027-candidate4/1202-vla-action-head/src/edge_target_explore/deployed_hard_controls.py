"""Native same-capacity controls for the two readouts in the 41-page reviewed paper."""

import hashlib
import json
from pathlib import Path

import numpy as np

from recording_selection import per_scene

TASK = Path(__file__).resolve().parents[2]
BASE = TASK / "runtime/edge-target-explore"
OUT = TASK / "results/evening-scorecard/deployed-hard-controls"


def verified_scores(directory, arm):
    path = directory / "complete.json"
    proof = json.loads(path.read_bytes())
    if not proof["full_split_covered"] or proof["scenes"] != 12146:
        raise ValueError("Incomplete native action evaluation")
    frame = per_scene(directory, proof, arm)
    identity = {"arm":arm, "prediction_sha256":proof["predictions"][arm]["sha256"],
                "receipt":str(path.relative_to(TASK)),"receipt_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    return frame, identity


def contrast(left_dir, left_arm, right_dir, right_arm, recording_names):
    left, left_id = verified_scores(left_dir,left_arm)
    right, right_id = verified_scores(right_dir,right_arm)
    if not left.index.equals(right.index) or not left.index.equals(recording_names.index):
        raise ValueError("Different official observation rosters")
    for frame in (left,right):
        if "log_name" in frame and not frame["log_name"].equals(recording_names):
            raise ValueError("Native recording assignments differ")
    groups, inverse, counts = np.unique(recording_names.str.rsplit("_",n=2).str[0],
                                        return_inverse=True,return_counts=True)
    if len(groups)!=44:
        raise ValueError("Unexpected source-recording count")
    delta=100*(left.score.to_numpy()-right.score.to_numpy())
    draw=np.random.default_rng(271654).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    replicates=(draw @ np.bincount(inverse,weights=delta))/(draw @ counts)
    return dict(left=left_id,right=right_id,absolute=[100*left.score.mean(),100*right.score.mean()],
                difference=float(delta.mean()),ci95=np.quantile(replicates,[.025,.975]).tolist())


def main():
    release=json.loads((TASK/"delivery/edge-g2-ab-transfer/evidence.json").read_bytes())["roles"]
    roster, roster_proof = verified_scores(BASE/"anchor-probe/NAVTEST/v2","bc-mean-joint-a33")
    recording_names = roster["log_name"]
    results={}
    for other in ("v1-e25-a00","v1-winner"):
        item=contrast(BASE/"NAVTEST/v1","v1-e25-a33",BASE/"NAVTEST/v1",other,recording_names)
        assert item["left"]["prediction_sha256"]==release["A"]["NAVTEST"]["prediction"]["sha256"]
        results["A/v1 minus "+other]=item
    for protocol in ("v1","v2"):
        for other in ("anchor-bc-mean-hard-control","bc-mean-joint-a16"):
            item=contrast(BASE/"anchor-probe/NAVTEST"/protocol,"bc-mean-joint-a33",
                          BASE/"bc-less-pull/NAVTEST"/protocol,other,recording_names)
            assert item["left"]["prediction_sha256"]==release["B"]["NAVTEST"]["prediction"]["sha256"]
            results["B/"+protocol+" minus "+other]=item
    OUT.mkdir(exist_ok=True,parents=True)
    receipt={"recording_roster":roster_proof,"episodes":12146,"recordings":44,"bootstrap_draws":10000,"comparisons":results,
             "scope":"Pointwise recording intervals for the actual selected A/B policies. The candidate set, score margin, learned reference and selected slot are identical within each alpha contrast. v1-winner instead selects the highest predicted v1 score."}
    (OUT/"native-paired.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for key, row in results.items():
        print(key, row["absolute"], row["difference"], row["ci95"])


if __name__=="__main__":
    main()
