"""Run the bound native multistage scorer with full-length input and output scene identities."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import score_policies
from freeze_final import DEST
from score_pack import digest
from final_evaluation import frozen

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=48);args=parser.parse_args()
    sel,models=frozen()
    root=Path("runtime/final-single-navhard-lossless");declarations=[]
    for m in models:
        case=root/m["name"];proof=json.loads((case/"complete.json").read_text());pred=case/"NAVHARD-plans.json"
        if not proof["physical_values_sha256"] or proof["state_sha256"]!=m["sha256"] or digest(pred)!=proof["predictions_sha256"]:raise ValueError("Unbound policy action")
        declarations.append(m["name"]+"="+str(pred))
    native=Path("runtime/features_il_frozen_navhard")
    raw=native/"features_predictions.json"
    if digest(raw)!=json.loads((native/"complete.json").read_text())["predictions_sha256"]:raise ValueError("Unbound public IL")
    declarations.append("public-il="+str(raw))
    keys=sorted(json.loads(raw.read_text()));complete=np.asarray(keys)
    if (len(keys),sum(len(k)==17 for k in keys))!=(5912,5462):raise ValueError("Wrong native stage membership")
    previous_writer=score_policies.write_array
    def write_array(path,values):
        if path.name=="tokens.npy":
            if not np.array_equal(np.asarray(keys,dtype=values.dtype),values):raise ValueError("Scoring order differs from full source keys")
            values=complete
        return previous_writer(path,values)
    output=Path("results/frozen-primary-v1/navhard").resolve()
    with patch.object(score_policies,"write_array",write_array):
        score_policies.evaluate(argparse.Namespace(protocol="navhard",split="NAVHARD",predictions=declarations,panel=None,
                                    smoke=False,workers=args.workers,verify_scenes=4,output=output))
    proof=json.loads((output/"complete.json").read_text())
    if (proof["scenes"],proof["groups"])!=(5912,225) or not np.array_equal(np.load(output/"tokens.npy"),complete):raise ValueError("Incomplete full-length NavHard results")
    print("All 5,912 official scene IDs in 225 intact groups were scored.",flush=True)
if __name__=="__main__":main()
