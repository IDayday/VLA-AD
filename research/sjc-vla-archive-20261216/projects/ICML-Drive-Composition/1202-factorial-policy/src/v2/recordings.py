"""Primary paired uncertainty by complete source recording, coalescing time segments."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import contrast
import ec

original_estimate=contrast.estimate


def session(key):
    found=re.fullmatch(r"(.+)_([0-9]+)_([0-9]+)",key)
    if found is None or int(found[2])>=int(found[3]):
        raise ValueError(f"Unexpected NAVSIM recording segment {key}")
    return found[1]


def primary(values,logs,**kwargs):
    return original_estimate(values,np.array([session(x) for x in logs]),**kwargs)


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dirs",nargs="+",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    contrast.estimate=primary
    ec.estimate=primary
    contrast.main()
    split=json.loads((args.dirs[0]/"protocol.json").read_bytes())["split"]
    if split!="NAVHARD":
        ec.main()
    receipt=args.output/"cluster-effects.json"
    j=json.loads(receipt.read_bytes())
    values=pd.read_csv(args.output/"cluster-effects.csv")
    j["segments"]=j["logs"]
    j["logs"]=int(values.loc[(values.metric=="score")&(values.quantity=="cell_aa"),"logs"].iloc[0])
    j["bootstrap"]="5000 draws of whole original recordings; retain all fragments and official scene/mapping weights"
    receipt.write_text(json.dumps(j)+"\n")
    if split!="NAVHARD":
        receipt=args.output/"ec-audit.json"
        j=json.loads(receipt.read_bytes())
        j["pair_segments"]=j["pair_logs"]
        values=pd.read_csv(args.output/"ec-gates.csv")
        j["pair_logs"]=int(values.loc[(values.metric=="ec")&(values.quantity=="aa"),"logs"].iloc[0])
        j["statistic"]="paired 5000-source-recording bootstrap; descriptive equal split among violated gates"
        receipt.write_text(json.dumps(j)+"\n")


if __name__=="__main__":
    main()
