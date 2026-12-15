"""Collect official paired comparisons for the independent direct-head study."""
import argparse
from pathlib import Path
from feasible import ROOT
import official

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["score","stats"]);p.add_argument("split",choices=["TEST","NAVHARD"]);p.add_argument("--protocol",choices=["v1","v2","navhard"]);a=p.parse_args()
    official.ROOT=ROOT
    if a.action=="score":
        official.score(a.split,a.protocol)
    else:
        # The native summarizer compares a training recipe with the same-compute ordinary continuation.
        native_read=official.read
        def read_with_ordinary_control(path):
            d=native_read(path)
            if Path(path)==ROOT/"frozen-policy.json":
                d["nominees"]["absolute"]=d["nominees"]["ordinary"]
                for n in ("feasible-drivor","treated-soft","nearest-demo"):
                    arm={"feasible-drivor":"feasible-drivor-mean","treated-soft":"feasible-soft-mean","nearest-demo":"nearest-demo-mean"}[n]
                    d["nominees"][n]=arm
            return d
        official.read=read_with_ordinary_control
        official.summarize(a.split)
