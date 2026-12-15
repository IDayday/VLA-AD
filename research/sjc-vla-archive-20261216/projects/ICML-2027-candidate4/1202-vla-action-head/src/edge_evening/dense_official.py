"""Apply the same native protocol validators to the complete-menu intervention."""
import argparse
from dense import ROOT
import official
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["score","stats"]);p.add_argument("split",choices=["TEST","NAVHARD"]);p.add_argument("--protocol",choices=["v1","v2","navhard"]);a=p.parse_args()
    official.ROOT=ROOT
    if a.action=="score":official.score(a.split,a.protocol)
    else:official.summarize(a.split)
