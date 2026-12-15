"""Re-use immutable native validators for the independently frozen indifference rule."""
import argparse
import dense_eval
import official
from credible_ties import ROOT
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["capture","panel","score","stats"]);p.add_argument("split",choices=["confirm","TEST","NAVHARD"]);p.add_argument("--protocol",choices=["v1","v2","navhard"]);a=p.parse_args()
    dense_eval.ROOT=ROOT;official.ROOT=ROOT
    if a.action=="capture":dense_eval.capture(a.split)
    elif a.action=="panel":dense_eval.panel(a.split,a.protocol,False)
    elif a.action=="score":official.score(a.split,a.protocol)
    else:official.summarize(a.split)
