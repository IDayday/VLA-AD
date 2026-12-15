"""Use the native policy evaluator on one explicitly bound recording-disjoint TRAIN role."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
T=Path(__file__).resolve().parents[2];S=T/"runtime/edge-full-controls/source-v1";R=T/"runtime/edge-local-consensus"
sys.path.insert(0,str(T/"src"))
import score_policies
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--role",choices=("design","confirm"),required=True)
    ap.add_argument("--protocol",choices=("v1","v2"),required=True);ap.add_argument("--panel",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--predictions",action="append",required=True);ap.add_argument("--workers",type=int,required=True);ap.add_argument("--engineering",action="store_true")
    a=ap.parse_args();source=set(np.load(S/"token.npy")[np.load(S/(a.role+"-rows.npy"))].astype(str))
    population=set(score_policies.load_panel(a.panel));dest=R/("engineering" if a.engineering else "evaluations")/a.role
    if a.panel.resolve()!=dest/"tokens.npz" or not a.output.resolve().is_relative_to(dest) or a.protocol not in ("v1","v2"):
        raise ValueError("Use the signed source-sequence cohort and local isolated output")
    if a.engineering:
        if len(population)!=3 or not population<=source:raise ValueError("Engineering requires three real source frames")
    elif population!=source or len(source)!={"design":6843,"confirm":6895}[a.role]:
        raise ValueError("The full declared source role must be covered")
    for declaration in a.predictions:
        name,filename=declaration.split("=",1)
        if Path(filename).resolve()!=dest/(name+".json"):raise ValueError("Prediction from a different source panel")
    score_policies.evaluate(SimpleNamespace(protocol=a.protocol,split="TRAIN",workers=a.workers,output=a.output,panel=a.panel,predictions=a.predictions,smoke=False,verify_scenes=3 if a.engineering else 16))
if __name__=="__main__":main()
