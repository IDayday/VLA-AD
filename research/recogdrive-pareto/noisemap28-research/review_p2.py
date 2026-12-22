"""Paired checks from published aggregates. No inference across training seeds."""
from pathlib import Path
import argparse
import json
import math

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"noisemap27-intent-results/data/p2"


def check(ok):
    if not ok:
        raise ValueError("unexpected Noisemap27 archive")


def read(name):
    return json.loads((DATA/(name+".json")).read_bytes())


def evidence():
    new = read("redraw")
    review = {}
    for stem in ("D0-S","D0-R","neg-S","neg-R"):
        src = read(stem)
        arms = src["arms"]
        check(len(arms)==13 and src["seed"]==19 and src["eval_logs"]==13)
        contrast = src["paired"]["P4 minus top3"]
        curves = {}
        for k,v in arms.items():
            check(v["feedback"]==32768)
            s = [v["curve"][str(j)][0] for j in range(0,32769,4096)]
            area = sum(a+b for a,b in zip(s,s[1:]))/16
            check(abs(area-v["levels"]["avgS"][0])<1.e-5)
            diag = v["diagnostics"]
            check(math.isclose(diag["total_loss"],diag["identification_loss"]+
                               diag["unvisited_loss"],abs_tol=1.e-6))
            curves[k] = dict(final=s[-1],area_gain=area-s[0],last3=sum(s[-3:])/3,
                            F=v["levels"]["F"][0],new_S=new[stem]["levels"][k]["S"][0],
                            cosine=diag["batch_cosine_mean"],batch_mse=diag["batch_mse"],
                            unvisited=diag["unvisited_loss"],identification=diag["identification_loss"],
                            acquisition=diag["total_loss"])
        diff = {k:v-curves["top3"][k] for k,v in curves["P4"].items()}
        check(abs(diff["area_gain"]-contrast["avgS"][0])<1.e-5)
        check(abs(diff["final"]-contrast["S"][0])<1.e-5)
        p = arms["P2"]["diagnostics"]
        review[stem] = dict(arms=curves,P4_minus_top3=diff,
            P4_minus_top3_paired=dict(old=contrast["S"],area=contrast["avgS"],
                new=new[stem]["paired"]["P4 minus top3"]["S"]),
            P2_trace_reduction_pct=100*(1-p["paired_estimator_trace"]/p["uniform_same_policy_trace"]))
    return dict(scope="Only 64 updates of a residual linear router, 2048 scenes, one seed. "
        "Training diagnostics include held-out redraw estimates of selection costs. "
        "Positive acquisition means a cost. last3 averages checkpoints 48,56,64 descriptively. "
        "Area is normalized by feedback. Other contrasts are based on archived paired log bootstraps. "
        "P2 trace is a within-policy empirical conditional noise model, not total optimization variance.",
        physical_training_scores=2*2048*8*16,logical_per_arm=2048*16,controls=review)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = evidence()
    if parser.parse_args().check:
        check(data==json.loads((HERE/"review_p2.json").read_bytes()))
        print("PASS 52 curves, matched P4/Top3 and feedback budgets")
    else:
        print(json.dumps(data,indent=1,sort_keys=True,allow_nan=False))
