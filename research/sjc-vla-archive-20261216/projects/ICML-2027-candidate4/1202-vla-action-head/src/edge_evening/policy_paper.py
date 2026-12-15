"""Render the prospective source-selected policy checks and matched HUGSIM controller results."""
import json
from pathlib import Path
from reading_draft import T,PAPER,table

def load(p):return json.loads(p.read_bytes())
def standard(v):return f"{v:.2f}"
def delta(digits,d):
    return f"{d['diff']:+.{digits}f} [{d['ci95'][0]:.{digits}f}, {d['ci95'][1]:.{digits}f}]"
CLABELS=[("reviewed","Calibrated scorer, fixed seed"),("original","Original 64-slot proposer"),("teacher-mixed","Matched teacher-action mixture"),
         ("six-component","Full-source six-component score"),("credible-ties/drivor-mean","Mean of three DrivoR direct heads"),
         ("credible-ties/central-e25","Near-tie center of the admissible set"),("credible-ties/behavior-e25","Near-tie choice closest to the behavior head"),
         ("credible-ties/behavior-e50-fallback","Behavior choice with source-distance fallback")]
HLABELS={"expert":"Original G2 expert","bc":"Demonstration-trained direct head","main":"DrivoR direct head, first seed",
         "winner":"Original 64-slot proposer","teacher-native-soft-mix":"Matched teacher-action scorer","native-soft-mix":"Calibrated student-action scorer",
         "world-point-v2":"Single trajectory, same World4Scorer teacher","drivor-mean":"Mean of three DrivoR direct heads","six-components-guard":"Six-component scorer with support fallback",
         "compact-behavior":"Feasible-set demonstration distillation","compact-continuation":"Matched DrivoR continuation",
         "kinematic-forward":"Nonnegative-speed joint motion head","kinematic-signed":"Matched signed-speed motion head",
         "kinematic-source-target":"New-action native supervision","kinematic-old-target":"Old-action native supervision"}
def main():
    root=T/"results/evening-scorecard";body=[]
    navfile=root/"navsim.json"
    if navfile.exists():
        nav=load(navfile)["protocols"]
        body.append(r"""\subsection{Selecting among current actions with nearly equal estimated returns}\label{app:tie_readout}
We froze a second source-only decision rule after observing the limitations of the original model. A whole-trajectory anchor averages three independently fitted direct students of DrivoR. For each of the 64 currently generated actions, we compare the two predicted returns to those of the ordinary six-component winner. We keep an action when neither return is more than $\epsilon$ below the winner's corresponding return. Among the admissible actions the behavior rule chooses the closest to the direct anchor, using mean planar distance plus 1.5 times mean absolute wrapped heading difference. A same-menu centrality control instead chooses the action closest on average to other admissible actions. Both preserve a single action from the original generator. A separate transfer rule returns the direct anchor when the chosen action exceeds the training 90th percentile of distance in the same speed and navigation stratum. Computation uses only the current observation and does not use an earlier issued action.
The overall choice on 3,072 source B scenes remained the fixed six-component scorer. Within the registered behavioral and centrality families B selected $\epsilon=0.0025$ for the two rules without fallback. B selected $\epsilon=0.005$ for the behavioral transfer rule. We retain these preselected variants and compare all of them on the same target scenarios. The B objective uses scene-wise v2, which omits cross-frame comfort. The reported NAVTEST ePDMS uses the complete official metric.""")
        rows=[]
        for k,n in CLABELS:
            cols=[nav[v]["models"].get(k) for v in ("v1","v2","navhard")]
            if any(cols):rows.append([n,*[(standard(s["value"]) if s else r"\textemdash") for s in cols]])
        body.append(table(["Fixed deployment policy","PDMS","One-stage ePDMS","NavHard"],rows,"lrrr",
            "Source-selected policies on full NAVTEST and linked reactive NavHard. Each row uses the same forecasts for both NAVTEST metrics. Blank cells indicate an evaluation without a verified full-population result in this version.","tab:near_tie_targets"))
        k="credible-ties/behavior-e25"; other="credible-ties/central-e25"
        if k in nav["v2"]["models"]:
            s=nav["v2"];a=s["models"][k];b=s["models"]["six-component"]
            m1=nav["v1"]["paired"][k+" minus six-component"]["score"];m2=s["paired"][k+" minus six-component"]["score"]
            cm=s["paired"][k+" minus "+other]["score"];dr=s["paired"][k+" minus credible-ties/drivor-mean"]["score"]
            ec=a["components"]["two_frame_extended_comfort"]-b["components"]["two_frame_extended_comfort"]
            body.append(f"The behavioral rule changes PDMS by {delta(3,m1)} and full ePDMS by {delta(3,m2)} relative to the ordinary six-component winner. Relative to the same-eligibility centrality control, the full ePDMS difference is {delta(3,cm)}. Relative to the direct anchor itself the difference is {delta(3,dr)}. The mean cross-frame comfort component over the 10,040 eligible cases increases by {ec:.2f} points over the fixed winner. The marginal means of the other v2 components each change by less than 0.05 points. These per-component summaries are descriptive because the official total also depends on scene-wise multiplicative conditions. Intervals resample the same 44 acquisition recordings for both arms. This extension reuses previously evaluated benchmarks with the decision parameters frozen on source recordings.")
        nh=nav["navhard"]
        if k in nh["models"] and "six-component" in nh["models"]:
            dh=nh["paired"][k+" minus six-component"]["value"]
            body.append(f"On all 225 reactive groups, the behavioral near-tie rule reaches {nh['models'][k]['value']:.2f} and the fixed six-component scorer {nh['models']['six-component']['value']:.2f}. The paired difference is {delta(3,dh)}. This provides support for a single-stage v2 improvement, with no resolved improvement over the fixed scorer on two-stage NavHard.")
    h=root/"hugsim/paired.json"
    if h.exists():
        j=load(h);runs=j["protocols"];rows=[]
        for k,label in HLABELS.items():
            cols=[runs.get(c,{}).get("scores",{}).get(k) for c in ("strict_upstream","corrected_heading_v1")]
            if not any(cols):continue
            rows.append([label,*[f"{s['hdscore']:.3f}" if s else r"\textemdash" for s in cols]])
        body.append(r"""\subsection{Closed-loop transfer under two fixed heading controllers}\label{app:heading_transfer}
Each column below drives the original 436 HUGSIM episodes with a fixed seed and that column's controller throughout each episode. The corrected-heading controller computes the direction to a target waypoint in the expected forward/lateral convention. We verify the source scenario, reconstruction, seed and the complete initial camera and ego inputs for every paired arm. Each HD-Score weights the 436 episodes equally. Intervals use 10,000 paired resamples of the 81 reconstructions.""")
        body.append(table(["G2 policy","Upstream HD","Corrected-heading HD"],rows,"lrr",
            "HUGSIM under two separately fixed controllers. The simulator is driven online from fresh camera observations at every decision. A blank cell has no complete run in this version.","tab:hug_corrected"))
        corr=runs.get("corrected_heading_v1",{})
        if "native-soft-mix minus expert" in corr.get("comparisons",{}):
            d=corr["comparisons"]["native-soft-mix minus expert"]["hdscore"]
            body.append(f"Under corrected heading, the calibrated proposer scores {corr['scores']['native-soft-mix']['hdscore']:.3f} HD and the original G2 expert scores {corr['scores']['expert']['hdscore']:.3f}. The matched proposer-minus-expert difference is {d['difference']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]. A change of controller improves the numerical HD of both policies. Within-controller comparisons are needed to measure model differences.")
        strict=runs.get("strict_upstream",{})
        if "native-soft-mix minus world-point-v2" in strict.get("comparisons",{}):
            c=strict["comparisons"]["native-soft-mix minus world-point-v2"]["hdscore"]
            body.append(f"The equal-teacher World4Scorer point student used in the generator comparison also drives all 436 episodes with the upstream controller. It reaches {strict['scores']['world-point-v2']['hdscore']:.3f} HD. The calibrated multi-proposal policy changes HD by {c['difference']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] relative to that student, so the generator-level advantage observed on NavHard does not extend to this live closed-loop comparison.")
    (PAPER/"new_policy_current.tex").write_text("\n\n".join(body)+"\n")
if __name__=="__main__":main()
