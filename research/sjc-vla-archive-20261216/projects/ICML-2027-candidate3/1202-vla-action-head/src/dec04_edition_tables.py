"""Generate the revised paper's appendix tables directly from accepted native evidence."""
import json
from pathlib import Path

from residual_panel import ROOT,read,sha

EVIDENCE=ROOT/"evidence/resume-1204"
PAPER=ROOT/"paper/edition-g/paper/replanning"


def point(v):return f"{100*v:.3f}"


def interval(x):
    lo,hi=x["ci95"]
    return f"{point(x['difference'])} [{point(lo)}, {point(hi)}]"


def table(name,rows):
    text="\n".join(" & ".join(row)+r" \\" for row in rows)+"\n"+r"\bottomrule"+"%\n"
    (PAPER/(name+"-table-rows.tex")).write_text(text)


def main():
    hashes={}
    def load(path):
        p=EVIDENCE/path
        value=read(p)
        if value["status"]!="PASS":raise ValueError("Unverified numerical evidence")
        hashes[str(p.relative_to(ROOT))]=sha(p)
        return value
    roots=load("score-bounded-initials-and-roots.json")["matched_roots"]
    history=load("world4-history-strata.json")
    load("joint-recording-sensitivity.json");load("command-disagreement.json")
    load("interrupted-memory/api-dsw/PASS.json");load("interrupted-memory/api-dsw/precision.json")
    panels={k:load("interrupted-memory/"+k+"/opened.json") for k in ("TUNE-dev","TUNE-confirmation","TEST")}
    recovery=load("unflagged-common-recovery.json")["cohorts"]
    rows=[]
    for key,label in (("TUNE-confirmation","Confirmation"),("TEST","NAVTEST"),("NAVHARD","NavHard")):
        data=recovery[key]
        scores=data["native_scores"]
        refs=("base","reconstructed-all","reconstructed-common","exact-base","actual-recurrent")
        cells=[label,*[point(scores[k]) for k in refs]]
        for ref in ("reconstructed-all","reconstructed-common"):
            frac=data["recovery"][ref]
            lo,hi=frac["interval"]
            cells.append(f"{100*frac['fraction']:.1f} [{100*lo:.1f}, {100*hi:.1f}]")
        rows.append(cells)
    table("recovery",rows)
    rows=[]
    for k,label in (("TUNE-confirmation","Confirmation"),("TEST","NAVTEST"),("NAVHARD","NavHard")):
        d=roots[k];s=d["scores"];effects=d["common_root_minus_unflagged"]
        rows.append([label,f"{d['roots']:,}",point(s["reconstructed-all"]),point(s["reconstructed-common"]),
            interval(effects["sum"]),point(effects["roots"]["difference"]),point(effects["edges"]["difference"])])
    table("root",rows)
    rows=[]
    for k,label in (("root","Sequence start"),("one_edge","One edge"),("two_edges","Two edges"),
                    ("three_or_more_exact","3+ edges, matched"),("three_or_more_discrepant","3+ edges, discrepant"),("overall","All")):
        d=history["by_history"].get(k,history["overall"]);s=d["policies"]
        cells=[f"{point(s[n]['mean_epdms'])} / {s[n]['same_poses_as_online']:,}" for n in ("window-1","window-2","window-3")]
        rows.append([label,f"{d['requests']:,}",*cells,point(s["online"]["mean_epdms"])])
    table("history",rows)
    rows=[]
    for p in (0,5,20,50,100):
        a,b=(panels[k]["pairwise"][f"b01-p{p:02d}"]["score"] for k in ("TUNE-confirmation","TEST"))
        rows.append([str(p)+r"\%",point(a["IL"]),point(a["arm"]),point(b["IL"]),point(b["arm"]),interval(b)])
    table("outage",rows)
    hard=""
    if (EVIDENCE/"interrupted-memory/NAVHARD/opened.json").exists():
        d=load("interrupted-memory/NAVHARD/opened.json");s=d["pairwise"]["b01-p20"]["score"]
        hard=r"""\paragraph{NavHard.}
Each of the 2,956 native chains has one edge. For each original pair we condition on whether its second command is memory-based or reconstructed. This choice determines the comfort shared by both first-stage rows and the endpoint-specific weights for their continuations. Within each synthetic pair, the two native score rows share a comfort observation. Its loss is independent of the original pair. We average its possible row scores before weighting and computing each of the two branch products, then average over the original outcome and 225 groups. For a fixed mixed mask generated at $p=.20$, we independently ran the native evaluator on all 5,912 requests and recovered its score, weight and issued action for each row. At $\beta=.01$, the base restart scored """
        hard+=point(s["IL"])+", and reconstruction scored "+point(s["arm"])+", a difference of "+interval(s)+" points across 34 recordings. The future observations are the released reactive continuations.\n"
    (PAPER/"outage-hard-result.tex").write_text(hard)
    old=read(ROOT/"paper/replanning/build/released-numbers.json")
    old["sources"].update(hashes)
    target=PAPER/"build/released-numbers.json";target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(old,indent=2)+"\n")
    print("Verified numerical sources",len(hashes),"NavHard section",bool(hard),flush=True)


if __name__=="__main__":main()
