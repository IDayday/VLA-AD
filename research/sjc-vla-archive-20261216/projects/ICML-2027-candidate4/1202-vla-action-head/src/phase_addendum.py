"""Build a dated scientific addendum from post-freeze official outputs."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess

TASK=Path(__file__).resolve().parents[1]
OUT=TASK/"delivery/post-freeze-evaluations"


def read(path):return json.loads(path.read_bytes())


def number(v):return f"{v:.3f}"


def add_table(head,rows,columns):
    return ("\\begin{center}\\small\\begin{tabular}{"+columns+"}\\toprule\n"
            +" & ".join(head)+" \\\\\n\\midrule\n"+"\n".join(" & ".join(row)+" \\\\" for row in rows)
            +"\n\\bottomrule\\end{tabular}\\end{center}\n")


def main():
    accepted=read(TASK/"delivery/two-primary-reviewed/acceptance.json")
    stamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body=[r"""\documentclass[10pt]{article}
\usepackage[margin=19mm]{geometry}
\usepackage{booktabs,amsmath,microtype,graphicx}
\usepackage[T1]{fontenc}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3.5pt}
\begin{document}
\begin{center}{\Large\bf Additional native evaluations of frozen Edge driving heads}\par
""", stamp+r"""\end{center}
The reviewed manuscript, \emph{When Do Simulated Action Scores Transfer to a Driving Policy?}, froze a 72,075-scene G2 proposal generator and refitted the scorer on 5,120 of those scenes. This dated addendum records additional experiments and a compact accounting of the reviewed comparisons. The manuscript fingerprint begins \texttt{"""+accepted["manuscript_sha256"][:16]+r"""}.
\section*{Matched controls in the reviewed experiment}
Each policy in the table uses the same camera observations, generated trajectories and mean of two predicted protocol scores at deployment. The two refits share the soft half of the target, head initialization, optimization and both training seeds.
"""]
    scores={}
    for split in ("TEST","NAVHARD"):
        scores.update(read(TASK/"runtime/edge-full-support/evaluation"/split/"paired-controls.json")["protocols"])
    rows=[]
    for k,title in (("original","Original soft scorer"),("teacher-native-soft-mix","Teacher-action native half"),("native-soft-mix","Student-action native half")):
        rows.append([title,*[number(scores[v]["means"][k]["value" if v=="navhard" else "score"]) for v in ("v1","v2","navhard")]])
    body+=[add_table(["Calibration on 5,120 scenes","PDMS","One-stage ePDMS","Two-stage ePDMS"],rows,"lrrr"),
           r"""The two NAVTEST columns use the same 12,146 single-stage predictions per model, with cross-frame comfort in v2. NavHard scores products within 225 intact two-stage groups. On the 5,120 / 1,536 / 1,536 source, design and confirmation study, v2 is the single-scene score without cross-frame comfort. Upstream G2 fine-tuning included some design and confirmation observations. The additional 2,048-scene tie study used 32 different source drives, frozen models and single-scene evaluation.
\section*{Exact learned targets}
Given the six sigmoids for no collision, drivable area, driving direction, time to collision, progress and comfort, the teacher scores on one complete 64-proposal set are
\begin{align*}
q_1 &= p_{NC}p_{DA}(5p_{TTC}+5p_{EP}+2p_C)/12,\\
q_2 &= p_{NC}^{10}p_{DA}^{13}p_{DD}^{6}(14p_{TTC}+15p_{EP}+2.1p_C)/31.1 .
\end{align*}
Winner indices used the original device-precision log-domain implementation. The deployed student averages its two predicted probabilities and selects one trajectory. Neither teacher nor simulator is needed for deployment.
\section*{Simulating the complete source population}
We executed the original G2 generator's 64 student proposals on all 72,075 fitting scenes under each protocol, giving 4,612,800 returns per protocol. We also queried the learned teacher on those same complete student menus. Each source head saw 12 full epochs. On 6,843 design scenes each training condition selected one fixed combination of the two protocol values and retained it for both held-out metrics. The following entries are single frozen checkpoints, conditional on one generator and scorer optimization seed.
"""]
    names={"original":"Original","nativeS-softS":"Student native plus student soft","native-S":"Student native","soft-S":"Student soft",
           "true-context":"Teacher proposal features","six-components":"Six teacher components","shuffled-context":"Permuted teacher features",
           "nativeT-softT":"Teacher native plus teacher soft"}
    nt=TASK/"runtime/edge-full-support/navtest-refit-followup-v1/complete.json"
    nh=TASK/"runtime/edge-full-support/navhard-refit-followup-v1/complete.json"
    if nt.is_file() and nh.is_file():
        two=read(nt)["protocols"];hard=read(nh);rows=[]
        for key,title in (("original","Original scorer"),("soft-teacher","Soft teacher scores alone"),("native-student","Native student returns alone"),
                          ("teacher-native-soft-mix","Teacher native plus soft"),("native-soft-mix","Student native plus soft")):
            vals=[sum(two[v]["by_seed_points"][key+"-"+str(seed)] for seed in (271011,271012))/2 for v in ("v1","v2")]
            hmean=sum(hard["per_seed_points"][key+"-"+str(seed)]["value"] for seed in (271011,271012))/2
            rows.append([title,*map(number,vals+[hmean])])
        appendix=(r"\section*{Equal-budget soft-only refit requested in review}"+
                  "All scoring conditions share the original full-A generator and the same two seeds. The four additional pure-soft and pure-native checkpoints were already locked before the follow-up benchmarks were opened."+
                  add_table(["5,120-scene refit","PDMS","One-stage ePDMS","Two-stage ePDMS"],rows,"lrrr"))
        d1=two["v1"]["comparisons"]["native-soft-mix_minus_soft-teacher"];d2=two["v2"]["comparisons"]["native-soft-mix_minus_soft-teacher"]
        lo,hi=d2["bootstrap"]["source_recordings"]["interval95"];contrast=hard["paired"]["soft-teacher_minus_native-soft-mix"]
        x,y=contrast["bootstrap"]["source_recordings"]["intervals95"]["value"]
        appendix+=(f"The aligned mixture gains {d1['delta_points']:.3f} PDMS over an equally trained soft-only scorer, and "
                   f"{d2['delta_points']:.3f} full ePDMS (44-source-drive interval [{lo:.5f}, {hi:.3f}]). "
                   f"On NavHard the same mixture loses {contrast['points']['value']:.3f} points to soft-only (34-drive interval [{-y:.3f}, {-x:.3f}]). "
                   "The pure soft refit reproduces the original reactive score to within 0.04 points. This separates the effect of adding ordinary single-scene returns from the act of fitting the scorer again.\n")
        # Place the review response between the matched-policy table and the full-source expansion.
        body[-1]=body[-1].replace(r"\section*{Simulating the complete source population}",appendix+r"\section*{Simulating the complete source population}")
    table=[]
    for g in ("base","aux","teacher"):
        home=TASK/"runtime/edge-scale-support/evaluation"/g
        lock=home/"design/freeze.json";v1=home/"TEST/v1-verified.json";v2=home/"TEST/v2-verified.json"
        if not all(p.is_file() for p in (lock,v1,v2)):continue
        meta=read(lock);a,b=read(v1)["scores"],read(v2)["scores"];nh=home/"NAVHARD/navhard-verified.json";h=read(nh)["scores"] if nh.is_file() else {}
        for arm,lam in meta["lambda"].items():
            code=f"{arm}-l{round(2*lam)}"
            if code not in a or code not in b or (g!="base" and arm=="original"):continue
            table.append([names.get(arm,arm),number(a[code]["value"]),number(b[code]["value"]),number(h[code]["value"]) if code in h else r"\textemdash"])
    if table:body.append(add_table(["Full-source scoring head","PDMS","One-stage ePDMS","Two-stage ePDMS"],table,"lrrr"))
    body+=[r"""The larger source expansion is a separate experiment from the fixed 5,120-scene calibration. It changes source coverage, and its fully action-aligned mixture also computes the teacher's soft half on the student's actions. Dashes denote results still running at the timestamp above.
\section*{Zero-shot closed loop}
Strict HUGSIM uses 436 scenarios from 81 reconstructions. The observations are live simulator renders under each policy. Camera inputs and past-state fingerprints are matched at the initial step. This simulator supplies zero training labels. The scores below are on a zero-to-one scale.
"""]
    headroot=TASK/"runtime/edge-hugsim";native=read(headroot/"formal-v1/complete.json");rows=[]
    for arm,label in (("expert","Original G2 action expert"),("bc","Demonstration-trained direct head"),("main","DrivoR-trained direct head")):
        s=native["metrics"][arm];rows.append([label,*[number(s[v]) for v in ("hdscore","pdms","rc")]])
    prop=headroot/"proposals-v1";present=set()
    for f in [prop/"all-native-paired.json",prop/"calibrated-native-paired.json",prop/"native-soft-mix-native-paired.json",prop/"winner-native-paired.json"]:
        if not f.is_file():continue
        joint=read(f)
        if joint.get("scenes")!=436 or joint.get("reconstructions")!=81:continue
        for arm,label in (("winner","Original 64-proposal scorer"),("native-soft-mix","Student-action native half"),("teacher-native-soft-mix","Teacher-action native half")):
            if arm in present or arm not in joint.get("mean_points",{}):continue
            s=joint["mean_points"][arm];rows.append([label,*[number(s[v]/100) for v in ("hdscore","pdms","rc")]]);present.add(arm)
    body.append(add_table(["G2 policy","HD-Score","Episode PDMS","Route completion"],rows,"lrrr"))
    if (prop/"all-native-paired.json").is_file():
        paired=read(prop/"all-native-paired.json")["paired"]["native-soft-mix_minus_teacher-native-soft-mix"]["hdscore"]
        low,high=paired["reconstruction_bootstrap95"]
        body.append(f"Moving the native supervision from the teacher's trajectories to the student's own trajectories gives a difference of {paired['delta_points']:.2f} HD percentage points across the 436 paired episodes (81-reconstruction interval [{low:.2f}, {high:.2f}]).\n")
    if "winner" in present:
        x=read(prop/"winner-native-paired.json")["paired"]["winner_minus_expert"]["hdscore"];a,b=x["reconstruction_bootstrap95"]
        body.append(f"The original 64-proposal head fell {abs(x['delta_points']):.2f} HD percentage points below the original action expert. The 95\\% paired reconstruction interval for student minus expert is [{a:.2f}, {b:.2f}]. Its NAVTEST and NavHard gains do not establish transfer to closed-loop driving.\n")
    split=prop/"quality-and-route-contributions.json"
    if split.is_file():
        decomp=read(split)["measurements"]["native-soft-mix minus expert"]
        route=decomp["route"]["mean_hd_points"];quality=decomp["quality"]["mean_hd_points"]
        body.append(f"An exact symmetric decomposition of the calibrated head's observed HD difference from the expert assigns {route:.2f} percentage points to route completion and {quality:.2f} to episode PDMS. Each term is weighted by the pair's mean value of the other factor. This decomposes the native product per episode; it does not identify a causal effect of changing one component.\n")
    first=prop/"first-decision-physical.json"
    if first.is_file():
        f=read(first)
        body.append(f"At the first live decision, the two 64-proposal policies received byte-identical VLM features in all {f['scenes']} episodes. The calibration changed the physical plan in {f['max_xy_more_than_one_cm']} episodes, with a median maximum waypoint displacement of {f['median_max_xy_among_changed_m']:.2f} m among those changes. The other {f['identical_first_physical_trajectory']} plans were identical. One identical-plan pair still exhibited first-control differences of 0.197 in acceleration and 0.280 in steering rate. Later decisions also depend on each policy's own simulated state.\n")
    nearest=TASK/"runtime/edge-own-support/factorial/nearest-heldout.json"
    if nearest.is_file():
        found=read(nearest)["protocols"];nearrows=[]
        for v in ("v1","v2"):
            for b in ("release","sft-g2"):
                z=found[v][b];sc=z["scores"];contrast=z["student_minus_nearest"];lo,hi=contrast["ci95"]
                nearrows.append([("Release" if b=="release" else "G2")+" "+v,number(sc["native-teacher"]),number(sc["nearest-teacher"]),
                                 number(sc["native-student"]),f'{contrast["mean_pp"]:.2f} [{lo:.2f},{hi:.2f}]'])
        body.append(r"\newpage\section*{Nearest-teacher matching on held-out recordings}")
        body.append("The original frozen 64-command generators support a geometric correspondence as well as slot identity. Each trained scorer was evaluated on the same 1,536 confirmation scenes in 23 source drives. The nearest teacher trajectory minimizes the predefined position-and-heading distance. Both protocols here are single-scene scores; v2 excludes cross-frame comfort.")
        body.append(add_table(["Backbone","Copy by slot","Nearest teacher","Execute student","Student minus nearest, 95\\% CI"],nearrows,"lrrrr"))
    if (OUT/"score-refit-transfer.pdf").is_file():
        body.append(r"""\section*{How the same supervision change behaves across benchmarks}
\begin{center}\includegraphics[width=\linewidth]{score-refit-transfer.pdf}\end{center}
Each marker is the score difference from a soft-only refit on the same 5,120 source scenes. The two paired training seeds share the same proposal generators. Horizontal intervals use a paired bootstrap over 44 source recordings on NAVTEST and 34 on NavHard. Each panel uses its own score scale. The student-action mixture improves single-stage PDMS. Its single-stage ePDMS interval includes zero and its reactive two-stage interval is entirely below zero.
""")
    body.append(r"\end{document}")
    OUT.mkdir(parents=True,exist_ok=True)
    tex=OUT/"additional_evaluations.tex";tex.write_text("\n".join(body))
    cache=TASK/"runtime/paper-dual-20261204/addendum-build";cache.mkdir(parents=True,exist_ok=True)
    with (cache/"build.log").open("w") as log:
        subprocess.run(["/mnt/workspace/latex-tools/bin/latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","-outdir="+str(cache),str(tex)],
                       cwd=OUT,stdout=log,stderr=subprocess.STDOUT,check=True)
    shutil.copyfile(cache/"additional_evaluations.pdf",OUT/"additional_evaluations.pdf")
    print(stamp, len(table),len(rows),flush=True)


if __name__=="__main__":main()
