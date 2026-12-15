"""Create a revision of the independently reviewed manuscript from measured subsequent controls."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
import re

T=Path(__file__).resolve().parents[2]
REVIEW=T/"delivery/two-primary-reviewed"
PAPER=T/"runtime/edge-evening/paper"
OUT=T/"delivery/reading-draft-v2"
READOUT_REFERENCES=r"""@inproceedings{meanfuser,
  author = {Wang, Junli and Zheng, Yinan and Liu, Xueyi and Xing, Zebin and Li, Pengfei and Ma, Kun and Ye, Hangjun and Chen, Guang and Li, Guang and Chen, Long and Xia, Zhongpu and Zhang, Qichao},
  title = {{MeanFuser}: Fast One-Step Multi-Modal Trajectory Generation and Adaptive Reconstruction via {MeanFlow} for End-to-End Autonomous Driving},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages = {17884--17893},
  year = {2026},
  url = {https://openaccess.thecvf.com/content/CVPR2026/html/Wang_MeanFuser_Fast_One-Step_Multi-Modal_Trajectory_Generation_and_Adaptive_Reconstruction_via_CVPR_2026_paper.html}
}

@inproceedings{simscale,
  author = {Tian, Haochen and Li, Tianyu and Liu, Haochen and Yang, Jiazhi and Qiu, Yihang and Li, Guang and Wang, Junli and Gao, Yinfeng and Zhang, Zhang and Wang, Liang and Ye, Hangjun and Chen, Long and Li, Hongyang},
  title = {{SimScale}: Learning to Drive via Real-World Simulation at Scale},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages = {36365--36374},
  year = {2026},
  url = {https://openaccess.thecvf.com/content/CVPR2026/html/Tian_SimScale_Learning_to_Drive_via_Real-World_Simulation_at_Scale_CVPR_2026_paper.html}
}

@article{toad,
  author = {Xu, Yihong and Zablocki, Eloi and Yin, Yuan and Ramzi, Elias and Kirby, Ellington and Boulch, Alexandre and Cord, Matthieu},
  title = {Test-Time Trajectory Optimization for Autonomous Driving},
  journal = {arXiv:2606.07170v2},
  year = {2026},
  url = {https://arxiv.org/abs/2606.07170v2}
}
"""

def read(path):return json.loads((T/path).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def interval(x):
    return f"[{x[0]:.2f}, {x[1]:.2f}]"

def table(headers, rows, fmt, caption, label):
    return ("\\begin{table}[ht]\\centering\\small\n\\caption{"+caption+"}\\label{"+label+"}\n"
            "\\begin{tabular}{"+fmt+"}\\toprule\n"+" & ".join(headers)+r" \\"+"\n\\midrule\n"+
            "\n".join(" & ".join(row)+r" \\" for row in rows)+"\n\\bottomrule\\end{tabular}\\end{table}\n")

def extras():
    parts=[r"\section{Independent repetitions, equal-budget controls and transfer}\label{app:evening_replications}"]
    parts.append(r"""We distinguish changes to the entire proposal generator from changes to its score predictor. Generators use four new paired training seeds (271071--271074) for each backbone, while three seeds (271011, 271013 and 271014) refit scorers on the same G2 generator. These are different sources of variability. Each interval resamples the same 44 NAVTEST recordings or 34 NavHard recordings for all compared arms and seeds. It is conditional on the fitted models. The stage-one and stage-two outcomes in each NavHard group remain paired.""")
    parts.append(table(["Comparison","Generator fit","Score refit","Driving evaluation","Cross-frame comfort"],[
        ["Native/soft by scored action","5,120 A","5,120 A","1,536 C scenes","Omitted in v2"],
        ["Permute soft ties","5,120 A","5,120 A","2,048 further scenes","Omitted in v2"],
        ["Current-vs-teacher native half","72,075 A","5,120 A","NAVTEST / NavHard","Official"],
        ["Four generator seeds","72,075 A","Joint fit","NAVTEST / NavHard","Official"],
        ["Three scorer seeds","72,075 A","72,075 A","NAVTEST / NavHard","Official"],
        ["Full-source action alignment","72,075 A","72,075 A","NAVTEST / NavHard","Official"],
        ["Live transfer of the calibrated head","72,075 A","5,120 A","HUGSIM / Waymo","Separate metrics"]
        ],"lllll","Scope of the main comparisons. A is the source-training partition and C is a recording-disjoint confirmation partition. NAVTEST reports both v1 and full v2, including the two-frame component wherever it is defined. NavHard is the official product over linked stages. The single-stage source panels measure each scene separately.","tab:scope_map"))
    rows=[];byseed=[]
    for b,display in (("release","Release"),("sft-g2","G2")):
        for split in ("TEST","NAVHARD"):
            x=read(f"runtime/edge-generator-seed-replication/{b}/{split}/paired-summary.json")
            for v,s in x["protocols"].items():
                metric={"v1":"PDMS","v2":"One-stage ePDMS","navhard":"Two-stage ePDMS"}[v];seeds=x["four_matched_seeds"]
                score=s["scores"]; means=[sum(score[f"{name}-{n}"] for n in seeds)/len(seeds) for name in ("point-v2","winner")]
                rows.append([display,metric,*[f"{a:.3f}" for a in means],f"{s['winner_minus_point']:+.3f}",interval(s["paired_recording_ci95"])])
                byseed.append([display,metric,*[f"{score[f'winner-{n}']-score[f'point-v2-{n}']:+.2f}" for n in seeds]])
    parts.append(table(["Backbone","Native evaluation","Single trajectory","64 proposals","Difference","95\\% interval"],rows,"llrrrr",
        "Four independent generator fits per recipe. Both approaches distill the same World4Scorer teacher. The set head also has per-proposal label supervision. The two methods therefore differ in more than the number of outputs.","tab:generators_four"))
    parts.append(table(["Backbone","Evaluation","271071","271072","271073","271074"],byseed,"llrrrr","Individual paired seed differences in the same order as the aggregate table.","tab:generators_individual"))
    parts.append(r"""\paragraph{Relabeling the entire training source.} For each of 72,075 source scenes, the frozen generator supplies 64 actual student commands. Independent source replay supplies 4,612,800 returns under each of the two protocols. World4Scorer is queried on the complete menu when soft scores for student commands are required. Each scoring model receives 12 full passes over A. All three optimization seeds inherit the mean-to-minimum interpolation coefficient chosen in B for the original seed of their training condition. The 12 policies share one motion generator. Each policy submits a single trajectory file to both single-stage protocols.""")
    arms=(("soft-T","Teacher soft"),("soft-S","Student soft"),("nativeS-softT","Student native + teacher soft"),("nativeS-softS","Student native + student soft"))
    metrics={}; contrasts=[]
    for split in ("TEST","NAVHARD"):
        d=read(f"runtime/edge-scale-replication/{split}/paired-replication.json")
        for v,s in d["protocols"].items():
            key="value" if v=="navhard" else "score"
            metrics[v]={a:q[key] for a,q in s["means"].items()}
            for arm,title in (("nativeS-softT minus soft-T","Teacher soft"),("nativeS-softS minus soft-S","Student soft")):
                c=s["contrasts"][arm];ci=c["cluster_intervals"]["source_recordings"]["ci95"][key]
                contrasts.append([{"v1":"PDMS","v2":"One-stage ePDMS","navhard":"Two-stage ePDMS"}[v],title,f"{c['delta_pp'][key]:+.3f}",interval(ci)])
    parts.append(table(["Training target","PDMS","One-stage ePDMS","Two-stage ePDMS"],[[name,*[f"{metrics[v][a]:.3f}" for v in ("v1","v2","navhard")]] for a,name in arms],"lrrr","Full-source results averaged across all three scorer optimization seeds. A plus sign in the training-target column denotes an equal-weight mixture.","tab:whole_source_repeats"))
    parts.append(table(["Evaluation","Soft-score source","Gain from mixing student native scores","95\\% interval"],contrasts,"llrr","Each mixture has the same training compute as its pure-soft comparator. Differences of point scores use the native split aggregate.","tab:whole_source_contrasts"))
    matched=read("runtime/edge-evening/full-source-matched-native.json")["protocols"]
    parts.append(table(["Metric","Native on student","Native on teacher","Difference","95\\% interval"],[
        [n,*[f"{i:.3f}" for i in matched[v]["means"]],f"{matched[v]['student_minus_teacher']:+.3f}",interval(matched[v]["recording_ci95"])]
        for v,n in (("v1","PDMS"),("v2","One-stage ePDMS"),("navhard","Two-stage ePDMS"))],"lrrrr",
        "Full-A action-label intervention for the same generator and same optimization seed. Both treatments share the soft half computed on teacher actions. The physical source of the native half changes. Both readouts use the same mean rule.","tab:all_actual_matched"))
    parts.append(r"""The full-source matched differences all have intervals spanning zero. The advantage of actual-action labels on the small-generator factorial comparison in Table~\ref{tab:support_transfer} does not imply a persistent effect of equal size for a stronger generator. The six-component auxiliary head, chosen on B, scores 93.822/91.493/40.880 with one set of weights. The single full-source fit using teacher native and teacher soft scores reaches 93.931/91.506/40.250. These point estimates describe specific models.""")
    nt=read("runtime/edge-full-support/navtest-refit-followup-v1/complete.json")["protocols"];nh=read("runtime/edge-full-support/navhard-refit-followup-v1/complete.json")["per_seed_points"]
    rows=[]
    for k,title in (("original","Original proposer"),("soft-teacher","Soft teacher only"),("native-student","Native student only"),("teacher-native-soft-mix","Teacher-action native half"),("native-soft-mix","Student-action native half")):
        vals=[sum(nt[v]["by_seed_points"][f"{k}-{seed}"] for seed in (271011,271012))/2 for v in ("v1","v2")]
        vals.append(sum(nh[f"{k}-{seed}"]["value"] for seed in (271011,271012))/2)
        rows.append([title,*[f"{i:.3f}" for i in vals]])
    parts.append(table(["5,120-scene scoring head","PDMS","One-stage ePDMS","Two-stage ePDMS"],rows,"lrrr","Equal-budget refits of the two original 72,075-scene generators. Pure-soft and pure-native checkpoints were frozen before these three additional official evaluations.","tab:pure_soft_review"))
    parts.append(r"""\begin{center}\includegraphics[width=.88\linewidth]{figures/equal-budget-transfer.pdf}\end{center}
The student-action mixture versus training solely from soft teacher scores gains 0.364 PDMS $[0.253,0.486]$ and 0.098 ePDMS $[-0.00023,0.215]$. It loses 2.935 points on two-stage reactive driving $[-4.122,-1.488]$. The plot gives paired recording intervals under each protocol. With a separately frozen 128-scene source panel (85 recordings), giving the logged-return optimum the most favorable response-aware tie-break leaves 0.844 points of mean reactive regret $[0.017,2.602]$. Only two scenes (1.56\%) have residual regret exceeding two points, below the registered 10\% expansion criterion. This is a source-only single-stage IDM diagnostic.""")
    hug=read("runtime/edge-hugsim/proposals-v1/all-native-paired.json")["mean_points"];base=read("runtime/edge-hugsim/formal-v1/complete.json")["metrics"]
    rows=[]
    for arm,label in (("expert","G2 original action expert"),("bc","Direct demonstration-trained head"),("main","Direct DrivoR head"),("winner","Original 64-proposal head"),("teacher-native-soft-mix","Teacher-action mixture"),("native-soft-mix","Student-action mixture")):
        values=base[arm] if arm=="main" else {k:x/100 for k,x in hug[arm].items()}
        rows.append([label,*[f"{values[k]:.4f}" for k in ("hdscore","pdms","rc")]])
    parts.append(table(["G2 policy","HD-Score","Episode PDMS","Route completion"],rows,"lrrr","Zero-shot HUGSIM on 436 scenarios and 81 reconstructions. These are live, matched six-view observations at the initial step, followed by the respective closed-loop states under the legacy upstream controller.","tab:scale_hug"))
    parts.append(r"""The calibrated proposal head loses 16.39 HD percentage points against the G2 expert, with paired reconstruction interval $[-19.99,-12.76]$. Decomposing the episode product into symmetric contributions assigns $-12.64$ percentage points to route completion and $-3.75$ to episode PDMS. This is an arithmetic description. Relative to the original proposal head the difference is $+0.023$ percentage points $[-2.138,2.100]$. All 436 initial VLM feature pairs for those two proposal heads are byte-identical. Scoring calibration changes the first plan by more than one centimetre in 108 cases, with median maximum waypoint difference 0.91 m among these cases. The other 328 first plans match exactly. One matched-plan pair has first acceleration and steering-rate differences above 0.01 under the time-limited upstream controller.""")
    nearest=read("runtime/edge-own-support/factorial/nearest-heldout.json")["protocols"]
    rows=[]
    for v in ("v1","v2"):
        for b in ("release","sft-g2"):
            d=nearest[v][b];x=d["student_minus_nearest"]
            rows.append([{"release":"Release","sft-g2":"G2"}[b],v,*[f"{d['scores'][k]:.3f}" for k in ("native-teacher","nearest-teacher","native-student")],interval(x["ci95"])])
    parts.append(table(["Backbone","Protocol","Teacher slot","Nearest teacher","Actual student","Gain over nearest, 95\\% CI"],rows,"llrrrr","Alternative label correspondences on the 1,536-scene held-out source confirmation panel. Single-scene v2 omits cross-frame comfort.","tab:nearest_extra"))
    future=PAPER/"external_current.tex"
    if future.is_file():parts.append(r"\input{external_current}")
    new=PAPER/"new_policy_current.tex"
    if new.is_file():parts.append(r"\input{new_policy_current}")
    return "\n\n".join(parts)

def main():
    from local_readout_tables import NOMINEE, appendix, evidence, interval as paired_interval
    from target_selection_tables import appendix as target_appendix
    from transfer_followup_tables import appendix as transfer_followup
    from reference_transfer import appendix as reference_comparison, results as reference_results

    from external_paper import main as refresh_external_tables
    from policy_paper import main as refresh_controller_tables
    refresh_external_tables()
    refresh_controller_tables()
    updated=evidence()
    pdms,epdms=updated["pdms"][NOMINEE],updated["epdms"][NOMINEE]
    hug=updated["hug"]["scores"]
    live,direct=(hug[k]["hdscore"] for k in ("local-nominee","compact-nominee"))
    comparison="same-epsilon-ungated"
    ungated_live=hug["local-"+comparison]["hdscore"]
    ungated_v1,ungated_v2=(updated["controls"][("TEST",v)][comparison]["value"] for v in ("v1","v2"))
    direct_pair=updated["hug"]["comparisons"]["compact-nominee minus local-"+comparison]["hdscore"]
    ungated_minus_direct=paired_interval({"difference":-direct_pair["difference"],"ci95":[-x for x in reversed(direct_pair["ci95"])]})
    expert=hug["expert"]["hdscore"]
    exact_hard = "local-same-epsilon-hard"
    matched_hug = updated["hug"]["comparisons"]["local-"+comparison+" minus "+exact_hard]["hdscore"]
    matched_hug_gain = matched_hug["difference"]
    OUT.mkdir(exist_ok=True,parents=True)
    with ZipFile(REVIEW/"manuscript-source.zip") as z:
        master=z.read("manuscript.tex").decode()
        body=z.read("edge_heldout.tex").decode()
        certificate_appendix=z.read("appendix_proofs.tex").decode()
    from transfer_followup_tables import evidence as followup_evidence
    from target_selection_tables import read_evidence as grid_evidence
    anchors, _, _, _, navsafe_full = followup_evidence()
    first_grid = grid_evidence()["protocols"]
    maxima = {v: max(first_grid[v]["arms"][first_grid[v]["best"]]["score"],
                     max(row["value"] for row in anchors[v]["strategies"].values())) for v in ("v1", "v2")}
    ensemble = reference_results()[2]["navtest"]
    for v in maxima:
        maxima[v] = max(maxima[v], *(row["absolute"] for row in ensemble[v].values()))
    search_ledger = read("results/evening-scorecard/target-selection/summary.json")
    for v in maxima:
        maxima[v] = max(maxima[v], search_ledger["protocols"][v]["highest_observed"]["score"])
    navsafe_delta = navsafe_full["comparisons"]["winner"]["delta"]
    matched_transfer = read("results/evening-scorecard/matched-reference-transfer/paired.json")["scores"]
    matched_hd, matched_wod = matched_transfer["hug"], matched_transfer["wod"]
    abstract=f"""Simulators can label one set of trajectories while a driving policy learns or executes another. For single-trajectory decoders, a geometric certificate identifies scenes where optimizing pairwise comparisons excludes every attainable near-best nearest command. Within each certified scene we execute two witnesses. The output whose nearest library command is near-best scores 55.5 and 59.5 points higher on average under two protocols. For a 64-proposal decoder, assigning native returns to the student's actual commands improves confirmation ePDMS by 5.47 and 3.48 points across backbones. In a full-source mixed-target refit, changing only the native half has an unresolved effect on full ePDMS. Preserving teacher rankings within exact native ties improves driving. At deployment, choosing a near-best proposal and interpolating toward a reference trained on a stronger planner attains {ungated_v1:.3f} PDMS and {ungated_v2:.3f} ePDMS on 12,146 NAVTEST scenes. With three behavior-cloned students as the reference, adding proposal selection and interpolation raises HUGSIM HD from {matched_hd['direct']:.3f} to {matched_hd['mixed']:.3f} across 436 closed-loop episodes, while Waymo's human-rated score falls from {matched_wod['direct']:.3f} to {matched_wod['mixed']:.3f} across 479 frames. Route completion and driving quality both contribute to the HUGSIM gain. A separate test-set search yields maxima of {maxima['v1']:.3f} PDMS and {maxima['v2']:.3f} ePDMS for different readouts."""
    if len(abstract.split())>205:
        raise ValueError("Keep the revised abstract around 200 words")
    master,n=re.subn(r"(\\begin\{abstract\})[\s\S]*?(\\end\{abstract\})",lambda m:m[1]+"\n"+abstract+"\n"+m[2],master)
    if n!=1:raise ValueError("Expected the reviewed abstract block")
    master=master.replace(r"\input{edge_protocol}",r"\input{edge_protocol}"+"\n"+r"\input{replication_transfer}")
    master=master.replace(r"\bibliography{related,arxiv,support_priors}",r"\bibliography{related,arxiv,support_priors,readout_related}")
    related=(r"Driving planners learn from simulated libraries, from the preferred sample of a stronger planner, or from scores assigned to a learned policy's own proposals \citep{hydra,drivesuprim,dawam,multitrajectory,support_flowr2a,support_fpd}. Preference learning can also ask one trajectory to move toward preferred examples and away from dispreferred ones \citep{clic}. Across these approaches the physical action can change between measurement and deployment. We study two places where that change is consequential.")
    if related not in master:raise ValueError("Expected the reviewed related-work paragraph")
    master=master.replace(related,r"""Driving planners learn from simulated libraries, expert preferences, or returns on their own proposals \citep{hydra,drivesuprim,dawam,multitrajectory,support_flowr2a,support_fpd,clic}. The scored and executed actions can differ. The deployed action can also be reconstructed using learned cross-attention, as in MeanFuser \citep{meanfuser}, or optimized with the cross-entropy method at test time, as in TOAD \citep{toad}. For our deployment intervention we freeze the learned heads and the proposal set, change the executed trajectory, and score it with the native evaluator.""")
    before_approach = "First, we ask whether the geometry of one point can encode the ordering of several commands."
    master = master.replace(before_approach, "We distinguish decisions made on source recordings from subsequent readouts selected on NAVTEST or a HUGSIM panel. Each cross-benchmark result follows a single fixed readout. " + before_approach)
    original_disclosure = master.index(r"\section*{Disclosure of generative AI use}")
    references = master.index(r"\bibliography{", original_disclosure)
    master = (master[:original_disclosure] + r"""\section*{AI Disclosure Statement}
The research team specified the driving task, evaluation criteria, compute resources and later permission to use target scores for model selection. Generative AI agents proposed the hypotheses, developed the mathematical arguments and experimental controls, implemented and ran the experiments, analyzed outcomes, checked references, generated figures, and drafted and revised the manuscript. Separate AI sessions supplied internal manuscript feedback. The agents checked mathematical witnesses against independently implemented constraints, reproduced submitted trajectories from saved weights, and verified reported driving scores against native per-scene simulator outputs. Submitting authors retain responsibility for the work and its verification.

""" + master[references:])
    marker="Determining which of these properties should guide additional simulation is an open question."
    master=master.replace(marker,"The sufficient per-scene test is met by few shared-policy outputs, whose training mixes different objectives and menus. The effect of source scale alone remains unresolved because the larger refit also changes target composition and evaluation protocol. Changing the deployed command improves single-stage scores with fixed learned heads. Selecting protocol-specific readouts on NAVTEST gives the separate maxima in Appendix~\\ref{app:target_selection}. Transfer depends on route completion in live rollouts.")
    original_row=r"64 proposals, mean of 2 & 93.25 & 91.14 & 41.55 \\"
    if original_row not in body:raise ValueError("Reviewed native results table changed")
    hard=f"{updated['navhard'][NOMINEE]:.3f}" if NOMINEE in updated["navhard"] else r"\textemdash"
    body=body.replace(original_row,original_row+"\n"+r"Soft-only refit, mean of 2 & 93.28 & 91.19 & 41.59 \\"+"\n"+r"Student refit, fixed seed & 93.77 & 91.41 & 39.44 \\"+"\n"+r"Student-action refit, mean of 2 & 93.64 & 91.29 & 38.65 \\"+"\n"
         +f"B-selected gated behavior pull & {pdms:.3f} & {epdms:.3f} & {hard} "+r"\\"+"\n"
         +f"Fixed ungated comparator & \\textbf{{{ungated_v1:.3f}}} & \\textbf{{{ungated_v2:.3f}}} & {updated['navhard'][comparison]:.3f} "+r"\\")
    body = body.replace("B-selected gated behavior pull", "DrivoR gated, source design")
    body = body.replace("Fixed ungated comparator", "DrivoR ungated, post-v2")
    body = body.replace(r"\textbf{" + f"{ungated_v1:.3f}" + "}", f"{ungated_v1:.3f}")
    body = body.replace(r"\textbf{" + f"{ungated_v2:.3f}" + "}", f"{ungated_v2:.3f}")
    released = read("delivery/edge-g2-ab/evidence.json")["roles"]["A"]
    scored_a = {x["protocol"]: x["score"] for x in (released["NAVTEST_primary"], released["NAVTEST_secondary"])}
    bc = {v: anchors[v]["strategies"]["bc-mean-joint-a33"]["value"] for v in ("v1", "v2")}
    ensemble_points = {v: ensemble[v]["proposal-ensemble-se2-mean"]["absolute"] for v in ("v1", "v2")}
    extra_rows = [
        ["DrivoR v1, test", rf"\textbf{{{scored_a['v1']:.3f}}}", f"{scored_a['v2']:.3f}", r"\textemdash"],
        ["BC joint, test and HUG panel", f"{bc['v1']:.3f}", f"{bc['v2']:.3f}", r"\textemdash"],
        ["Six heads and BC, test", f"{ensemble_points['v1']:.3f}", rf"\textbf{{{ensemble_points['v2']:.3f}}}", r"\textemdash"],
    ]
    if body.count(r"\bottomrule") != 1:
        raise ValueError("Unexpected main NAVTEST table boundary")
    body = body.replace(r"\bottomrule", "\n".join(" & ".join(row) + r" \\" for row in extra_rows) + "\n" + r"\bottomrule")
    body = body.replace("Representative seeds were fixed before testing.",
                        "The bottom rows identify behavior references and selection data. Post-v2 denotes a rule fixed after the first NAVTEST v2 result and checked on TUNE. Test denotes NAVTEST selection.")
    certificate_appendix += r"""
The anonymous file \texttt{physical-witnesses-and-verifier.zip} has SHA-256 prefix \texttt{2f391ed14f6a}. After extracting it, run \texttt{python3 -B verify.py --workers 2}. The archive supplies the per-scene inputs, and its manifest binds every shard. The solver-free replay recovers 384 and 368 physical exclusions, respectively. The output with a near-best nearest library command loses upon actual execution in 35 and 25 of these pairs.
"""
    (PAPER/"appendix_proofs.tex").write_text(certificate_appendix)
    matches=updated["controls"][("TEST","v2")]
    gain_hard=matches["same-epsilon-hard"]["diff"]
    gain_winner=matches["same-gate-winner-pull"]["diff"]
    ungated=-matches["same-epsilon-ungated"]["diff"]
    body+=rf"""
\paragraph{{Full-source refits and deployment.}}
With all 72,075 source scenes, moving the native half of the label between teacher and student trajectories has a small effect at fixed soft scores and readout (Table~\ref{{tab:all_actual_matched}}). The four-seed generator comparison changes the decoder and its supervision together (Table~\ref{{tab:generators_four}}).
We choose a near-best proposal in both score columns closest to the mean of three DrivoR heads and interpolate one third within a distance and heading gate. The B-selected rule gains {gain_hard:.3f} ePDMS over the same-margin hard choice and {gain_winner:.3f} over pulling the fixed winner. The ungated control, registered after the first v2 result, adds {ungated:.3f} ePDMS and is confirmed on TUNE. On 436 corrected-heading HUGSIM episodes these two readouts score {live:.3f} and {ungated_live:.3f} HD, with the same ungated readout across NAVTEST and HUGSIM. Against hard selection at identical eligibility the ungated readout gains {matched_hug_gain:.3f} HD. Its paired difference against the direct student ({direct:.3f}) is ${ungated_minus_direct}$ and the original G2 expert scores {expert:.3f} (Appendix~\ref{{app:gated_behavior}}).
"""
    body += r"""Reassigning score pairs and eligibility masks to slots with three fixed permutations costs 2.95--3.48 full ePDMS at identical eligible-set sizes (Table~\ref{tab:slot_permutation}). """
    body += rf"""Relative to direct execution of the same three behavior-cloned students, proposal selection and interpolation change full HUGSIM HD by {matched_hd['difference']:+.3f} and Waymo RFS by {matched_wod['difference']:+.3f}. Both paired intervals exclude zero (Figure~\ref{{fig:matched_reference_transfer}})."""
    shutil.copyfile(T/"results/evening-scorecard/matched-reference-transfer/matched-reference-transfer.pdf", PAPER/"figures/matched-reference-transfer.pdf")
    (PAPER/"readout_related.bib").write_text(READOUT_REFERENCES)
    (PAPER/"manuscript.tex").write_text(master)
    (PAPER/"edge_heldout.tex").write_text(body)
    (PAPER/"replication_transfer.tex").write_text(extras()+"\n\\input{local_readout}\n\\input{target_selection}\n")
    (PAPER/"local_readout.tex").write_text(appendix(updated)+"\n")
    (PAPER/"target_selection.tex").write_text(target_appendix(table) + transfer_followup(table) + reference_comparison(table))
    shutil.copyfile(T/"delivery/post-freeze-evaluations/score-refit-transfer.pdf",PAPER/"figures/equal-budget-transfer.pdf")
    env=__import__("os").environ.copy();env["LATEXMK"]="/mnt/workspace/latex-tools/bin/latexmk"
    with (PAPER/"build-revision.log").open("w") as f:
        subprocess.run(["bash","compile.sh"],cwd=PAPER,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    log=(PAPER/"build/manuscript.log").read_text()
    if re.search(r"(?:undefined references|Citation .+ undefined|LaTeX Error)",log):raise ValueError("Unresolved citation or reference")
    src=OUT/"manuscript-source.zip";pdf=OUT/"manuscript.pdf"
    with ZipFile(src.with_suffix(".tmp"),"w",compression=ZIP_DEFLATED) as z:
        for path in sorted(PAPER.rglob("*")):
            rel=path.relative_to(PAPER)
            if path.is_file() and rel.parts[0]!="build" and (path.suffix in (".tex",".bib",".bst",".sty",".pdf") or path.name in ("compile.sh","README.txt")):
                z.write(path,rel)
    src.with_suffix(".tmp").replace(src)
    temp=pdf.with_suffix(".tmp");shutil.copyfile(PAPER/"build/manuscript.pdf",temp);temp.replace(pdf)
    manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"reviewed_original_sha256":sha(REVIEW/"manuscript.pdf"),
              "reading_copy_sha256":sha(pdf),"source_zip_sha256":sha(src),"paper_status":"revised author reading draft","included_new_evidence":["replication_transfer.tex","local_readout.tex","target_selection.tex"],
              "headline_prediction_sha256":updated["prediction_sha256"],"headline_native_receipt_sha256":list(updated["native_test"]),
              "ungated_summary":{"navtest_pdms":ungated_v1,"navtest_epdms":ungated_v2,"hugsim_corrected_heading":ungated_live},"abstract_words":len(abstract.split())}
    manifest["source_selected_gated_submission"] = {
        "forecast_sha256": updated["prediction_sha256"],
        "native_receipts_sha256": list(updated["native_test"]),
        "legacy_fields": ["headline_prediction_sha256", "headline_native_receipt_sha256"]}
    manifest["matched_imitation_reference"] = {
        "measurements": matched_transfer,
        "receipt_sha256": sha(T/"results/evening-scorecard/matched-reference-transfer/paired.json")}
    manifest["target_selected_maxima"] = {
        v: search_ledger["protocols"][v]["highest_observed"] for v in ("v1", "v2")}
    manifest["native_evaluations_in_target_ledger"] = {
        v: search_ledger["protocols"][v]["native_evaluations"] for v in ("v1", "v2")}
    staged = read("delivery/edge-g2-ab/evidence.json")
    manifest["previous_released_pair"] = {role: {
        "readout": item["name"], "policy_sha256": item["deployment_policy"]["sha256"],
        "navtest_forecast_sha256": item["NAVTEST_forecast"]["sha256"]}
        for role, item in staged["roles"].items()}
    nomination = read("runtime/edge-target-explore/anchor-probe/hug-full-accepted.json")
    manifest["released_pair"] = {
        "A": manifest["previous_released_pair"]["A"],
        "B": {"readout": nomination["strategy"], "policy_sha256": nomination["policy_sha256"],
              "navtest_forecast_sha256": nomination["NAVTEST"]["v2"]["forecast_sha256"]}}
    (OUT/"version.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(manifest,flush=True)
if __name__=="__main__":main()
