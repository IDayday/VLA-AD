"""Typeset the attainable-history and timing evidence from registered native results."""
import json
from residual_panel import ROOT,read,sha

EV=ROOT/"evidence/resume-1204"


def render(paper):
    inputs={}
    def accepted(name):
        p=EV/name;v=read(p)
        if v["status"]!="PASS":raise ValueError("The revised manuscript requires an accepted result")
        inputs[str(p.relative_to(ROOT))]=sha(p)
        return v
    a=accepted("reachable-starts/results.json")["groups"]
    recording=accepted("reachable-starts/recordings.json")["groups"]
    raw=accepted("reachable-starts/real-requests/PASS.json")
    if raw["different_final_trajectories"]!=6 or not all(x["all_calls_match_original_export"] for x in raw["examples"]):
        raise ValueError("Raw chronological witnesses differ from the specified source")
    inputs["notes/reachable-starts-dec04.md"]=sha(ROOT/"notes/reachable-starts-dec04.md")
    if any(v["registered"]!=inputs["notes/reachable-starts-dec04.md"] for v in a.values()):raise ValueError("Changed start protocol")
    rows=[]
    for key,label in [("VLA-TUNE-confirmation-01",r"VLA, confirmation, $\beta=.01$"),
                      ("VLA-TUNE-confirmation-04",r"VLA, confirmation, $\beta=.04$"),
                      ("VLA-TEST-01",r"VLA, NAVTEST, $\beta=.01$"),("VLA-TEST-04",r"VLA, NAVTEST, $\beta=.04$"),
                      ("World4Scorer","World4Scorer, NAVTEST")]:
        s=a[key]["by_condition"];v=s["depth3-inclusive-all"];strict=s["depth3-earlier-all"]
        record=recording[key]
        if v["different_physical"]!=record["ambiguous"] or v["windows"]!=record["requests"]:raise ValueError("Recording count differs")
        rows.append([label,f"{v['different_physical']:,}/{v['windows']:,}",f"{record['recordings_with_witness']}/{record['eligible_recordings']}",
                     f"{strict['different_physical']:,}/{strict['windows']:,}",f"{v['max_distance_median_p95_max'][0]:.2f}"])
    (paper/"attainable-table-rows.tex").write_text("\n".join(" & ".join(v)+r" \\" for v in rows)+"\n"+r"\bottomrule"+"%\n")
    test=a["VLA-TEST-04"]["by_condition"]["depth3-inclusive-all"];low=a["VLA-TEST-01"]["by_condition"]["depth3-inclusive-all"]
    public=a["World4Scorer"]["by_condition"]["depth3-inclusive-all"]
    main=r"""\paragraph{Two attainable decisions on one request.}
We let the same online planner start at any observed tick at or before the earliest of the four snapshots. Each run begins with the visual base and then follows its own commands without interruption. The sensor sequence is fixed. If two runs issue distinct current trajectories, a deterministic four-frame estimator sees identical evidence for both and cannot match both. This is an identification result for a service with an unreported start time. The official benchmark has one fixed start per branch.

On NAVTEST the VLA returned physically different commands for two admissible starts on %LOW%/%TOTAL% windows at $\beta=.01$ and %HIGH%/%TOTAL% at $\beta=.04$. For the latter cases, the median maximum positional separation over four seconds was %DIST%\,m. The same comparison found %PUBLIC%/%TOTAL% on World4Scorer. Figure~\ref{fig:reachable} shows two real calls after identical observations. Appendix~\ref{app:attainable} checks the effect of requiring both start times to precede the entire window.
"""
    for k,v in (("%LOW%",low["different_physical"]),("%TOTAL%",f"{test['windows']:,}"),("%HIGH%",test["different_physical"]),
                ("%DIST%",f"{test['max_distance_median_p95_max'][0]:.2f}"),("%PUBLIC%",public["different_physical"])):
        main=main.replace(k,str(v))
    (paper/"attainable-main.tex").write_text(main)
    details=r"""\section{Alternative realized policy histories}\label{app:attainable}
Let $b_j$ be the base decision and $F_j$ the frozen transition. Over a given recorded chain the attainable commands after any legal start through $j$ are
$R_j=\{b_j\}\cup F_j(R_{j-1})$ with $R_0=\{b_0\}$. Each element is realized by starting the planner at a real tick and following its ordinary policy. To exclude resets inside the latest three edges, propagate $R_{t-3}$ through $F_{t-2},F_{t-1},F_t$ without adding new starts. Strictly earlier starts additionally exclude a new start at $t-3$. We compared the recurrence with explicitly running every start through its suffix and reproduced the actual published online choices for the original starts. Distinct four-second trajectories differ in position or wrapped heading by more than $10^{-6}$ at a returned sample.

\begin{table}[ht]\centering\small
\caption{Windows with two different reachable trajectories and source recordings containing such windows. The second and third columns allow a start on the earliest visible tick. The last column gives the median maximum four-second separation among the resulting ambiguous windows.}\label{tab:attainable}
\begin{tabular}{lrrrr}\toprule & Start at or before first frame & Recordings & Both starts strictly earlier & Median (m)\\\midrule
\input{attainable-table-rows}
\end{tabular}\end{table}

On the public planner, %EXACT%/%NEXACT% retrospectively matched windows have two physically distinct endpoints reachable from observed starts. A singleton obtained after all 64 initial actions were allowed is sufficient for any admissible start. Multiple hypothetical actions alone cannot establish that two histories occur. Nor does a unique endpoint among our admissible starts establish invariance to other commands, arbitrary memory corruption or different sensed scenes. The frequencies in Table~\ref{tab:attainable} are counts of windows admitting a pair. They do not assign probabilities to service restarts.

For each VLA population and strength we chose the lower median of the per-window maximum separations, with the target token as a deterministic tie breaker. We executed both histories from the raw official requests. All %CALLS% calls across %PATHS% chronological paths agreed with their independently scored emissions, and both runs gave different final commands in all six comparisons. The two runs in Figure~\ref{fig:reachable} started 8 and 3 seconds before the final request.
"""
    exact=a["World4Scorer"]["by_condition"]["depth3-inclusive-exact"]
    for key,val in (("%EXACT%",exact["different_physical"]),("%NEXACT%",f"{exact['windows']:,}"),("%CALLS%",raw["requests"]),("%PATHS%",raw["actual_paths"])):
        details=details.replace(key,str(val))
    (paper/"attainable-details.tex").write_text(details)
    slow=accepted("interrupted-memory/deadline-dsw/PASS.json")["by_cohort"]
    fast=accepted("single-pass-recovery/deadline-dsw/PASS.json")["by_cohort"]
    development=accepted("single-pass-recovery/TUNE-dev/opened.json")
    confirmation=accepted("single-pass-recovery/TUNE-confirmation/opened.json")
    c=confirmation["student_contrasts"]["b01-p20"]
    if max(confirmation["native_mixed_and_endpoint_errors"].values())>2e-12:raise ValueError("Mixed-mask native score changed")
    t=r"""\paragraph{Which command is ready at the next observation?}
We timed the actual base and the completed four-frame fallback within the same warmed request after a simulated state loss. The development panel was 24 incoming edges selected by a fixed hash, plus 12 other edges selected for different frozen fallback actions. We ran two repetitions in opposite order. In all 48 measurements on the uniform sample, only the base was ready at 500\,ms. Median times on those requests were %BASE%\,ms for the base and %SLOW%\,ms for reconstruction. The learned soft-history-row student uses the current image encoding once and returns its own command. In a separate pass over the same requests it was ready in all 48 measurements (median %FAST%\,ms), including %DIFF% measurements when its command differed from the base. All 24 enriched-sample trials showed the same deadline ordering. Measurements begin with decoded images on one PPU-ZW810E; repeated timings share requests.

We then used this frozen student \emph{only on interrupted calls}. Both the base restart and student recovery retained the command actually issued for the next step. At $p=.20$ and $\beta=.01$ its exact no-deadline expected ePDMS on confirmation was %SCORE%, a gain of %GAIN% [%LO%, %HI%] over the base restart and %LESS% points below fully completed four-frame recovery. The development gain over the base restart was %DEV%. We independently ran the native evaluator on all 1,577 development and 15,859 confirmation rows for a fixed mixed mask and the always-interrupted endpoint. These score expectations concern fixed neural emissions and completed commands. The separate timing experiment covers the listed calls.
"""
    stats=slow["uniform"];quick=fast["uniform"];effect=c["base"]
    for key,v in (("%BASE%",f'{stats["median_p95_ms"]["base"][0]:.0f}'),("%SLOW%",f'{stats["median_p95_ms"]["reconstruction"][0]:.0f}'),
                  ("%FAST%",f'{quick["median_p95_ms"][0]:.0f}'),("%DIFF%",quick["by_deadline"]["500"]["different_action_ready"]),
                  ("%SCORE%",f'{effect["arm"]*100:.3f}'),("%GAIN%",f'{effect["difference"]*100:.3f}'),
                  ("%LO%",f'{effect["ci95"][0]*100:.3f}'),("%HI%",f'{effect["ci95"][1]*100:.3f}'),
                  ("%LESS%",f'{-100*c["frames"]["difference"]:.3f}'),
                  ("%DEV%",f'{100*development["student_contrasts"]["b01-p20"]["base"]["difference"]:.3f}')):
        t=t.replace(key,str(v))
    trace=EV/"recovery-issued-deadline/PASS.json"
    if trace.is_file():
        run=accepted("recovery-issued-deadline/PASS.json")
        t+="\n"+run["paper_summary_tex"]+"\n"
    (paper/"deadline-details.tex").write_text(t)
    registered=paper/"build/released-numbers.json";meta=read(registered);meta["sources"].update(inputs)
    registered.write_text(json.dumps(meta,indent=2)+"\n")
