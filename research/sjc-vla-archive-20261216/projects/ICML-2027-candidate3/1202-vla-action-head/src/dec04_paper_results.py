"""Manuscript passages generated from the December 4 release receipts."""

BASE = "evidence/resume-1204/"


def external(source):
    root = BASE + "native-audit/"
    w2 = source(root + "world4scorer-opened/opened-v2.2.json")
    w1 = source(root + "world4scorer-opened/opened-v1.1.json")
    cert = source(root + "world4scorer-mechanism-verified.json")
    if (w2["observations"], w1["observations"], w2["bootstrap_units"]) != (12146, 12146, 44):
        raise ValueError("Unexpected public planner population")
    return w2["paired"], w1["paired"], cert["counts"]["certified_chain"]


def absolute(pairs, arm):
    if arm == "base":
        return 100 * pairs["online_minus_base"]["score"]["IL"]
    return 100 * pairs[arm + "_minus_base"]["score"]["arm"]


def interval(stat):
    lo, hi = stat["ci95"]
    return f"{100*stat['difference']:.3f} [{100*lo:.3f}, {100*hi:.3f}]"


def abstract(source):
    comparison = source("results/three-references-v1/TEST/paired-two-increments.json")
    w2, _, cert = external(source)
    fraction = comparison["matched_recovery_fraction"]
    cl, ch = fraction["recording_ci95"]
    return [(
        "A recurrent driving planner can compare a proposed trajectory with the command it issued half a second earlier. "
        "How much of that decision can a planner recover from a single four-frame request? "
        "We train a trajectory head on a frozen driving vision--language model and compare three references while fixing the current candidates, scores, penalty and action at each sequence start. "
        f"Across 12,146 NAVTEST requests, reconstructing the preceding base action recovers {100*fraction['point']:.1f}\\% "
        f"[{100*cl:.1f}\\%, {100*ch:.1f}\\%] of the persistent planner's ePDMS gain. "
        f"Supplying the full observation behind that earlier base action adds {100*comparison['first']:.3f} points. "
        f"Supplying the action the recurrent planner actually issued adds a further {100*comparison['second']:.3f} points. "
        f"On a second, stronger camera planner, three-step replay raises ePDMS from {absolute(w2,'base'):.2f} to "
        f"{absolute(w2,'window-3'):.2f}, compared with {absolute(w2,'online'):.2f} with persistent memory. "
        f"Enumerating initial actions certifies the exact online command on {100*cert['suffix_initial_physical_synchronization'][2]/cert['rows']:.1f}\\% "
        f"of {cert['rows']:,} windows with fully matched physical comparisons."
    )]


def main_external(source):
    w2, w1, cert = external(source)
    cols = ["base", "window-1", "window-2", "window-3", "online"]
    table = [r"\begin{table*}[t]\centering\small",
             r"\caption{Replaying the released World4Scorer planner on 12,146 NAVTEST requests. Window policies initialize from the earliest visible base action and use only the current request. Online follows the published same-log scheduler. PDMS evaluates the same five sets of submitted trajectories under v1.1.}\label{tab:publicreplay}",
             r"\begin{tabular}{lrrrrr}\toprule & No history & One transition & Two transitions & Three transitions & Online\\\midrule"]
    for name, raw in [("Single-stage ePDMS", w2), ("PDMS", w1)]:
        table.append(name + " & " + " & ".join(f"{absolute(raw,x):.3f}" for x in cols) + r"\\")
    table.append(r"\bottomrule\end{tabular}\end{table*}")
    mechanism = (r"\paragraph{An independently trained, snapshot-local planner.} "
                 r"World4Scorer \citep{world4scorer} scores 64 candidates from four cameras and the ego state at a single tick. "
                 r"We held its released checkpoint and reranking weight fixed and decoded every visible slot with that model. "
                 r"Table~\ref{tab:publicreplay} reproduces the published 91.4 and 93.0 ePDMS after rounding. "
                 f"Three-step replay gains {interval(w2['window-3_minus_window-1']['score'])} points over one step. "
                 f"Its difference from true online inference is {interval(w2['window-3_minus_online']['score'])}. "
                 f"Online inference changes v1.1 PDMS by {interval(w1['online_minus_base']['score'])} and the v2 score with two-frame comfort removed by "
                 f"{interval(w2['online_minus_base']['noEC'])}. "
                 "These intervals resample 44 source recordings. The original online scheduler has a predecessor for 10,040 anchors and uses the native start state and timestamp. "
                 "A fresh sensor window can contain earlier images even at a scheduler reset.")
    reset=source(BASE+"reset-certification.json")["results"]["known_continuity"]["all_verified_edges"]
    exact = (f"Of 6,876 anchors with three consecutive online edges, {cert['rows']:,} reproduced every binary compatibility entry on all three edges. "
             f"At these anchors three transitions sent all 64 initial actions to the same final trajectory in "
             f"{cert['suffix_initial_physical_synchronization'][2]:,} cases, including {reset['nonbase_singleton']} guaranteed departures from the current base. "
             f"Starting from the earliest highest-scoring candidate reproduced the actual online trajectory in {cert['suffix_base_matches_online_physical'][2]:,} cases. "
             "Agreement for the observed initialization and agreement for every initialization answer different questions.")
    diagnosis=source(BASE+"transition-mismatch/full.json")
    divergent=diagnosis["strata"]["discrepant"]
    if divergent["bits_vs_native"][:-1]!=[0]*6 or divergent["bits_vs_native"][-1]!=183:
        raise ValueError("The clock must be the verified threshold intervention")
    exact+=(" The stricter audit excludes 176 windows where at least one binary comfort entry differs. "
            "Starting from the native tracker, we successively removed its batch reference, changed coordinate frames and substituted the observed pose and dynamics. "
            "All 183 mismatching entries appeared when we then replaced the native absolute clock with the local half-second clock. "
            "Only 20 windows changed a decision-map entry. The original epoch is absent from the request, so the 6,700-window membership test is retrospective. "
            "A score gap larger than the maximum possible penalty certifies the base decision using only the current request. "
            f"This sufficient condition held on {diagnosis['margin_certified']} of {diagnosis['margin_total']:,} NAVTEST anchors.")
    return ["\n".join(table), mechanism, exact]


def replication(source):
    seeds = ["1202","1203","1204"]
    test = source(BASE+"native-audit/spatial-seed-opened/opened-TEST.json")["results"]
    hard = source(BASE+"native-audit/spatial-seed-opened/opened-NAVHARD.json")["results"]
    raw = [test[s][f"s{s}-online-0100_minus_s{s}-request-0100"]["paired"]["epdms"] for s in seeds]
    def pretty(v):
        a,b=v["ci95"]
        return f"{v['mean']:.2f} [{a:.2f}, {b:.2f}]"
    separate = (r"\paragraph{Three independently trained spatial heads.} "
                r"We reran each ensemble member alone with the same $\beta=0.01$ for the independent and persistent policies. "
                "On NAVTEST the three online-minus-independent ePDMS changes were " + ", ".join(pretty(v) for v in raw) +
                " points, with source-recording intervals. On NavHard every seed's paired interval included zero. "
                "The three fits share training observations, frozen VLM and architecture.")
    if len(hard)!=3:
        raise ValueError("The NavHard seed replication is incomplete")
    summary = {}
    for split in ("TUNE-confirmation","TEST","NAVHARD"):
        d = source(BASE+f"cotrain-independent/{split}.json")["results"]["v2.2"]
        summary[split]=d["scores"]
    table = [r"\begin{table}[ht]\centering\small",
             r"\caption{Separate VLA heads trained with a 1,024-command vocabulary. Each row compares that head's own base with its persistent policy at the development-selected ePDMS optimum ($\beta=0.04$). Both heads score the top 64 candidates for temporal compatibility.}\label{tab:independentheads}",
             r"\begin{tabular}{llrrr}\toprule Training supplement & Policy & Confirm. & NAVTEST & NavHard two-stage\\\midrule"]
    for i, name in enumerate(["Additional real observations","Synthetic examples"]):
        for policy,key in (("Base","base-00000"),("Online","online-00400")):
            values=[summary[s][f"h{i}-{key}"]["score"] for s in summary]
            table.append(f"{name if policy=='Base' else ''} & {policy} & "+" & ".join(f"{100*v:.3f}" for v in values)+r"\\")
    table.append(r"\bottomrule\end{tabular}\end{table}")
    latency = source("evidence/actual-stream-latency-128/PASS.json")
    if (latency["decoded_requests"],latency["actual_predecessor_steps"],latency["dense_ordered_action_disagreements"])!=(128,112,0):
        raise ValueError("Unexpected continuous-request timing population")
    timed = latency["timing"]
    times = (r"\paragraph{Continuous inference.} We also timed sixteen independent eight-request segments, carrying forward the trajectory actually issued by each implementation. "
             r"All 112 noninitial decisions matched between exhaustive and score-ordered tracking at both strengths. "
             f"At $\\beta=0.01$ their median latencies were {timed['dense-.01']['median_ms']:.0f} and {timed['ordered-.01']['median_ms']:.0f} ms. "
             f"The ordered 95th percentile was {timed['ordered-.01']['p95_ms']:.0f} ms. "
             f"At $\\beta=0.04$ the corresponding medians were {timed['dense-.04']['median_ms']:.0f} and {timed['ordered-.04']['median_ms']:.0f} ms, "
             f"with an ordered 95th percentile of {timed['ordered-.04']['p95_ms']:.0f} ms. All times follow observation decoding.")
    public = source("evidence/chainflow-85k/target-test-opened.json")["results"]
    results = [public[k]["public_minus_control"]["base"]["score"] for k in ("v1.1","v2.2")]
    chain = (r"\paragraph{Published driving VLA on NAVTEST.} On all 12,146 official anchors, the released ChainFlow-VLA 85k checkpoint "
             f"scored {100*results[0]['chainflow']:.3f} PDMS and {100*results[1]['chainflow']:.3f} ePDMS. "
             f"Our spatial base scored {100*results[0]['control']:.3f} and {100*results[1]['control']:.3f}. "
             "The official outcomes rank these two action heads differently across metric versions.")
    chain_hard=source(BASE+"chainflow-unknown/target-navhard-opened.json")["results"]["v2.2"]
    chain+=(f" On 5,912 NavHard requests the public checkpoint obtained {100*chain_hard['public_minus_control']['base']['score']['chainflow']:.3f} "
            "two-stage points. The released prompt builder indexes a three-element list for an explicit fourth route class. "
            "For the 14 affected current requests, we rendered its existing UNKNOWN text and preserved the four numeric route components of the driving head. "
            "Known-class outputs matched the release exactly in the compatibility test.")
    reset=source(BASE+"reset-certification.json")["results"]
    cover=[reset[m]["all_verified_edges"] for m in ("known_continuity","unreported_interior_resets","unreported_resets_including_now")]
    gate=source(BASE+"transition-mismatch/full.json")["strata"]["discrepant"]
    reset_text=(r"\paragraph{Unobserved resets and numerical precision.} "
                r"Propagating sets under nondeterministic transitions is classical \citep{imreh1999}. Let $b_j$ be the memory-free action. If the service can reset before issuing command $j$, the reachable set becomes "
                r"$S_j=\{b_j\}\cup\{F_j(a):a\in S_{j-1}\}$. A unique endpoint then gives the same action for the considered reset schedules. "
                f"On the same 6,700 World4Scorer windows, the counts of singleton final slots were {cover[0]['singleton']:,} for a known continuous stream, "
                f"{cover[1]['singleton']:,} when either interior step could reset, and {cover[2]['singleton']:,} when the current step could also reset. "
                f"Of these, {cover[0]['nonbase_singleton']}, {cover[1]['nonbase_singleton']} and {cover[2]['nonbase_singleton']} guaranteed a decision different from the current base. "
                "A possible unreported reset at the endpoint always admits that base action. "
                "This comparison enumerates alternative schedules on fixed action maps. "
                f"In the separate physical audit, {gate['threshold_flips_by_feature'][1]} of the 183 changed compatibility entries crossed the jerk threshold. "
                f"The largest native distance from a crossed threshold was {gate['native_margin_percent_median_max'][1]:.5f}\\% of that threshold. "
                "The native interpolator converts floating-point seconds to integer microseconds. A coordinate change and the change of time origin were tested separately on all 176 discrepant windows and 176 hash-selected controls.")
    return [separate,"\n".join(table),times,chain,reset_text]


def closed_loop(source):
    d = source(BASE+"transfer-audit/hug-spatial-release.json")["all"]
    small=d["paired_reconstruction_ci95"]["hdscore"]
    return [(r"\paragraph{Zero-shot four-frame planning in HUGSIM.} "
             "We ran the spatial base and the independent reconstructed-history policy on all 436 HUGSIM configurations with five rollouts per configuration. "
             f"Mean HD-Score changed from {d['mean']['tracked']['hdscore']:.5f} to {d['mean']['tracked-strict-history']['hdscore']:.5f}, "
             f"a paired change of {d['strict_minus_tracked']['hdscore']:.5f} [{small[0]:.5f}, {small[1]:.5f}] "
             "with 81 reconstruction-level clusters. A sensor-window benefit on NAVSIM therefore did not reproduce in this closed-loop comparison.")]


def augmented(source):
    d=source(BASE+"augmented-history-audit.json")
    a=d["results"]
    tag="am-joint-synthetic_both-"
    hard=a["NAVHARD"]["v2.2"]["scores"]
    test=a["TEST"]["v2.2"]["scores"]
    main=(r"\paragraph{A perturbation-trained action head.} "
          f"A separately registered readout trained on {d['synthetic_fit_rows']:,} additional simulated observations scores "
          f"{100*hard[tag+'request']:.3f} on NavHard using one official request and {100*hard[tag+'online']:.3f} with online memory. "
          f"Its corresponding NAVTEST scores are {100*test[tag+'request']:.3f} and {100*test[tag+'online']:.3f}.")
    c=a["NAVHARD"]["v2.2"]["paired"][tag+"request__am-base-request"]
    v=a["TEST"]["v2.2"]["paired"][tag+"request__am-base-request"]
    appendix=(r"\paragraph{Perturbation supervision.} The spatial candidate generator and the previous reference model stay frozen. "
              f"We fit a three-seed residual readout with native outcomes and imitation targets on training-side perturbations of {d['fit_parent_tokens']:,} source frames from {d['fit_recordings']} training recordings. "
              r"The readout strength is fixed on real and simulated validation samples. All readouts use the existing $\beta=0.005$ independent or $\beta=0.01$ persistent setting. "
              f"Relative to the original independent history policy at the same strength, the perturbation-trained readout changes NavHard by {interval(c)} "
              f"and NAVTEST ePDMS by {interval(v)} points. These are paired recording-level intervals. "
              "The same inputs and weights apply across the two targets.")
    components=source(BASE+"navhard-augmentation-components.json")
    comp=components["paired"][tag+"request__am-base-request"]["recording"]
    second=comp["second_stage_outcomes"]
    appendix+=(r" For a branch with first-stage score $p$, normalized continuation weights $w$ and second-stage outcomes $u$, "
               r"we decomposed $\Delta(p\,w^\top u)$ using arithmetic means of the two policies at each product. "
               f"The first-stage, continuation-outcome and reweighting contributions to the independent policy's change were "
               f"{comp['first_stage']['points']:.3f}, {second['points']:.3f} and {comp['second_stage_weights']['points']:.3f} points. "
               f"The continuation-outcome interval was [{second['ci95'][0]:.3f}, {second['ci95'][1]:.3f}]. "
               "This identity uses the already scored branches and their published weights.")
    spelling=source(BASE+"augmented-unknown/group-191-check.json")
    full=source(BASE+"augmented-unknown/opened-NAVHARD.json")
    if (full["observations"],full["groups"])!=(5912,225):
        raise ValueError("Incomplete UNKNOWN-text native cross-check")
    current=spelling["results"]["am-joint-synthetic_both-request"]
    old=current["old"][0];new=current["new_from_group_replacement"][0]
    appendix+=(r" The inherited driving VLM renders NAVSIM's fourth, unknown navigation class as STOPPED. "
               "That class occurred in no current training or NAVTEST prompt and in 14 current NavHard requests. "
               "The affected current or preceding prompts all belonged to a single two-stage group. "
               "We repeated feature extraction and native scoring with UNKNOWN text and the numeric four-vector unchanged. "
               f"The perturbation-trained independent policy moved from {100*old:.5f} to {100*new:.5f} after rescoring that group. "
               "Other groups had identical submitted trajectories. An independent evaluation of all 5,912 requests reproduced the group replacement.")
    deployed=source(BASE+"augmented-api/full/opened.json")
    if deployed:
        appendix+=(f" An independent, shuffleable agent using fixed matrix widths and the corrected text matched {deployed['exact_physical_matches']:,} "
                   f"of 5,912 trajectories and scored {100*deployed['score']:.5f} in a fresh two-stage evaluation.")
    return main,appendix


def deployment(source):
    data={s:source(BASE+f"stream-agent/{s}/opened.json") for s in ("TEST","NAVHARD")}
    if not all(data.values()):
        return []
    a=data["TEST"];b=data["NAVHARD"]
    return [(r"\paragraph{Deployable streaming agent.} We also queried a single persistent agent once per observation at $\beta=0.04$, "
             "resetting at each branch boundary. Its only cross-request state is the ID of the trajectory the previous call returned. "
             f"The fixed-width implementation matched {a['physical_parity']['exact']:,} of {a['rows']:,} NAVTEST trajectories and "
             f"{b['physical_parity']['exact']:,} of {b['rows']:,} NavHard trajectories from the batched rollout. "
             f"Separate official scoring yielded {100*a['results']['v1.1']['score']:.3f} PDMS, "
             f"{100*a['results']['v2.2']['score']:.3f} single-stage ePDMS and {100*b['results']['v2.2']['score']:.3f} two-stage ePDMS. "
             "The agent uses the current front image and the four local vehicle states and receives no file, token or clock identity.")]


def safety(source):
    records=source(BASE+"safety-transitions.json")["populations"]["TEST"]["credit_inertia-formal"]["history-previous-vla"]
    a=records["among_base_passing_both"];e=records["either"]
    return [(f"Of the {a['count']:,} requests on which the base passed both checks, reconstruction introduced a deficit on "
             f"{e['introduced']}. The collision component fell on {a['NC_introduced']} requests and TTC fell on "
             f"{a['TTC_introduced']}, with {a['both_introduced']} in both groups. "
             f"Conversely, {e['recovered']} of the {e['base_deficit']} base-deficit requests passed both checks after reconstruction. "
             "The unit is an evaluated request and consecutive requests can describe the same interaction.")]


def request_certificate(source):
    # The registered hashed sample is reported only if full coverage is pending.
    d=source(BASE+"request-certificate/test-full.json") or source(BASE+"request-certificate/test256.json")
    raw=source(BASE+"request-certificate/official-input-fixture.json")
    if not (d and raw):
        return []
    sc=d["aggregates"];den=d["rows"]
    panel="all NAVTEST requests" if den==12146 else "a hash-selected NAVTEST sample"
    counts=sorted(r["results"]["0.01"]["old_commands_inspected"] for r in d["records"])
    middle=(counts[(len(counts)-1)//2]+counts[len(counts)//2])/2
    return [(r"\paragraph{A certificate computable by the request itself.} "
             "Our deployed VLA uses a fixed local tracking clock and issues commands from a known vocabulary. "
             r"Given the current scores and the observed ego states, we can test $F_t(a)$ for every one of the 8,192 possible earlier commands. "
             "If every reference selects the current base action, an unreported reset also gives that action. "
             "The score-gap test can settle the question immediately. Otherwise we discard candidates that cannot win under the maximum penalty and stop at the first counterexample. "
             f"On {panel} ($n={den:,}$), at $\\beta=0.01$ the full-vocabulary check certified {sc['0.01']['certified']:,} commands "
             f"and the score gap alone certified {sc['0.01']['margin_only']:,}. "
             f"At the higher-scoring $\\beta=0.04$ setting those counts were {sc['0.04']['certified']:,} and {sc['0.04']['margin_only']:,}. "
             f"At $\\beta=0.01$ the median search inspected {middle:g} prior commands. The {sc['0.01']['certified']-sc['0.01']['margin_only']:,} "
             "affirmative cases beyond the gap test required the full vocabulary. "
             "Every certified command agreed with streaming execution. A counterexample distinguishes two decisions within the vocabulary. "
             "Some witness commands may be unreachable under the policy on that scene. The implementation abstains if the tracker is undefined for a queried hypothetical command.")]
