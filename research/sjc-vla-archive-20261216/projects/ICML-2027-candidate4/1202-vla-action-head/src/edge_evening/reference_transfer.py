"""Report complete reference-transfer results and the matched direct behavior control."""

if __package__:
    from .transfer_followup_tables import REFERENCES, STUDY, TASK, read
else:
    from transfer_followup_tables import REFERENCES, STUDY, TASK, read


def results():
    anchor = STUDY / "anchor-probe"
    hug = read(anchor / "hug-full-accepted.json")
    wod = read(anchor / "direct-control/WOD/accepted.json")["paired"]["paired"]
    ensemble = TASK / "runtime/edge-external/proposal-ensemble"
    nav = read(ensemble / "official/TEST/paired.json")
    waymo = read(ensemble / "WOD/full-paired.json")
    if ((hug["full"]["scenes"], hug["full"]["reconstructions"]) != (436, 81)
            or (wod["frames"], wod["sequences"]) != (479, 478) or nav["scenes"] != 12146):
        raise ValueError("Reference-control transfer or ensemble lacks full coverage")
    key = "bc-mean-joint-a33"
    for protocol in ("v1", "v2"):
        row = read(REFERENCES / f"{protocol}-ledger.json")["strategies"][key]
        if row["forecast_sha256"] != hug["NAVTEST"]["v2"]["forecast_sha256"]:
            raise ValueError("HUGSIM BC-reference head and NAVTEST submission differ")
    return hug, wod, nav, waymo


def appendix(table):
    hug, wod, nav, waymo = results()
    key = "proposal-ensemble-se2-mean"
    pure, mixed = wod["pure_BC_RFS"], wod["mixed_RFS"]
    h = hug["full"]
    diff = h["contrasts"]["compact-nominee"]
    rest = hug["outside_panel_404"]
    lo, hi = diff["ci95"]
    result = (TASK / "results/evening-scorecard/matched-reference-transfer/paired.json")
    native_transfer = read(result)["scores"]
    fair = native_transfer["hug"]
    route = read(STUDY / "anchor-probe/direct-control/full-route-motion.json")["analysis"]["full"]["metrics"]
    body = [r"\subsection{The direct reference as a matched control for transfer}",
            f"The same rule using an ensemble of three imitation students as its behavioral reference scores "
            f"{h['hd']:.4f} corrected-heading HD on 436 episodes. All 32 episodes in the selection panel were rerun. "
            f"The other 404 episodes score {rest['hd']:.4f}. Compared with the separately trained source-selected "
            f"direct student, its paired difference is {diff['difference']:+.4f} ($[{lo:+.4f},{hi:+.4f}]$). "
            "That direct student uses a different training target. To measure the contribution of candidate selection "
            "and interpolation at identical reference weights, we also execute the three imitation students directly."]
    outside = read(STUDY / "anchor-probe/direct-control/full-paired.json")["groups"]["others_404"]["mixed_minus_pure"]
    body.append(
        f"The three reference students alone score {fair['direct']:.4f} HD on the full 436 episodes. "
        f"Adding the frozen generator, near-best selection and interpolation changes HD by {fair['difference']:+.4f} "
        f"($[{fair['ci95'][0]:+.4f},{fair['ci95'][1]:+.4f}]$). Across the 404 episodes outside the selection panel "
        f"the difference is {outside['difference']:+.4f} ($[{outside['ci95'][0]:+.4f},{outside['ci95'][1]:+.4f}]$). "
        f"The route-completion and episode-quality terms contribute {route['route_completion_contribution']:+.4f} "
        f"and {route['motion_quality_contribution']:+.4f}. The direct students spend {100*route['pure_actual_low_rate']:.2f} "
        f"percent of steps below 0.5 m/s compared with {100*route['mixed_actual_low_rate']:.2f} for the mixed head, "
        "despite completing less of the route. These results compare the same reference weights with and without the candidate path.")
    body.append(r"""\begin{figure}[ht]\centering
\includegraphics[width=.90\linewidth]{figures/matched-reference-transfer.pdf}
\caption{Adding the frozen proposal generator and readout to the same three imitation students. The table beside the intervals gives native scores and differences. The axis rescales each difference to a percentage of its metric range. Intervals resample 44 NAVTEST recordings, 81 HUGSIM reconstructions, or 478 Waymo sequences within rating category. They are pointwise for the chosen readouts.}\label{fig:matched_reference_transfer}
\end{figure}""")
    held = read(TASK / "results/evening-scorecard/matched-reference-transfer/reconstruction-holdout.json")["checks"]
    later = held["outside_the_32_reference_reconstructions"]
    both = held["outside_both_explicit_panels"]
    body.append(f"The 404 episodes outside the selection panel can share reconstructions with panel episodes. "
                f"Removing every reconstruction represented in the 32-episode panel leaves {later['episodes']} episodes "
                f"in {later['reconstructions']} reconstructions. The mixed-minus-direct HD difference there is "
                f"{later['difference']:+.4f} $[{later['ci95'][0]:+.4f},{later['ci95'][1]:+.4f}]$. "
                f"Removing reconstructions from both explicit target panels leaves {both['episodes']} episodes "
                f"in {both['reconstructions']} reconstructions and a difference of "
                f"{both['difference']:+.4f} $[{both['ci95'][0]:+.4f},{both['ci95'][1]:+.4f}]$. "
                "These are post-hoc checks within a suite whose earlier aggregates informed study development.")
    lo, hi = wod["ci95"]
    body.append(f"On the 479 rated Waymo frames, direct execution yields {pure:.3f} RFS and "
                f"{wod['pure_BC_ADE4']:.3f} m four-second ADE. The candidate-interpolated head gives {mixed:.3f} "
                f"and {wod['mixed_ADE4']:.3f} m. Its RFS difference is {wod['mixed_minus_pure']:+.3f} "
                f"($[{lo:+.3f},{hi:+.3f}]$). Its advantage on NAVTEST v2 relative to executing the same "
                "reference directly therefore reverses on this human-rated transfer benchmark. HUGSIM includes a separate set of Waymo reconstructions, scored by route completion and in-episode driving quality.")
    perm = STUDY / "bc-score-permutation"
    v1 = read(perm / "NAVTEST/v1-accepted.json")
    v2 = read(perm / "NAVTEST/v2-accepted.json")
    waymo_perm = read(perm / "WOD/accepted.json")["comparisons"]["paired"]
    frozen = read(perm / "frozen.json")
    if (v1["coverage"], v2["coverage"], waymo_perm["frames"]) != (12146,12146,479):
        raise ValueError("Incomplete matched-permutation populations")
    rows = []
    for arm in sorted(frozen["arms"]):
        one, two, live = v1["variants"][arm], v2["variants"][arm], waymo_perm["variants"][arm]
        lo, hi = two["ci95"]
        rows.append([arm.rsplit("s",1)[-1], f"{one['value']:.3f}", f"{two['value']:.3f}", f"{live['RFS']:.3f}",
                     f"{two['learned_minus_permuted']:+.3f} $[{lo:+.3f},{hi:+.3f}]$"])
    body.append(r"\paragraph{Holding the size of the eligible set fixed.} "
                "For each observation we retain every physical proposal, the behavioral reference, the one-third "
                "interpolation and the number of eligible slots. We apply a fixed permutation to the assignment "
                "of the two score columns and their eligibility mask to proposal identities. A permutation is "
                "drawn once per seed and shared across observations. We keep all three prespecified seeds. "
                "This intervention changes the learned association between a physical proposal and its scores, "
                "including any slot-specific prior in the scorer.")
    body.append(table(["Permutation seed", "PDMS", "Full ePDMS", "Waymo RFS", "Learned minus permuted ePDMS, 95\\% interval"],
                      rows, "lrrrr", "Paired same-capacity slot-permutation control on complete benchmarks. "
                      "Original learned assignments give 93.404 PDMS, 92.851 full ePDMS and 6.861 Waymo RFS. "
                      "The direction and size of the ranking contribution vary by benchmark.",
                      "tab:slot_permutation"))
    body.append("All six NAVTEST recording intervals for learned minus permuted assignments exclude zero on the "
                "positive side. On Waymo two sequence intervals include zero, and the second permuted readout has higher "
                "human-rated RFS by 0.196 points. These controls distinguish the effect of the learned assignment from "
                "the effect of searching an eligible set of the same size.")
    body.append(r"\paragraph{Multiple learned proposal sets.} We share one frozen VLM observation across six "
                "independently fitted proposal heads. Each head chooses a near-best trajectory in its own 64 proposals "
                "using its own scores and the same three imitation students as reference. We then combine the six "
                "complete commands by averaging positions and circular headings, or select their trajectory medoid. "
                "A compute-matched control chooses a medoid of hard commands. Scores from different proposal heads "
                r"are never compared. Learned multi-trajectory reconstruction has precedents such as MeanFuser "
                r"\citep{meanfuser}. Here the comparison isolates the effect of adding already fitted generators.")
    rows = []
    for arm, label in (("single-proposal-bc-mean-a33", "One generator, one-third interpolation"),
                       (key, "Six, mean of interpolated outputs"),
                       ("proposal-ensemble-medoid", "Six, medoid of interpolated outputs"),
                       ("proposal-ensemble-hard-medoid", "Six, medoid of hard outputs")):
        if arm == "single-proposal-bc-mean-a33":
            rf = mixed
        else:
            rf = waymo["native_overall"][arm]["paired_with_original_bc"]["paired"]["current"]
        rows.append([label, *[f"{nav['navtest'][v][arm]['absolute']:.3f}" for v in ("v1", "v2")], f"{rf:.3f}"])
    body.append(table(["Physical output", "PDMS", "Full ePDMS", "Waymo RFS"], rows, "lrrr",
                      "Full NAVTEST and rated Waymo validation populations. The ensemble reuses six trained "
                      "proposal heads and performs more computation per decision than the single-generator model.",
                      "tab:ensemble_nav_waymo"))
    ci = nav["navtest"]["v2"][key]
    total = nav["geometry"][key]["over_0_5m"]
    body.append(f"The mean ensemble changes at least one waypoint by over 0.5 m on {total:,} of 12,146 scenes. "
                f"Against its single-generator control the one-stage ePDMS difference is {ci['delta']:+.3f} "
                f"($[{ci['ci95'][0]:+.3f},{ci['ci95'][1]:+.3f}]$).")
    gtrs = read(TASK / "runtime/edge-external/gtrs-teacher/matched-students/gtrs-eligible-for-navsafe.json")
    selected = gtrs["attempts"][gtrs["selected"]]
    body.append(r"\paragraph{Matching source teachers.} We used the released VoV pseudo-expert from "
                r"SimScale \citep{simscale} as an offline trajectory teacher. Three matched reference students used "
                "the same G2 features, 5,120 recorded source observations, 2,048 shifted source observations, "
                "initial weights and optimization, while learning targets from this teacher, DrivoR, or native G2. "
                "The public pseudo-expert and its vocabulary are absent at deployment. Four complete NAVTEST readouts "
                f"were evaluated for its student. The NAVTEST-selected joint one-fifth interpolation yields "
                f"{selected['navtest_v1']:.3f} PDMS and {selected['navtest_v2']:.3f} ePDMS.")
    clearance = read(TASK / "runtime/edge-external/source-road-clearance/composed/official/TEST/paired-with-joint-a50.json")
    delta = clearance["components"]["score"]
    body.append(r"\paragraph{What if the scorer learns distance to the road boundary?} Clearance supervision "
                r"has been proposed for search distillation \citep{pgsd}. We tested auxiliary supervision on our "
                "candidate commands using the union of native drivable polygons and the executed vehicle footprint. "
                "Native corner compliance agreed for all 2,988 source commands checked. Among 140 held-out action pairs "
                "tied under both protocol scores and binary road compliance, with at least 0.15 m clearance difference, "
                "the learned score ordered 70.0 percent correctly and the offline soft teacher ordered 76.4 percent. "
                f"On full NAVTEST the new selector changed {clearance['paired_xy_changed_more_than_0_01m']} trajectories "
                "by more than 0.01 m. Native road compliance was identical on every scene. "
                f"The ePDMS change was {delta['same_scene_mean_delta_points']:+.3f} "
                f"($[{delta['ci95'][0]:+.3f},{delta['ci95'][1]:+.3f}]$).")
    teacher_study = TASK / "runtime/edge-external/gtrs-appended-learning"
    matched = read(teacher_study / "matched-two-by-two-control.json")
    replay = read(teacher_study / "native-dac-tie/official/TEST/native-comparison.json")
    if (matched["same_held_pairs"], matched["held_source_recordings"], matched["fit_scenes"]) != (480,21,2048):
        raise ValueError("Changed matched teacher-component study")
    arm_names = {"w4s-joint": "World4Scorer, joint return", "w4s-dac": "World4Scorer, road compliance",
                 "gtrs-joint": "GTRS, joint return", "gtrs-dac": "GTRS, road compliance"}
    rows = []
    for key, name in arm_names.items():
        item = matched["arms"][key]
        estimated = item["student"]
        low, high = estimated["ci95"]
        rows.append([name, f"{100*item['teacher']['accuracy']:.2f}",
                     f"{100*estimated['accuracy']:.2f}", f"$[{100*low:.2f},{100*high:.2f}]$"])
    body.append(r"\paragraph{Does the teacher identity or the target component resolve a simulator tie?} "
                "For each image we append resampled student commands to the full 16,384-trajectory GTRS menu. "
                "On 80 source observations, the highest-scoring original library trajectory was unchanged and repeated "
                "copies of the same command received identical component probabilities. World4Scorer scores the original "
                "student menu of 64 commands together. Reconstructing its aggregate scores from the stored component "
                "logits reproduces both saved protocol scores on all 2,432 study scenes. "
                "The students share the same 224-dimensional command representation, a 32-unit hidden layer, "
                "a relative-logit target, training updates and three matched seeds. Evaluation uses 480 pairs of "
                "actual commands tied on native v1, v2 and road compliance, with verified execution clearance differing "
                "by at least 0.15 m on 384 held-out scenes from 21 original recordings.")
    body.append(table(["Source supervision", "Raw teacher accuracy", "Student accuracy", "Student 95\\% interval"],
                      rows, "lrrr", "Percentage of held-out pairs ordered correctly by physical clearance. "
                      "Student results average three optimization seeds. Intervals resample original source recordings.",
                      "tab:clearance_teacher_components"))
    component = matched["paired_contrasts"]["w4s-dac_minus_w4s-joint"]["student"]
    teachers = matched["paired_contrasts"]["gtrs-dac_minus_w4s-dac"]["student"]
    component_gtrs = matched["paired_contrasts"]["gtrs-dac_minus_gtrs-joint"]["student"]
    aggregate_teachers = matched["paired_contrasts"]["gtrs-joint_minus_w4s-joint"]["student"]
    def points(item):
        low, high = item["ci95"]
        return f"{100*item['accuracy']:+.2f} $[{100*low:+.2f},{100*high:+.2f}]$"
    body.append("Changing the target from the World4Scorer aggregate to its road-compliance logit changes student "
                f"accuracy by {points(component)} percentage points. The equivalent within-GTRS contrast gives {points(component_gtrs)} points. "
                f"Comparing the two aggregate teachers gives {points(aggregate_teachers)} points. With the component held fixed, the GTRS-minus-"
                f"World4Scorer difference is {points(teachers)} points. "
                f"A conservative deployment of the GTRS-supervised student selected a different proposal on "
                f"{replay['actions']['different_candidate_slots']:,} of 12,146 NAVTEST scenes before interpolation. "
                "Native road compliance was identical scene by scene. PDMS changed by +0.017 "
                "($[+0.005,+0.034]$) and full ePDMS by +0.004 ($[-0.017,+0.027]$). "
                "Finer supervision improved a measurable ordering inside native ties, with little effect on the "
                "scores of the commands selected for driving.")
    expanded = STUDY / "bc-expansion"
    source = read(expanded / "source-frozen.json")
    open_loop = read(expanded / "NAVTEST/v2-ledger.json")
    rated = read(expanded / "WOD/accepted.json")["matched"]["paired"]
    pair = "bc-expanded-joint-a33 minus bc-replay-a-joint-a33"
    nav_delta = open_loop["contrasts"][pair]
    if (source["distinct_expanded"], source["same_updates"], source["same_batch"]) != (103288,3228,32):
        raise ValueError("Changed expanded-source training protocol")
    body.append(r"\paragraph{Expansion to previously held-out source recordings.} "
                "We continued the three imitation students on 103,288 distinct recorded source observations from "
                "162 recordings, including the 31,213 observations used for the historical source development, "
                "confirmation and TUNE partitions. An equal-update control repeated the original 72,075 observations. "
                "Each treatment used identical initial head and optimizer states, batch size 32 and 3,228 updates per seed. "
                "The expanded source was disjoint by recording and token from NAVTEST, NavHard and the NavSafe scenarios. "
                "The HUGSIM and Waymo evaluation data supplied no training targets. "
                f"With the same one-third readout, expanded training versus matched replay produced "
                f"{open_loop['new']['bc-expanded-joint-a33']['value']:.3f} versus "
                f"{open_loop['new']['bc-replay-a-joint-a33']['value']:.3f} ePDMS "
                f"(difference {nav_delta['difference']:+.3f}, interval $[{nav_delta['ci95'][0]:+.3f},{nav_delta['ci95'][1]:+.3f}]$) "
                f"and {rated['RFS']['bc-expanded-joint-a33']:.3f} versus {rated['RFS']['bc-replay-a-joint-a33']:.3f} Waymo RFS. "
                "The larger source alone provided little measured benefit in this matched continuation.")
    search = read(TASK / "results/evening-scorecard/target-selection/summary.json")
    counts = [search["protocols"][v]["native_evaluations"] for v in ("v1", "v2")]
    body.append(f"Across the target-selected readout, alternative reference, source-support, clearance, "
                f"and multiple-generator comparisons, including their controls and the cross-scores "
                f"of the deployed policies, we evaluated {counts[0]} complete arm--protocol pairs on v1 "
                f"and {counts[1]} on v2. The maxima of this search describe the observed benchmark scores. "
                "The simultaneous intervals in the first grid apply to those 22 specified contrasts.")
    return "\n\n".join(body) + "\n"


def html(link):
    hug, wod, nav, _ = results()
    single = nav["navtest"]["v2"]["single-proposal-bc-mean-a33"]["absolute"]
    ens = nav["navtest"]["v2"]["proposal-ensemble-se2-mean"]["absolute"]
    expert_gap = hug["full"]["contrasts"]["expert"]
    domains = hug["by_source"]
    return (f"<h3>同权重强基线与后续最高观察</h3><p>用三 BC 参考的同一 B 候选实测 v2 {single:.3f}、"
            f"HUG {hug['full']['hd']:.4f}、WOD {wod['mixed_RFS']:.3f}。其中 HUG 含 436 场。"
            f"同三个 BC 学生纯直出在 WOD 得 {wod['pure_BC_RFS']:.3f}，混合头与它的 RFS 差为 "
            f"{wod['mixed_minus_pure']:+.3f} [{wod['ci95'][0]:+.3f}, {wod['ci95'][1]:+.3f}]。"
            + link("纯 BC 的 WOD 原生配对", "runtime/edge-target-explore/anchor-probe/direct-control/WOD/accepted.json")
            + " · " + link("同三 BC 权重的 HUG 全部 436 场", "runtime/edge-target-explore/anchor-probe/direct-control/full-paired.json")
            + '</p><figure><img src="matched-reference-transfer.svg" alt="同三个行为模仿参考头在四个评测上的原生分数、配对差和区间">'
              '<figcaption>同三个 BC 学生纯直出与加入固定候选后的比较。NAVSIM 两协议和 HUGSIM 闭环得到提升，'
              'WOD 人类评分下降。HUG 的 436 个同场回合中，纯直出 HD 0.3815、混合 0.4309，增量 +0.0494 '
              '[0.0175,0.0817]。横轴按各指标全范围缩放，右列列出原始分数。</figcaption></figure><p>'
            + f"与原生 G2 专家比较，同一 B 在 HUG 的总差为 {expert_gap['difference']:+.4f}。路线完成项占 "
              f"{expert_gap['route_contribution']:+.4f}，回合行驶质量项占 {expert_gap['quality_contribution']:+.4f}。"
              f"PandaSet（{domains['pandaset']['scenes']} 场）和 Waymo（{domains['waymo']['scenes']} 场）的差为 "
              f"{domains['pandaset']['contrasts']['expert']['difference']:+.4f} 和 {domains['waymo']['contrasts']['expert']['difference']:+.4f}，"
              "两个来源内按重建配对的区间均低于零。PandaSet 的行驶质量损失更大，Waymo 的路线完成损失更大。"
            + link("四个采集来源的同场差与分解", "runtime/edge-target-explore/anchor-probe/hug-full-accepted.json")
            + " 经 1,308 个原生回合的 86,720 个计分时刻核对，PandaSet 质量缺分主要来自 TTC（−0.0405）和无碰撞项（−0.0299）；"
              "Waymo 两项分别为 −0.0183、−0.0203，重建配对区间均低于零。"
            + link("航向修正版四个质量分项的逐场分解", "research/edge-hug-native-quality-components.md")
            + '</p><figure><img src="closed-loop-score-components.svg" alt="闭环HD分差在五个原生计分项及四种采集来源中的分布">'
              '<figcaption>左侧比较 B 与同三个模仿学习头纯直出，右侧比较 B 与原生 G2 专家。数值是 HD 分差乘 100。'
              '每行路线完成、无碰撞（NC）、碰撞时间（TTC）、可行驶区域（DAC）、舒适五项相加得到总差。'
              '粗体为逐项重建聚类 95% 区间不含零。'
            + link("矢量 PDF", "results/evening-scorecard/hug-quality-components/closed-loop-score-components.pdf")
            + "</figcaption></figure><p>排除两个显式选参面板涉及的全部重建，尚有 33 个重建、163 场；混合头较纯直出高 0.0654 "
              "[0.0099,0.1159]。早期全量汇总曾影响研究方向，该项为事后稳健性检查。"
            + link("按整个重建剔除面板的配对", "results/evening-scorecard/matched-reference-transfer/reconstruction-holdout.json")
            + "</p><p>在相同的 64 条轨迹、候选数量和三个 BC 参考下，只把评分和资格成对换到其他槽位，"
              "三个预定排列的完整 v2 分别降低 3.479、2.947、3.022 分。相同实验在 WOD 有一个排列高于原评分。"
            + link("换槽的原生 v2 及录制区间", "runtime/edge-target-explore/bc-score-permutation/NAVTEST/v2-accepted.json")
            + " · " + link("换槽的 Waymo 评分", "runtime/edge-target-explore/bc-score-permutation/WOD/accepted.json")
            + "</p><p>冻结稿交付后的补充对照将每个观测的合格数量固定，区分训练集中的全局槽偏好与当前观察提供的排序信息。"
              "全源 72,075 场估出的固定偏好序得 v1 90.408、v2 90.392，固定均匀序为 89.078、89.034；"
              "B 用当前观察排序，比固定源偏好再高 2.996 [2.278,3.711]、2.459 [1.825,3.104]。"
              "所有对照仍使用当前图像生成的同一组候选与同三 BC 参考。Waymo 的固定源序 6.923、B 6.861，差的区间跨零。"
            + link("作者增补和三方对照", "research/edge-bc-fixed-slot-prior-evidence.md")
            + "</p><p>同一生成器的纯原生监督对照覆盖 5,120 与 72,075 个唯一源观测，每个条件、每个种子均更新 2,254 次。"
              "三次配对重训后，扩大覆盖使学生位置标签的完整 v2 提高 0.498，教师位置提高 0.231。"
              "两类标签的规模增益差为 +0.266 [0.092,0.427]，同一物理预测去掉两帧舒适项后为 +0.102 [−0.083,0.287]。"
              "直接在相同场景和录制上比较这两个交互，含舒适项时高 +0.164 [0.079,0.253]。"
              "全源规模学生相对教师标签的完整 v2 差仍只有 +0.011，区间跨零。"
            + link("三种子四臂原生回执", "research/edge-native-label-scale-factorial-evidence.md")
            + " · " + link("对两个交互作同场配对", "runtime/edge-target-explore/native-label-scale/three-seeds/paired-comfort-contrast.json")
            + f"</p><p>固定行为参考，合并六个提案器各自选出的整条轨迹，v2 最高为 {ens:.3f}。"
              "该项使用额外提案器计算，新增收益的录制配对区间跨零。"
            + link("单头、均值与 medoid 全量对照", "runtime/edge-external/proposal-ensemble/official/TEST/paired.json")
            + " · " + link("三 BC 参考全量 HUG", "runtime/edge-target-explore/anchor-probe/hug-full-accepted.json")
            + " · " + link("全量 NAVTEST 选参总账", "results/evening-scorecard/target-selection/official-navtest.csv") + "</p>")
