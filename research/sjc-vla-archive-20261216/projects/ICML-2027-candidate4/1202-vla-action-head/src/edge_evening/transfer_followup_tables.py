"""Verified target-selected reference experiments and full simulator transfer outcomes."""

from hashlib import file_digest
import json
from pathlib import Path


TASK = Path(__file__).resolve().parents[2]
STUDY = TASK / "runtime/edge-target-explore"
REFERENCES = STUDY / "anchor-probe/NAVTEST"
NAVSAFE = TASK / "runtime/edge-external/navsafe/ungated/matched-full"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def evidence():
    anchors = {v: read(REFERENCES / f"{v}-ledger.json") for v in ("v1", "v2")}
    contrast = read(REFERENCES / "reference-contrasts.json")
    for version in anchors:
        if digest(REFERENCES / f"{version}-ledger.json") != contrast["protocols"][version]["ledger_sha256"]:
            raise ValueError("Reference comparison and official NAVTEST ledger differ")
    selection = read(STUDY / "hug-panel-selection.json")
    hug = {}
    for name in selection["full_nominations"]:
        path = STUDY / "hug-full-audit" / f"{name}.json"
        if not path.is_file():
            continue
        full = read(path)
        data = full["motion_and_scores"]["complete"]
        key = f"target-{name}"
        declared = full["eligibility"][key]["NAVTEST"]
        if (full["controller"] != "corrected_heading_v1" or data["episodes"] != 436
            or data["reconstructions"] != 81 or not any(v["eligible"] for v in declared.values())
            or full["selection"] != digest(STUDY / "hug-panel-selection.json")):
            raise ValueError("Unverified 436-episode HUGSIM transfer")
        for version, row in declared.items():
            ledger = read(STUDY / "NAVTEST" / f"{version}-ledger.json")
            if row["forecast_sha256"] != ledger["target_search"][name]["forecast_sha256"]:
                raise ValueError("The HUGSIM readout does not match its NAVTEST eligibility")
        hug[name] = data["strategies"][key]["mean"]["hdscore"]
    nav = read(NAVSAFE / "complete.json")
    if (nav["status"] != "UNGATED_NAVSAFE_ORIGINAL_NATIVE_MATCHED" or nav["scope"] != "full" or
            nav["main"]["scored"] != 280 or nav["scene_score_sha256"] != digest(NAVSAFE / "paired-scenes.csv")):
        raise ValueError("Incomplete NavSafe native pairing")
    return anchors, contrast["protocols"], selection, hug, nav


def two_policies():
    root = TASK / "delivery/edge-g2-ab"
    descriptor = read(root / "evidence.json")
    if set(descriptor["roles"]) != {"A", "B"}:
        raise ValueError("The paired deployment needs exactly its two verified policies")
    output = []
    for role, expected in (("A", "v1"), ("B", "v2")):
        d = descriptor["roles"][role]
        primary, secondary = d["NAVTEST_primary"], d["NAVTEST_secondary"]
        if (primary["protocol"] != expected or primary["score"] < {"A": 94, "B": 92}[role]
                or min(primary["scenes"], secondary["scenes"]) != 12146):
            raise ValueError("Unqualified packaged policy")
        if digest(root / f"{role}.json") != d["deployment_policy"]["sha256"]:
            raise ValueError("Changed released deployment policy")
        scores = {measurement["protocol"]: measurement["score"] for measurement in (primary, secondary)}
        output.append([role, scores["v1"], scores["v2"], d["HUGSIM"]["HD"],
                       d["HUGSIM"]["scenes"], d["WOD"]["RFS_overall"]])
    return output


def paired_report(table, link):
    a = next(row for row in two_policies() if row[0] == "A")
    bc = read(TASK / "results/evening-scorecard/matched-reference-transfer/paired.json")["scores"]
    navsafe_root = TASK / "runtime/edge-external/navsafe/bc-final-b"
    navsafe = "280 场已登记"
    for stage, count, description in (("matched-full", 280, "全量"), ("matched-gate", 16, "工程面板")):
        file = navsafe_root / stage / "complete.json"
        if file.is_file():
            measurements = read(file)
            if (measurements["main"] != "bc-mean-joint-a33" or measurements["scored"] != count
                    or digest(file.parent / "paired-scenes.csv") != measurements["csv"]):
                raise ValueError("The selected B NavSafe receipt and scene file disagree")
            navsafe = f"{measurements['ds']:.3f}（{description} {count} 场）"
            break
    rows = [
        ["A · DrivoR 参考，v1 单列", f"{a[1]:.3f}", f"{a[2]:.3f}",
         f"{a[3]:.4f}（选参面板 {a[4]} 场）", "暂无全量", f"{a[5]:.3f}"],
        ["B · 三个 BC 参考，联合打分", f"{bc['v1']['mixed']:.3f}", f"{bc['v2']['mixed']:.3f}",
         f"{bc['hug']['mixed']:.4f}（全量 {bc['hug']['cases']} 场）", navsafe, f"{bc['wod']['mixed']:.3f}"]]
    return ("<h3>最终阅读稿采用的 A/B 两套策略</h3>"
            + table(["固定型号", "NAVSIM v1 PDMS", "NAVSIM v2 ePDMS", "HUGSIM HD", "团队 NavSafe 闭环 DS", "WOD 官方 RFS"], rows)
            + "<p>保留每个型号的所有权重、可选轨迹、参考头和所选槽，仅把插值系数从 1/3 改为 0，"
              "A 的 v1 为 94.056、B 的 v2 为 92.278；两个硬选基线本身都过本轮门槛。"
              "插值给 A 的增益为 +0.419 [0.250,0.635]，给 B 为 +0.573 [0.355,0.817]。"
              "B 对 1/6 插值的 v2 增益只有 +0.067 [−0.069,0.229]。"
            + link("实际交付双型号与同容量基线的逐录制比较", "results/evening-scorecard/deployed-hard-controls/native-paired.json")
            + "</p><p>A 负责 v1，B 负责 v2。B 在 HUGSIM 全部 436 场比同三参考头纯直出高 0.0494，"
              "重建聚类 95% 区间为 [0.0175, 0.0817]，距 0.45 尚差 0.0191。"
              "六提案器的单项 v2 最高观察另列。每一行在四项评价中使用同一策略。</p><p>"
            + link("两版本 NAVTEST 原生成绩", "results/evening-scorecard/target-selection/official-navtest.csv")
            + " · " + link("B 的 HUG 全量回执", "runtime/edge-target-explore/anchor-probe/hug-full-accepted.json")
            + " · " + link("B 的 NavSafe 因果输入和仿真控制短门", "runtime/edge-external/navsafe/bc-final-b/dsw-v1/matched-input-dsw.json")
            + " · " + link("B 的 NavSafe 280 场签名清单", "runtime/edge-external/navsafe/bc-final-b/queue.json") + "</p>")


def appendix(table):
    anchors, contrast, selection, hug, nav = evidence()
    rows = []
    for reference, description in (("bc-mean", "Three imitation students"), ("bc-single", "One imitation student"),
                                    ("drivor-single", "One DrivoR student")):
        for suffix, rule in (("joint-a33", "Joint, 1/3"), ("joint-a50", "Joint, 1/2"), ("specialized", "Single column")):
            values = []
            for version, column in (("v1", "v1-e25-a33"), ("v2", "v2-e80-a50")):
                key = f"{reference}-{column if suffix == 'specialized' else suffix}"
                values.append(f"{anchors[version]['strategies'][key]['value']:.3f}")
            rows.append([description, rule, *values])
    pure = [anchors[v]["strategies"]["bc-mean-pure"]["value"] for v in ("v1", "v2")]
    rows.append(["Three imitation students", "Direct reference only", *[f"{v:.3f}" for v in pure]])
    parts = [r"\subsection{Which behavior reference should guide a near-best candidate?}",
             "We kept the 64 proposals and their two predicted scores fixed. We changed the behavioral reference "
             "from three DrivoR-supervised students to one such student or to one or three students trained on logged "
             "future trajectories. The reference affects both eligibility-set tie breaking and the physical interpolation. "
             "All these heads use causal features from the same G2 backbone. We again evaluated the trial configurations on NAVTEST.",
             table(["Source of reference", "Readout", "PDMS", "Full ePDMS"], rows, "llrr",
                   "All ten new reference trials per protocol on 12,146 scenes. Joint rows share one prediction across "
                   "columns. The single-column rows use the v1 margin 0.0025 and fraction 1/3 for PDMS, "
                   "and the v2 margin 0.008 and fraction 1/2 for ePDMS.", "tab:target_references")]
    matched = contrast["v2"]["candidate_minus_reference"]["three-drivor-ungated-a33"]
    better = anchors["v2"]["strategies"]["bc-mean-joint-a33"]["value"]
    old_v1 = contrast["v1"]["candidate_minus_reference"]["three-drivor-ungated-a33"]["score"]["change"]
    lo, hi = matched["score"]["ci95"]
    parts.append(
        f"With a joint one-third interpolation, changing only the three learned reference heads to the imitation heads gives "
        f"{better:.3f} ePDMS. Its change from the original DrivoR reference is {matched['score']['change']:+.3f} "
        f"points (pointwise recording interval $[{lo:+.3f},{hi:+.3f}]$). Cross-frame comfort changes by "
        f"{matched['two_frame_extended_comfort']['change']:+.3f} points among the 10,040 defined comparisons, "
        f"and ego progress changes by {matched['ego_progress']['change']:+.3f} across all scenes. The PDMS change "
        f"for the same commands is {old_v1:+.3f} points. The strongest observed reference therefore depends on the score used for selection.")
    rows = []
    role, v1, v2, hd, n, wod = next(row for row in two_policies() if row[0] == "A")
    rows.append(["A: DrivoR, v1", f"{v1:.3f}", f"{v2:.3f}", f"{hd:.4f} ({n} panel)", f"{wod:.3f}"])
    bc = read(TASK / "results/evening-scorecard/matched-reference-transfer/paired.json")["scores"]
    rows.append(["B: imitation, joint", f"{bc['v1']['mixed']:.3f}", f"{bc['v2']['mixed']:.3f}",
                 f"{bc['hug']['mixed']:.4f} ({bc['hug']['cases']} all)", f"{bc['wod']['mixed']:.3f}"])
    parts.append(table(["Deployment", "PDMS", "Full ePDMS", "HUGSIM HD (episodes)", "Waymo RFS"], rows, "lrrrr",
                       "The two selected deployment policies. Each row uses the same policy in all columns. A uses the "
                       "v1-only margin 0.0025 and three DrivoR references. B uses a joint margin of 0.008 and three "
                       "imitation references. Both interpolate by one third. Selection used NAVTEST and a HUGSIM panel. "
                       "The six-generator v2 maximum belongs to a separate experiment.", "tab:two_deployments"))
    labels = {"joint-a50":"Joint, 1/2", "v2-e80-a50":"v2 only, 1/2"}
    rows = [[labels[name], f"{selection['scores']['target-'+name]['score']:.4f}",
             f"{hug[name]:.4f}" if name in hug else r"\textemdash"] for name in selection["full_nominations"]]
    reference = selection["scores"]["local-same-epsilon-ungated"]["score"]
    parts.append(table(["Readout", "Selection panel, 16", "Full HUGSIM, 436"],
                       [["Earlier joint, 1/3", f"{reference:.4f}", "0.4129"], *rows], "lrr",
                       "Selection on four HUGSIM reconstructions per capture domain, then live evaluation on the full "
                       "corrected-heading suite, including the panel. Every readout retains its NAVTEST parameters. "
                       "A dash denotes a full result unavailable at manuscript freeze.", "tab:target_hug"))
    if "joint-a50" in hug:
        result = read(STUDY / "hug-panel-replication/joint-a50.json")
        arms = result["contrasts"]["local-same-epsilon-ungated"]
        extra = arms["other_full_run_cases"]
        lo, hi = extra["ci95"]
        parts.append(f"The joint half-interpolated readout led the 16-episode panel. On the other {extra['scenes']} episodes, "
                     f"its difference from the earlier one-third rule was {extra['difference']:+.4f} HD "
                     f"($[{lo:+.4f},{hi:+.4f}]$). The small panel did not predict a full-suite benefit.")
    if "v2-e80-a50" in hug:
        result = read(STUDY / "hug-panel-replication/v2-e80-a50.json")
        control = result["contrasts"]["compact-nominee"]["full"]
        lo, hi = control["ci95"]
        parts.append(f"The v2-specialized half-interpolated policy reached {hug['v2-e80-a50']:.4f} HD on the full suite. "
                     f"It improved on the independent direct student by {control['difference']:+.4f} "
                     f"($[{lo:+.4f},{hi:+.4f}]$, paired reconstruction bootstrap).")
    rows = []
    for key, label in (("winner", "Original 64-proposal chooser"), ("hard-behavior", "Source-selected hard readout"),
                       ("behavior-pull-e80-r400", "Gated one-third readout"), ("expert", "Native G2 expert")):
        pair = nav["comparisons"][key]
        lo, hi = pair["ci95_source_recordings"]
        rows.append([label, f"{pair['paired_score_mean']:.3f}", f"{pair['delta']:+.3f}", f"$[{lo:+.3f},{hi:+.3f}]$"])
    parts.append(r"\paragraph{NavSafe-$\infty$ transfer of the original ungated one-third rule.} "
                 f"The fixed readout scored {nav['main']['score']:.3f} Driving Score and succeeded on "
                 f"{nav['main']['native_successes']} of the 280 scorable scenarios on the PPU port. "
                 "Its gain over hard selection in HUGSIM did not carry over to this event-based closed loop.")
    parts.append(table(["NavSafe comparison", "Driving Score", "Ungated minus comparison", "95\\% interval"],
                       rows, "lrrr", "Native matched outcomes across 43 source recordings, with identical early "
                       "observations per scene. Intervals resample recordings.", "tab:target_navsafe"))
    factors = read(NAVSAFE / "native-score-decomposition.json")
    if (digest(NAVSAFE / "complete.json") != factors["formal_native_result_sha256"]
            or digest(NAVSAFE / "native-score-decomposition-scenes.csv") != factors["cases_csv_sha256"]):
        raise ValueError("Changed NavSafe score decomposition or underlying episodes")
    terms = {name: factors["comparisons"][name]["full"] for name in ("winner", "expert")}
    winner = terms["winner"]["paired_mean_delta"]
    expert = terms["expert"]["paired_mean_delta"]
    parts.append("Computing the symmetric product decomposition of Driving Score in each scenario attributes "
                 f"{winner['progress']:+.3f} points to progress and {winner['penalty']:+.3f} to the infraction factor "
                 "against the original chooser. Against the native expert the corresponding terms are "
                 f"{expert['progress']:+.3f} and {expert['penalty']:+.3f}. Rounding explains under 0.001 points. "
                 "The interpolated policy left the drivable area on 106 episodes, compared with 95 for the original "
                 "chooser and 84 for the expert. At-fault contacts occurred on 41, 44 and 50 episodes respectively. "
                 "The deficit thus came mainly from the routes completed in the actual rollouts. "
                 "The single-decision interventions earlier in this appendix address a separate causal question.")
    return "\n\n".join(parts) + "\n"


def report(table, link):
    anchors, contrast, selection, hug, nav = evidence()
    b = anchors["v2"]["strategies"]["bc-mean-joint-a33"]["value"]
    current = contrast["v2"]["candidate_minus_reference"]["three-drivor-ungated-a33"]
    rows = [["三 DrivoR，联合 1/2", "0.4826", f"{hug['joint-a50']:.4f}"],
            ["三 DrivoR，v2 单列 1/2", "0.4723", f"{hug['v2-e80-a50']:.4f}" if "v2-e80-a50" in hug else "待全量验收"]]
    return (f"<h3>更换行为参考与闭环确认</h3><p>原生 v2 的后续最高观察为 <strong>{b:.3f}</strong>，"
            "由三个实车示范学生作参考，联合打分、无门插值 1/3。同一条轨迹的 v1 是 93.404。"
            f"相对原三 DrivoR 同设置，跨帧舒适度提高 {current['two_frame_extended_comfort']['change']:.2f} 分，"
            f"进度下降 {abs(current['ego_progress']['change']):.2f} 分，ePDMS 净变动的录制区间跨零。"
            + link("新参考完整配对", "runtime/edge-target-explore/anchor-probe/NAVTEST/reference-contrasts.json") + "</p>"
            + table(["相同 NAVSIM 配置", "HUG 选参 16 场", "HUG 全部 436 场"], rows)
            + "<p>原无门 1/3 在 280 场团队 PPU NavSafe-∞ 得 "
            f"{nav['main']['score']:.3f}，原 64 候选头 {nav['comparisons']['winner']['paired_score_mean']:.3f}，"
            f"原生 G2 专家 {nav['comparisons']['expert']['paired_score_mean']:.3f}。"
            + link("逐录制配对与全部评分", "runtime/edge-external/navsafe/ungated/matched-full/complete.json") + "</p>"
            + "<p>对原 64 候选头少 3.186 分，其中路线进度项贡献 −3.456，违规项贡献 +0.269。"
              "对原生专家的进度与违规贡献分别为 −5.558 和 +0.563。三者驶出可行驶区的场数为 "
              "106、95、84，责任碰撞为 41、44、50。"
            + link("逐场进度、违规及结束原因", "runtime/edge-external/navsafe/ungated/matched-full/native-score-decomposition.json") + "</p>")
