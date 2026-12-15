"""Report the NAVTEST-selected heads and recording-level sensitivity in the paper and report."""

from pathlib import Path
import json


TASK = Path(__file__).resolve().parents[2]
GRID = TASK / "runtime/edge-target-explore/NAVTEST"


def read_evidence():
    from hashlib import file_digest

    audit = json.loads((GRID / "recording-selection.json").read_bytes())
    for protocol, evidence in audit["protocols"].items():
        path = GRID / f"{protocol}-ledger.json"
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != evidence["ledger_sha256"]:
                raise ValueError("Target-selection audit uses a different NAVTEST ledger")
        ledger = json.loads(path.read_bytes())
        if (set(ledger["target_search"]) != set(evidence["arms"]) or
                evidence["best"] != ledger["best_observed"][0] or
                sum(evidence["selections_on_other_43_recordings"].values()) != audit["recordings"]):
            raise ValueError("Changed readout family or recording selections")
    return audit


def partial_alpasim():
    folder = TASK / "runtime/edge-external"
    verification = json.loads((folder / "alpa-paused-evidence-v1.json").read_bytes())
    stage = folder / "alpa-paused-paired-progress-v1.json"
    from hashlib import file_digest
    with stage.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != verification["stage_pair_measurement_sha256"]:
            raise ValueError("Changed snapshot of completed AlpaSim pairs")
    results = json.loads(stage.read_bytes())["alpasim"]
    technical = results["prespecified_gate"]["paired_verified"]
    production = results["dynamic_production"]
    n = production["paired_verified"]
    if technical + n != verification["original_complete_reusable_native_pair_scenes"]:
        raise ValueError("AlpaSim subset counts cannot be reconciled with the native episodes")
    scores = production["native_scores"]["official_metrics"]
    return technical, n, scores["native-soft-mix"]["Scene Score (0-1)"], scores["winner"]["Scene Score (0-1)"]


def waymo_results():
    from hashlib import file_digest
    path = TASK / "runtime/edge-target-explore/WOD/accepted.json"
    official = json.loads(path.read_bytes())
    if (official["coverage"]["frames"], official["coverage"]["sequences"]) != (479, 478):
        raise ValueError("Incomplete rated Waymo validation population")
    for name, strategy in official["strategies"].items():
        for protocol, nav in strategy["NAVTEST"].items():
            ledger = json.loads((GRID / f"{protocol}-ledger.json").read_bytes())
            if nav["forecast_sha256"] != ledger["target_search"][name]["forecast_sha256"]:
                raise ValueError("Waymo and NAVTEST results do not share a deployed readout")
        receipt = strategy["WOD_acceptance"]
        with Path(receipt["path"]).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
                raise ValueError("Waymo acceptance changed")
    return {name: v["subsets"]["paired"] for name, v in official["strategies"].items()}


def appendix(table):
    audit = read_evidence()
    panels = audit["protocols"]
    labels = {"winner": ("Single-column winner", "--", "0")}
    for epsilon, code in [("0.0025", "e25"), ("0.008", "e80")]:
        for fraction, suffix in [("0", "00"), ("1/3", "33"), ("1/2", "50"), ("2/3", "67")]:
            labels[f"{code}-a{suffix}"] = ("Single-column near-best", epsilon, fraction)
    labels.update({"joint-a50": ("Joint near-best", "0.008", "1/2"),
                   "joint-a67": ("Joint near-best", "0.008", "2/3")})
    rows = []
    for key, description in labels.items():
        cells = list(description)
        for protocol, data in panels.items():
            arm = key if key.startswith("joint-") else f"{protocol}-{key}"
            value = f"{data['arms'][arm]['score']:.3f}"
            cells.append(r"\textbf{" + value + "}" if arm == data["best"] else value)
        rows.append(cells)
    pieces = [
        r"\subsection{Target-selected readouts on NAVTEST}\label{app:target_selection}",
        r"""After the preceding frozen comparisons, we used the complete NAVTEST score to choose the score column, eligibility margin $\epsilon$, and output interpolation fraction $\alpha$. All weights and 64 input proposals stayed fixed in this experiment. A single-column rule first finds the winner for its own protocol. Among proposals within $\epsilon$ of that winner, it chooses the one closest to the behavioral reference, then interpolates a fixed fraction toward the reference. The joint rule retains the earlier two-column eligibility criterion. Every physical trajectory uses eight complete poses. Table~\ref{tab:target_grid} gives all 11 trials per protocol. NAVTEST supplied the tuning feedback for these rows. The earlier source-selected results have a separate selection history.""",
        table(["Prediction used for selection", r"Margin $\epsilon$", r"Reference fraction $\alpha$",
               "PDMS", "One-stage ePDMS"], rows, "lrrrr",
              "Test-selected readouts over 12,146 scenes. In a single-column row each score belongs to the readout specialized to that protocol. Each joint row uses one identical prediction file for both columns. The v2 evaluations include 10,040 valid cross-frame comfort measurements.",
              "tab:target_grid"),
    ]
    v1, v2 = panels["v1"], panels["v2"]
    b1, b2 = v1["arms"][v1["best"]], v2["arms"][v2["best"]]
    def band(arm):
        lo, hi = arm["simultaneous_recording_ci95"]
        return f"$[{lo:+.3f},{hi:+.3f}]$"
    pieces.append(
        "The protocol maxima exceed the preceding fixed joint one-third readout by "
        f"{b1['paired_difference']:.3f} PDMS and {b2['paired_difference']:.3f} ePDMS. "
        "We resampled the 44 original recordings together for both protocols 10,000 times. "
        "For each draw we computed all 22 changes against the same fixed readout and took the largest absolute deviation "
        "from the observed changes. Using the 95th percentile of these maxima gives simultaneous intervals of "
        f"{band(b1)} and {band(b2)} for the two reported improvements. "
        "These intervals cover this fixed grid conditional on the fitted heads. "
        "As a sensitivity check, choosing each readout on 43 recordings and evaluating it on the remaining recording gives "
        f"{v1['leave_one_recording_out_score']:.3f} PDMS and {v2['leave_one_recording_out_score']:.3f} ePDMS "
        "when all held-out scene scores are pooled. The measurement still uses the same benchmark and fitted policies. "
        "For live transfer we retain each evaluated readout's original weights, eligibility rule and interpolation fraction."
    )
    waymo = waymo_results()
    rows = []
    for key, label in (("joint-a50", "Joint, 1/2"), ("v2-e80-a50", "v2, 0.008, 1/2"),
                       ("v1-e25-a33", "v1, 0.0025, 1/3")):
        observed = waymo[key]
        cells = [label, f"{observed['rfs_overall']:.3f}", f"{observed['common_4s']['ade_4s_m']:.3f}"]
        for name in ("drivor-mean", "expert"):
            pair = observed["comparisons"][name]
            lo, hi = pair["ci95"]
            cells.append(f"${pair['target_minus_comparator']:+.3f}\\;[{lo:+.3f},{hi:+.3f}]$")
        rows.append(cells)
    pieces.append(r"\paragraph{Transfer of NAVTEST-selected weights to Waymo.} "
                  "We applied the same heads, eligibility rules and interpolation fractions to the 479 rated frames. "
                  "Waymo ratings were never used to select the models. The strongest NAVTEST v1 readout had the lowest RFS "
                  "of these three. Both half-interpolation readouts scored close to the three-student reference. "
                  "All three fell below the original expert under the common four-to-five-second conversion.")
    pieces.append(table(["Physical readout", "RFS", "4 s ADE (m)", "RFS vs. direct, 95\\% CI", "RFS vs. expert, 95\\% CI"],
                        rows, "lrrrr",
                        "Official Waymo end-to-end validation. Intervals resample whole sequences within rating category. "
                        "The strong direct reference scores 6.702 RFS and the native G2 expert scores 8.163 with matched horizon.",
                        "tab:target_waymo"))
    gap = json.loads((TASK / "results/evening-scorecard/hugsim/transfer-gap-components.json").read_bytes())
    expert_gap = gap["candidate_minus_reference"]["expert"]
    display = {"all": "All episodes", "kitti360": "KITTI-360", "nuscenes": "nuScenes",
               "pandaset": "PandaSet", "waymo": "Waymo"}
    rows = []
    for key, label in display.items():
        measurement = expert_gap[key]
        rows.append([label, str(measurement["episodes"]),
                     *[f"{measurement[component]['value']:+.4f}" for component in ("observed", "route", "quality")]])
    pieces.append(r"\paragraph{Where does the remaining closed-loop gap arise?} "
                  r"In each episode the HD-Score is the product of route completion $r$ and native episode PDMS $q$. "
                  r"Writing the fixed ungated one-third readout as 1 and the G2 native expert as 0, the route share of "
                  r"the observed score difference is $(r_1-r_0)(q_1+q_0)/2$ and the quality share is "
                  r"$(q_1-q_0)(r_1+r_0)/2$. Their sum equals the score change on that episode. "
                  r"These are descriptive accounting terms for two live trajectories. The outcome of intervening on a "
                  r"control requires rolling that control forward.")
    pieces.append(table(["Capture source", "Episodes", "Difference in HD", "Route share", "Quality share"],
                        rows, "lrrrr", "Corrected-heading HUGSIM, fixed ungated readout minus native G2 expert. "
                        "All 436 episode pairs share an initial observation, scenario and seed. "
                        "The expert deficit is concentrated in Waymo and PandaSet. Route completion accounts "
                        "for the larger part of the overall difference.", "tab:expert_hd_components"))
    engineering, completed, calibrated, winner = partial_alpasim()
    pieces.append(
        r"\paragraph{Incomplete AlpaSim transfer for the Edge proposer.} "
        f"The student-action calibration and original proposer completed {engineering + completed} paired clips from "
        f"the 875-clip protocol in Appendix~\\ref{{app:closedloop}}. "
        f"Of these, {engineering} were preselected for engineering validation. On the {completed} additional completed clips, "
        f"the calibrated and original heads scored {calibrated:.3f} and {winner:.3f}. "
        "These are scores on the completed subset at the time the experiment was paused. "
        "Neither of the protocol-specialized final readouts has a complete 875-clip evaluation."
    )
    return "\n\n".join(pieces) + "\n"


def report(table, link):
    audit = read_evidence()["protocols"]
    rows = []
    names = {"v1": "v1 单列，ε=0.0025，插值 1/3", "v2": "联合两列，ε=0.008，插值 1/2"}
    for version, label in names.items():
        data = audit[version]
        selected = data["arms"][data["best"]]
        low, high = selected["simultaneous_recording_ci95"]
        rows.append([version, label, f'{selected["score"]:.3f}', f'{data["reference_score"]:.3f}',
                     f'{selected["paired_difference"]:+.3f} [{low:+.3f}, {high:+.3f}]',
                     f'{data["leave_one_recording_out_score"]:.3f}'])
    engineering, completed, calibrated, winner = partial_alpasim()
    return (
        "<h3>各协议测试择优后的实测分数</h3><p>固定同一组已训练权重，在每个正式协议上各试了 11 种读出。"
        "v1 的单列最佳配置和 v2 的联合最佳配置各有一份完整轨迹文件。v2 最佳的同一份文件在 v1 得 "
        f'{audit["v1"]["arms"]["joint-a50"]["score"]:.3f}。闭环只认 A 或 B 在相同部署配置下的全量结果。</p>'
        + table(["协议", "最高观察对应的配置", "最高观察", "原无门 1/3", "配对差与同时 95% 区间", "逐录制留出择优"],
                rows)
        + "<p>区间共同考虑本轮 22 个比较，以 44 个原录制为单位重采样。留出一列是每次用其余 43 个录制选参数，"
          "再汇总被留出录制的实际驾驶分。这两项诊断都使用了 NAVTEST。"
        + link("全部 v1 尝试", "runtime/edge-target-explore/NAVTEST/v1-ledger.json") + " · "
        + link("全部 v2 尝试", "runtime/edge-target-explore/NAVTEST/v2-ledger.json") + " · "
        + link("配对复核", "runtime/edge-target-explore/NAVTEST/recording-selection.json") + "</p>"
        + "<p>这三套已冻结配置也在 WOD-E2E 的 479 个官方评分帧实测。联合 1/2、v2 单列 1/2、v1 单列 1/3 "
          "的 RFS 分别为 6.721、6.751、6.489；相同四秒预测延长规则下，直接参考为 6.702，原生 G2 专家为 8.163。"
          "前两者相对直接参考的配对区间均跨零。WOD 评分没有用于选权重。"
        + link("逐配置、逐类别官方验证回执", "runtime/edge-target-explore/WOD/accepted.json") + "</p>"
        + "<p>在同初始观测的 436 场 HUGSIM 中，无门 1/3 头对原生 G2 专家少 0.0673 HD。"
          "逐场分解可把其中 0.0550 归到路线完成项，0.0123 归到行驶质量项。Waymo 与 PandaSet 重建分别少 "
          "0.1212、0.1024，nuScenes 相差 0.0009。分解解释分数构成，单步动作的因果影响见共同前缀重放。"
        + link("逐来源分解及 81 重建配对区间", "results/evening-scorecard/hugsim/transfer-gap-components.json") + "</p>"
        + f"<p>AlpaSim 已按安排暂缓。原校准头与原 64 候选头已完成 {engineering + completed}/875 场配对。"
          f"单列 {engineering} 场工程验证后，其余 {completed} 个已完成场景的得分分别为 {calibrated:.4f} 与 {winner:.4f}。"
          "这两个分数来自已完成子集。新增读出尚无 875 场全量分数。"
        + link("保留回合与可续跑分片", "runtime/edge-external/alpa-paused-evidence-v1.json") + "</p>"
    )
