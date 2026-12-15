"""Render one offline report after the complete campaign and its 16-PPU gates."""

import argparse
from collections import Counter, defaultdict
import gzip
from html import escape
import json
import math
import os
from pathlib import Path
import sys

from campaign import MODELS, PROJECT, SEEDS, TASK, write_json
from navsim_text.section import render as render_navsim_text


LABEL = {"1.5": "Alpamayo 1.5-10B", "edge": "Alpamayo 2 Edge", "edge-single": "Alpamayo 2 Edge 单候选",
         "recog-il": "ReCogDrive 2B IL", "recog-rl": "ReCogDrive 2B RL"}
COHORTS = {"eval875": (875, "V5 录制导航"), "excluded38": (38, "AlpaSim 几何导航"),
           "public913": (913, "875 条 V5 与 38 条几何导航")}
SCORE = "Scene Score (0-1)"
DISTANCE = "At-fault Incident Distance (km)"
WORK = TASK / "work"
DENSITY = WORK / "performance/concurrency/runs/alpa1121-perf15-density-ab-v1/comparison.json"
EDGE_GEOMETRY = WORK / "acceptance/edge-geometry-remediation.json"


def table(columns, rows):
    header = "".join(f"<th scope='col'>{escape(str(cell))}</th>" for cell in columns)
    body = []
    for row in rows:
        name, *numbers = row
        values = "".join(f"<td>{escape(str(cell))}</td>" for cell in numbers)
        body.append(f"<tr><th scope='row'>{escape(str(name))}</th>{values}</tr>")
    return f"<div class='table'><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def number(value, precision=3):
    return "—" if value is None else f"{value:.{precision}f}"


def load(path):
    return json.loads(path.read_text())


def source_link(outdir, path, label):
    link = escape(os.path.relpath(path, outdir), quote=True)
    return f"<a href='{link}'>{escape(label)}</a>"


def outcomes(summary):
    sections = []
    for key, (scope_size, protocol) in COHORTS.items():
        count = len(summary["paired_clips"][key])
        if not summary["provisional"] and count != scope_size:
            raise ValueError(f"Unexpected official scope for {key}: {count}")
        if not count:
            continue
        if (summary["provisional"] and key == "public913"
                and count == len(summary["paired_clips"]["eval875"])):
            continue
        all_rows, repeated = [], []
        for model in MODELS:
            summary_for_model = summary["results"][key][model]
            rollouts = summary_for_model["all-seeds"]
            if rollouts["scenes"] != count or rollouts["rollouts"] != count * len(SEEDS):
                raise ValueError(f"Incomplete report coverage for {key} {model}")
            all_rows.append((LABEL[model], number(rollouts[SCORE], 4), number(rollouts[DISTANCE]),
                             rollouts["rollouts_with_at_fault_incident"],
                             number(rollouts["observed_distance_km_all_repetitions"])))
            for seed in SEEDS:
                metrics = summary_for_model[str(seed)]
                repeated.append((LABEL[model], str(seed), number(metrics[SCORE], 4), number(metrics[DISTANCE]),
                                 metrics["rollouts_with_at_fault_incident"], number(metrics["observed_distance_km_all_repetitions"])))
        rows = table(("模型", "Scene Score", "责任事件距离（km）", "责任事件回合", "观测里程（km）"), all_rows)
        seeds = table(("模型", "种子", "Scene Score", "责任事件距离（km）", "责任事件回合", "观测里程（km）"), repeated)
        coverage = f"{count}／{scope_size} 个共同场景" if summary["provisional"] else f"{count} 个场景"
        sections.append(f"<h3>{coverage}</h3><p>{protocol}。每个模型 {count * len(SEEDS):,} 条回合。</p>"
                        f"{rows}<details><summary>逐种子结果</summary>{seeds}</details>")
    return "".join(sections)


def hardware(acceptances, outdir):
    rows = []
    links = []
    for path in acceptances:
        record = load(path)
        if record["status"] != "accepted" or len(record["devices"]) != 16 or len(record["rollouts"]) != 16:
            raise ValueError(f"Invalid 16-PPU acceptance {path}")
        rows.append((LABEL[record["model"]], record["execution"]["hostname"], len(record["devices"]), len(record["rollouts"])))
        links.append(source_link(outdir, path, f"{LABEL[record['model']]} 验收"))
    return table(("模型", "验收容器", "PPU", "已核对回合"), rows), " · ".join(links)


def utilization():
    folder = WORK / "utilization/services/lifetime/jobs"
    rows, totals = [], Counter()
    for source in sorted(folder.glob("*/STATE.json")):
        data = load(source)
        node_totals = data.get("totals", {})
        if not node_totals.get("gpu_seconds"):
            continue
        rows.append((data["instance_id"], number(data["average_lower_bound_percent"], 2),
                     number(data["average_upper_bound_percent"], 2), number(data["coverage_percent"], 2), data["as_of"]))
        totals.update(node_totals)
    if not rows:
        return "<p>平台采集未返回可积分的样本。</p>"
    sys.path.insert(0, str(PROJECT.parent / "dlc-gpu-report"))
    from gpu_report.model import utilization as summarize

    metrics = summarize(totals)
    return (f"<p>已纳入 {len(rows)} 个节点。按实际占卡 GPU 秒加权，累计利用率范围为 "
            f"{metrics['util_low']:.2f}%～{metrics['util_high']:.2f}%，采样覆盖 {metrics['coverage']:.2f}%。"
            "统计包含空闲填充，排除纯排队时间。</p>"
            + table(("DLC JobId", "下界（%）", "上界（%）", "覆盖（%）", "统计截至（UTC）"), rows))


def formal_utilization(summary, output):
    sys.path.insert(0, str(PROJECT.parent / "dlc-gpu-report"))
    sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
    from gpu_report.model import integrate, timestamp, utilization as summarize
    from poollib.common import read

    queue = PROJECT.parent / "compute-pool/pools/main"
    by_node = defaultdict(list)
    seconds = Counter()
    unknown_ends = defaultdict(list)
    for plan_path in sorted((WORK / "formal").glob("*/plan.json")):
        task_id = plan_path.parent.name
        started_path = queue / "claims" / task_id / "STARTED.json"
        if not started_path.is_file():
            continue
        started = read(started_path)
        ended = read(queue / "results" / f"{task_id}.json")
        job = started["owner"]["instance_id"]
        model = load(plan_path)["model"]
        if ended["status"] == "LOST":
            unknown_ends[model].append(task_id)
            continue
        if started["owner"]["node"] != ended["node"] or len(started["allocation"]["devices"]) != 16:
            raise ValueError(f"Inconsistent PPU assignment for {task_id}")
        start, end = timestamp(started["time"]), timestamp(ended["time"])
        if start >= end:
            raise ValueError(f"Inconsistent compute interval for {task_id}")
        seconds[model] += end - start
        by_node[job].append((start, end, model, task_id))

    store = WORK / "utilization/services/lifetime/jobs"
    totals = {model: Counter() for model in MODELS}
    for job, tasks in by_node.items():
        point_file = store / job / "points.json.gz"
        points = {}
        if point_file.is_file():
            with gzip.open(point_file, "rt") as file:
                points = dict(json.load(file)["points"])
        previous_end = 0
        for start, end, model, task_id in sorted(tasks):
            if previous_end > start:
                raise ValueError(f"Overlapping full-node tasks on {job}: {task_id}")
            previous_end = end
            first, last = math.ceil(start / 60) * 60, math.floor(end / 60) * 60
            if first < last:
                segment = {"start": first, "end": last, "status": "Formal", "forced_zero": False}
                metrics, _ = integrate([segment], 16, points)
                totals[model].update(metrics)

    overall = summarize(sum(totals.values(), Counter()))
    low, high = number(overall["util_low"], 2), number(overall["util_high"], 2)
    overall_pct = f"{low}%" if low == high else f"{low}%～{high}%"
    evidence = {"task_intervals_by_job": by_node, "attempts_without_exit_time": unknown_ends,
                "overall": overall, "models": {}}
    rows = []
    for model in MODELS:
        metrics = summarize(totals[model])
        hours = seconds[model] / 3600
        count = summary["results"]["public913"][model]["all-seeds"]["rollouts"]
        speed = count / hours if hours and model not in unknown_ends else None
        evidence["models"][model] = {"task_node_hours": hours, "scored_per_node_hour": speed,
                                     "gpu_seconds": dict(totals[model]), **metrics}
        rows.append((LABEL[model], number(hours, 2), number(speed, 1), number(metrics["util_low"], 2),
                     number(metrics["util_high"], 2), number(metrics["coverage"], 2)))
    write_json(output, evidence)
    missing = ("有运行尝试缺少实际退出时间。其节点小时未纳入统计，涉及模型的回合吞吐留空。"
               if unknown_ends else "")
    return ("<p>正式任务吞吐按计算池的实际启动到退出时间计算，包含初始化、评分及失败尝试的时间。"
            "利用率取完全落在正式任务区间的采样分钟，排除跨入填充或队列切换的边界分钟。"
            f"所有模型按 GPU 秒加权的正式任务利用率为 {overall_pct}，"
            f"采样覆盖 {number(overall['coverage'], 2)}%。"
            + missing + "</p>"
            + table(("模型", "累计节点小时", "回合／节点小时", "利用率下界（%）", "上界（%）", "采样覆盖（%）"), rows)), output


def performance():
    prefix = WORK / "performance"
    edge = load(prefix / "edge-ppu-ab.json")["timings"]
    before = edge["baseline"]["loop_wall_s"]
    after = edge["candidate"]["loop_wall_s"]
    timings = load(prefix / "alpa15-dlc-rank-timing.json")
    loop = timings["summary_over_16_ranks"]["loop_s"]
    active_samples = list(timings["steady_after_first_overlap_minute_util_percent_samples"].values())
    replay = load(prefix / "alpa15-ppu-replay-summary.json")
    graph = replay["median_by_mode"]["graph"]
    graph_gain = replay["paired_median_wall_s_eager_minus_graph"]
    scheduling = load(prefix / "alpa15-scheduling-replay.json")
    fifo = scheduling["fifo_gain_percent_p50"]
    tail = scheduling["tail_seed_stealing_median"]["30"]["gain_percent"]
    estimate = load(prefix / "alpa15-graph-admission-estimate.json")["rollouts"]
    estimated_changes = [row["projected_loop_percent_saved"] for row in estimate]
    density = load(DENSITY)
    density_rows = []
    for label, arm in (("每卡 1 条", "A"), ("每卡 2 条", "B")):
        values = density["timing"][arm]
        platform = values["common_steady_overlap"]["platform_minutes"]
        density_rows.append((label, number(values["charged_completed_per_gpu_hour"], 2),
                             number(platform["mean"], 2), platform["coverage_minutes"],
                             f"{max(values['peak_mib_by_gpu'].values()):,}"))
    comparison = table(("1.5 并发", "有效回合／卡时", "稳态利用率（%）", "平台分钟数", "峰值显存（MiB）"),
                       density_rows)
    cases = density["fixed_case_scores"]
    varied_scores = sum(row["arms"]["A"]["score"] != row["arms"]["B"]["score"] for row in cases)
    varied_incidents = sum(row["arms"]["A"]["at_fault_incident"] != row["arms"]["B"]["at_fault_incident"]
                            for row in cases)
    return (f"<p>1.5 的 16 卡冒烟中，闭环中位数为 {loop['median']:.2f} 秒，P95 为 {loop['p95']:.2f} 秒。"
            f"全卡执行的四个连续分钟内，平台均值为 {sum(active_samples)/len(active_samples):.2f}%。</p>"
            f"<p>1.5 单卡回放的六个实景请求中，现有 CUDA Graph 的配对策略耗时中位收益为 {graph_gain:.3f} 秒。"
            f"图模式下，VLM 和扩散专家的耗时中位数分别为 {graph['vlm_inclusive_s']:.3f} 秒和 {graph['diffusion_s']:.3f} 秒。"
            f"调整缓存准入在三个历史回合上的推算为 {min(estimated_changes):+.2f}% 至 "
            f"{max(estimated_changes):+.2f}%。保留原有四槽实现。"
            f"Edge 的同场单卡 45 步闭环从 {before:.2f} 秒降到 {after:.2f} 秒，耗时下降 {100*(1-after/before):.2f}%，"
            "图像、候选、选中轨迹和两项评分均一致。Slang 采用原子发布，热启动复用已有编译产物。</p>"
            f"<p>按 {scheduling['rollouts']:,} 条 1.5 正式回合的真实耗时重放，场景 FIFO 的完工时间变化中位数为 {fifo:+.2f}%，"
            f"按节省比例计。只在队尾跨卡领取尚未执行的种子，加入 30 秒场景切换成本后，估计节省 {tail:.2f}%。"
            "继续采用固定分片，按共同场景成批提交。</p>"
            f"<h3>1.5 同卡闭环并发</h3><p>同一 16 卡节点分别完成 {len(cases)} 条相同场景和种子的完整闭环。"
            "有效吞吐纳入服务启动和评分，平台利用率采用所有栈同时执行的完整分钟。</p>"
            f"{comparison}<p>逐条复核发现 {varied_scores} 条 Scene Score 改变，"
            f"{varied_incidents} 条回合的责任事件判定改变。正式评测继续每卡单并发。</p>")


def representations(path):
    summary = load(path)
    if summary["status"] != "accepted" or summary["cases"] != 5478:
        raise ValueError("Use the complete two-model action-anchor cache")
    totals = summary["models_and_scopes"]
    rows, scopes = [], []
    for model in ("edge", "1.5"):
        data = totals[model]
        rows.append((LABEL[model], f"{data['rollouts']:,}", f"{data['steps']:,}",
                     f"{data['valid_anchors']:,}／{data['candidate_slots']:,}",
                     f"{100 * data['identical_candidates'] / data['candidate_slots']:.2f}%",
                     f"{100 * data['same_selected_candidate_and_trajectory'] / data['steps']:.2f}%",
                     f"{data['file_bytes'] / 1e9:.2f}"))
        for seed in SEEDS:
            for cohort in ("eval875", "excluded38"):
                part = totals[f"{model}/{seed}/{cohort}"]
                scopes.append((LABEL[model], seed, COHORTS[cohort][0], part["steps"],
                               part["missing_token"], part["unprocessed_token"],
                               f"{part['identical_candidates']:,}／{part['candidate_slots']:,}"))
    return (
        "<section id='representations'><h2>驾驶表征缓存</h2>"
        "<p>2 Edge 和 1.5-10B 已覆盖相同的 913 个场景及三个种子，共 5,478 个回合。"
        "逐步回放原 ASL 的相机、自车运动和导航输入，保存动作起始 token 在 VLM 最后一次归一化后的 BF16 向量。"
        "2 Edge 每步保留六条 2048 维向量，1.5 每步保留一条 4096 维向量。</p>"
        + table(("模型", "回合", "规划步", "有效向量／候选位", "候选轨迹完全一致",
                 "选中序号及轨迹均一致", "缓存（GB）"), rows)
        + "<p>缓存使用原回合 UUID 与规划时间戳关联。分析向量时先读取 <code>anchor_valid</code>。"
        "生成序列缺少动作起始 token、或生成该 token 后尚未对它执行前向时，对应位置以无效占位保存。"
        "轨迹一致率按候选序号比较原始与回放的 protobuf 轨迹。"
        "发生选轨漂移时，Edge 下一步沿用 ASL 中原驾驶器的上一条轨迹，以复现该步的选轨上下文。</p>"
        + "<details><summary>按种子和导航范围核对</summary>"
        + table(("模型", "种子", "场景数", "规划步", "无动作 token", "动作 token 未前向", "完全一致／候选位"), scopes)
        + "</details></section>"
    )


def alpasim_single(path):
    summary = load(path)
    if summary["status"] != "accepted" or summary["rollouts"] != 2739:
        raise ValueError("Use the complete AlpaSim single-candidate panel")
    policies = {"edge_single": LABEL["edge-single"], "alpamayo_1_5": LABEL["1.5"], "edge_six": "Alpamayo 2 Edge 六选一"}
    columns = ("模型与候选数", "Scene Score", "At-fault Incident Distance（km）", "责任事件回合", "观测里程（km）")

    def row(label, measures):
        return (label, number(measures[SCORE], 4), number(measures[DISTANCE]),
                measures["rollouts_with_at_fault_incident"], number(measures["observed_distance_km_all_repetitions"]))

    sections = []
    for cohort, (scenes, navigation) in COHORTS.items():
        result = summary["results"][cohort]
        pooled = result["all-seeds"]
        if any(pooled[key]["scenes"] != scenes or pooled[key]["rollouts"] != scenes * len(SEEDS) for key in policies):
            raise ValueError(f"AlpaSim single-candidate cohort drift: {cohort}")
        primary = [row(policies[key], pooled[key]) for key in ("edge_single", "alpamayo_1_5")]
        delta = []
        for key, label in (("edge_single_minus_1_5", "Edge 单候选减 1.5 单候选"),
                           ("edge_six_minus_single", "Edge 六选一减单候选")):
            measures = pooled["difference"][key]
            delta.append((label, *(f"{measures[m]:+.{digits}f}" if measures[m] is not None else "—"
                                  for m, digits in ((SCORE, 4), (DISTANCE, 3)))))
        by_seed = []
        for key, label in policies.items():
            for seed in SEEDS:
                _, *measures = row(label, result[str(seed)][key])
                by_seed.append((label, seed, *measures))
        sections.append(f"<h3>{scenes} 个场景</h3><p>{escape(navigation)}。每种配置 {scenes * len(SEEDS):,} 条回合。</p>"
                        + table(columns, primary)
                        + "<h4>Edge 六选一对照</h4>" + table(columns, [row(policies["edge_six"], pooled["edge_six"])])
                        + table(("配对比较", "Scene Score 差值", "责任事件距离差值（km）"), delta)
                        + "<details><summary>逐种子结果</summary>" + table((columns[0], "种子", *columns[1:]), by_seed)
                        + "</details>")
    return "".join(sections)


def hugsim(path):
    summary = load(path)
    if summary["status"] != "accepted" or summary["cases"] != 7848 or summary["scenario_count"] != 436:
        raise ValueError("Use the complete paired HUGSIM panel")
    controllers = {"strict_upstream": "严格原版", "corrected_heading_v1": "航向轴修正"}
    domains = sorted(summary["domains"])
    metrics, controls, domains_rows, seeds, deltas, reasoning_rows = [], [], [], [], [], []
    labels = {"edge-single": LABEL["edge-single"], "1.5": "Alpamayo 1.5-10B 单候选", "edge": "Alpamayo 2 Edge 六选一"}
    for model, label in labels.items():
        for variant, controller in controllers.items():
            row = summary["results"][model][variant]
            total = row["scenario_mean"]
            target = controls if model == "edge" else metrics
            target.append((label, controller, number(100 * total["hdscore"], 3), number(100 * row["domain_macro"]["hdscore"], 3),
                           *(number(100 * total[m], 2) for m in ("nc", "dac", "ttc", "c", "rc", "pdms"))))
            domains_rows.append((label, controller, *(number(100 * row["by_domain"][d]["hdscore"], 3) for d in domains)))
            seeds.append((label, controller, *(number(100 * row["by_seed"][str(s)]["hdscore"], 3) for s in SEEDS)))
            if model.startswith("edge"):
                reasoning = row["reasoning"]
                reasoning_rows.append((label, controller, *(f"{reasoning[key]:,}" for key in
                    ("frames", "forced_steps", "forced_candidates", "selected_forced_steps", "forced_episodes"))))
    for name, label in {
        "edge_single_minus_1.5/strict_upstream": "原版下 Edge 单候选减 1.5 单候选",
        "edge_single_minus_1.5/corrected_heading_v1": "航向轴修正下 Edge 单候选减 1.5 单候选",
        "edge_six_minus_single/strict_upstream": "原版下 Edge 六选一减单候选",
        "edge_six_minus_single/corrected_heading_v1": "航向轴修正下 Edge 六选一减单候选",
        "corrected_minus_strict/edge-single": "Edge 单候选下航向轴修正减原版",
        "corrected_minus_strict/1.5": "1.5 单候选下航向轴修正减原版",
        "corrected_minus_strict/edge": "Edge 六选一下航向轴修正减原版",
    }.items():
        row = summary["paired_hdscore_deltas"][name]
        deltas.append((label, f"{100 * row['mean_delta']:+.3f}",
                       f"[{100 * row['ci95'][0]:+.3f}, {100 * row['ci95'][1]:+.3f}]"))
    columns = ("模型与候选数", "控制器", "HD-score × 100", "四域等权 × 100", "NC × 100", "DAC × 100",
               "TTC × 100", "舒适度 × 100", "路线完成度 × 100", "HUGSIM PDMS × 100")
    return (
        "<section id='hugsim'><h2>HUGSIM 闭环</h2>"
        "<p>同一组 436 个发布配置覆盖 81 个重建场景。两条单候选主基线和 Edge 六选一对照均运行两套控制器及三个种子，共 7,848 条回合。"
        "航向轴修正将控制器中 <code>atan2</code> 的横向与前向输入顺序调正。仿真和评分使用同一套 HUGSIM 实现。</p>"
        + table(columns, metrics)
        + "<h3>Edge 六选一对照</h3>" + table(columns, controls)
        + "<p>主结果先对同一场景的三次重复取均值，再对 436 个配置等权平均。配对差值按重建场景做聚类自助抽样。</p>"
        + table(("配对比较", "HD-score 差值 × 100", "95% 区间"), deltas)
        + "<details><summary>逐域和逐种子 HD-score × 100</summary>"
        + table(("模型", "控制器", *(f"{d}（{summary['domains'][d]}）" for d in domains)), domains_rows)
        + table(("模型", "控制器", *SEEDS), seeds)
        + "</details><details><summary>观测适配与复核</summary><p>"
        "1.5 使用四路输入，Edge 使用六路输入。前窄视角取自校准后的正前方视角，Waymo 和 KITTI-360 保留 HUGSIM 后视屏蔽。"
        "相机按模型所需的时间槽选取最近的因果观测，Edge 保留实际捕获时间。闭环仿真使用 0.25 秒步长，"
        "动作由原模型预测在 0.5 至 4 秒的八个轨迹点。驾驶会话直接使用三个固定种子，交通随机流单独播种。"
        "原始分项、逐回合动作种子与场景身份均可从附录索引回查。</p>"
        "<p>Edge 的候选采样沿用 512 token 的原生推理预算。只在候选用满预算仍未输出动作标记时追加标记，"
        "由原生专家继续生成轨迹。两套控制器使用同一回退规则。</p>"
        + "<p>补跑和 Edge 单候选使用数据中原有的末点导航指令，补齐上游加密路线点时遗漏的一项。</p>"
        + table(("模型与候选数", "控制器", "规划步", "触发步", "触发候选", "选中回退候选的步", "触发回合"), reasoning_rows)
        + "</details></section>"
    )


def navsim(path):
    data = load(path)
    if data["status"] != "accepted":
        raise ValueError("NAVSIM report requires the complete accepted population")
    labels = {"TEST": "NAVTEST", "TRAIN": "TRAIN", "TUNE": "TUNE", "NAVTRAIN": "NAVTRAIN", "NAVHARD": "NAVHARD"}
    counts = {"TEST": 12146, "TRAIN": 85813, "TUNE": 17475, "NAVTRAIN": 103288, "NAVHARD": 5912}
    model_order = ("1.5", "edge-single")
    keys = {(row["model"], row["version"]) for row in data["models"]}
    if keys != {(model, version) for model in model_order for version in (1, 2)}:
        raise ValueError("NAVSIM report requires both models and both evaluators")
    main_rows, seeds, hard = [], [], []
    for row in sorted(data["models"], key=lambda r: (r["version"], model_order.index(r["model"]))):
        metric = "v1.1 PDMS" if row["version"] == 1 else "v2.2 ePDMS"
        populations = row["populations"]
        expected = set(counts) if row["version"] == 2 else set(counts) - {"NAVHARD"}
        if set(populations) != expected or any(populations[k]["scenes"] != counts[k] for k in expected):
            raise ValueError("NAVSIM report found incomplete scene counts")
        for split in labels:
            if split not in populations:
                continue
            cohort = populations[split]
            tag = [labels[split], LABEL[row["model"]]]
            if split != "NAVHARD":
                main_rows.append([*tag, metric, f"{cohort['scenes']:,}",
                                  f"{cohort['mean']:.3f} ± {cohort['seed_std']:.3f}"])
            for sample in cohort["seed_rows"]:
                if split == "NAVHARD":
                    hard.append([LABEL[row["model"]], sample["seed"], number(sample["stage1"]),
                                 number(sample["stage2"]), number(sample["value"])])
                else:
                    seeds.append([*tag, metric, sample["seed"], number(sample["value"])])
            if split == "NAVHARD":
                hard.append([LABEL[row["model"]], "三种子均值",
                             *[number(sum(r[k] for r in cohort["seed_rows"]) / len(cohort["seed_rows"]))
                               for k in ("stage1", "stage2", "value")]])
    return (
        "<section id='navsim'><h2>NAVSIM 基线</h2>"
        "<p>两模型同场景、同种子，每次生成一条轨迹。NAVTEST 与 NAVTRAIN 的两版评分读取同一条轨迹。"
        "表内分数按 0～100 展示，波动项为三种子标准差。</p>"
        + table(["场景范围", "模型", "指标", "场景数", "均值 ± 标准差"], main_rows)
        + "<h3>NAVHARD 两阶段</h3><p>225 个官方配对组覆盖 450 个原始和 5,462 个合成场景。"
        "反应式 IDM 参与两阶段仿真，最终分按官方配对权重与阶段乘积计算。</p>"
        + table(["模型", "种子", "阶段一", "阶段二", "最终 ePDMS"], hard)
        + "<details><summary>单阶段逐种子结果与输入适配</summary>"
        + table(["场景范围", "模型", "指标", "种子", "成绩"], seeds)
        + "<p>相机按物理视角映射，窄前视由标定裁切。原始图像约 2 Hz，"
          "时间槽复用最近因果观测。缺少导航意图时使用直行提示。复核资料包含逐场景评分及指标分项。</p>"
          "</details></section>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--acceptance", action="append", type=Path, required=True)
    parser.add_argument("--interim", action="store_true", help="Render a paired subset beside its temporary metrics")
    parser.add_argument("--anchor-summary", type=Path, help="Include the accepted phase-four representation cache")
    parser.add_argument("--hugsim-summary", type=Path, help="Include the accepted HUGSIM evaluation")
    parser.add_argument("--navsim-summary", type=Path, help="Include the accepted NAVSIM evaluation")
    parser.add_argument("--edge-single-summary", type=Path, help="Use the accepted AlpaSim single-candidate baselines")
    args = parser.parse_args()
    summary = load(args.summary)
    if args.interim:
        if not summary["provisional"] or not args.summary.resolve().is_relative_to(WORK / "aggregation"):
            parser.error("Use provisional, paired metrics in the task aggregation directory")
        outdir = args.summary.resolve().parent
        title = "Alpamayo 第一批闭环实验阶段报告"
        coverage = len(summary["paired_clips"]["public913"])
        scope = f"{coverage}／913 个共同场景 · {summary['confirmed_driver_session_seeds']:,} 条回合已核验种子"
        overview = (f"当前四个模型均有三个种子结果的共同场景为 {coverage} 个。"
                    f"筛选范围覆盖 {len(summary['paired_clips']['eval875'])}／875，额外范围覆盖 "
                    f"{len(summary['paired_clips']['excluded38'])}／38。数据仅代表当前配对覆盖。")
        filename = "interim_report.html"
    else:
        if (summary["provisional"] or summary["complete_rollouts"] != 10956
                or summary["confirmed_driver_session_seeds"] != 10956):
            parser.error("Use the complete official four-model, three-seed panel")
        outdir = PROJECT / "doc/work-output" / TASK.name
        title = "Alpamayo 第一批闭环实验"
        scope = "四模型 · 三种子 · 10,956 条正式回合"
        overview = "项目主模型为 Alpamayo 2 Edge，Alpamayo 1.5-10B 作为机制对照。完整场景和筛选场景逐一对齐固定的官方清单。"
        filename = "baseline_report.html"
    if sorted(load(path)["model"] for path in args.acceptance) != sorted(MODELS):
        parser.error("Supply one real 16-PPU acceptance for each baseline")
    outdir.mkdir(parents=True, exist_ok=True)
    gates, gate_links = hardware(args.acceptance, outdir)
    activity, activity_source = formal_utilization(summary, args.summary.resolve().with_name("compute-activity.json"))
    primary_model = "1.5" if args.interim else "edge"
    main_results = outcomes(summary)
    single = None
    if args.edge_single_summary:
        if args.interim:
            parser.error("Single-candidate baselines belong in the formal campaign report")
        single = load(args.edge_single_summary)
        scope = "单候选主基线 · 913 场景 · 三种子"
        overview = ("Alpamayo 2 Edge 与 Alpamayo 1.5-10B 均按单候选闭环计为主基线。"
                    "Edge 六选一使用同一权重、场景和种子，差值衡量多候选采样与横向一致性选轨的合计影响。")
        primary_model = "edge-single"
        main_results = (alpasim_single(args.edge_single_summary)
                        + "<details><summary>首轮四模型基线归档</summary>" + main_results + "</details>")
    def headline(cohort):
        if single:
            return single["results"][cohort]["all-seeds"]["edge_single"]
        return summary["results"][cohort][primary_model]["all-seeds"]

    primary_rows = []
    if summary["paired_clips"]["eval875"]:
        primary_rows.append(("V5 筛选范围", headline("eval875")))
    if not args.interim or len(summary["paired_clips"]["public913"]) != len(summary["paired_clips"]["eval875"]):
        primary_rows.append(("完整公开范围", headline("public913")))
    primary = table((LABEL[primary_model], "Scene Score", "责任事件距离（km）", "责任事件回合", "观测里程（km）"), [
        (name, number(metrics[SCORE], 4), number(metrics[DISTANCE]), metrics["rollouts_with_at_fault_incident"],
         number(metrics["observed_distance_km_all_repetitions"]))
        for name, metrics in primary_rows
    ])
    versions = table(("模型", "Runtime RPC", "Renderer RPC", "Physics RPC", "驾驶器 RPC"), [
        (LABEL[model], *(summary["rpc_version_tags"][model][part] for part in ("runtime", "renderer", "physics", "driver")))
        for model in MODELS
    ])
    sources = [
        (args.summary.resolve(), "成绩与场景名单"), (TASK / "PLAN.md", "实验计划"),
        (PROJECT / "README.md", "基础设施手册"), (WORK / "performance/edge-ppu-ab.json", "Edge A/B"),
        (WORK / "performance/alpa15-ppu-replay-summary.json", "1.5 性能诊断"),
        (WORK / "performance/alpa15-scheduling-replay.json", "1.5 分片尾部重放"), (DENSITY, "1.5 并发对照底表"),
        (activity_source, "正式任务利用率底表"),
        (WORK / "performance/alpa15-dsw-dlc-asl.json", "同场景跨环境核对"),
    ]
    if single:
        sources.extend([
            (args.edge_single_summary.resolve(), "AlpaSim 单候选成绩与配对比较"),
            (TASK / "code/edge_single.py", "AlpaSim 单候选运行与复核"),
        ])
    geometry = ""
    if not args.interim:
        repair = load(EDGE_GEOMETRY)
        geometry = (
            "<p>在附加 38 个场景中，AlpaSim 几何导航无可用路点时会给出空指令，2 Edge 会拒绝该输入。"
            f"正式结果保留原批次 {repair['original_successes_retained']} 条有效回合，"
            f"用原种子补跑 {repair['repair_successes']} 条。仅将空指令填为 <code>Continue straight</code>，"
            f"实际发生于 {repair['repair_rollouts_with_fallback']} 条回合、{repair['repair_fallback_steps']:,} 个导航步骤。"
            "875 个 V5 录制导航场景的成绩使用原始回合。</p>"
        )
        if single:
            geometry = "<details><summary>Edge 六选一的几何导航接续</summary>" + geometry + "</details>"
        sources.extend([
            (PROJECT / "public/manifests/nurec-26.01-public913.csv", "完整公开清单"),
            (PROJECT / "public/manifests/nurec-26.01-eval875.csv", "官方筛选清单"),
            (WORK / "stages/suite-ready-913.json", "数据验收回执"),
            (WORK / "stages/geometry-common-final.json", "38 场景的冻结配置"),
            (EDGE_GEOMETRY, "Edge 几何导航补跑及逐步回退记录"),
            (Path(repair["dsw_acceptance"]), "Edge 空导航实景验收"),
            (TASK / "code/audit_edge_geometry.py", "Edge 补跑复核入口"),
        ])
    anchor_section = ""
    anchor_nav = ""
    if args.anchor_summary:
        if args.interim:
            parser.error("Representation results belong in the formal campaign report")
        anchor_section = representations(args.anchor_summary)
        anchor_nav = '<a href="#representations">驾驶表征</a>'
        sources.extend([
            (args.anchor_summary.resolve(), "表征缓存汇总"),
            (args.anchor_summary.resolve().with_name("cache-index.json"), "逐回合索引"),
            (TASK / "code/anchor_replay.py", "回放与表征采集"),
            (TASK / "code/anchor_summary.py", "缓存核验入口"),
        ])
    hugsim_section = ""
    hugsim_nav = ""
    if args.hugsim_summary:
        if args.interim:
            parser.error("HUGSIM results belong in the formal campaign report")
        hugsim_section = hugsim(args.hugsim_summary)
        hugsim_nav = '<a href="#hugsim">HUGSIM 闭环</a>'
        sources.extend([
            (args.hugsim_summary.resolve(), "HUGSIM 成绩及配对区间"),
            (args.hugsim_summary.resolve().with_name("episode-index.json"), "HUGSIM 逐回合索引"),
            (args.hugsim_summary.resolve().with_name("population.json"), "HUGSIM 场景快照"),
            (TASK / "code/hugsim/simulator.py", "HUGSIM 运行入口"),
            (TASK / "code/hugsim/aggregate.py", "HUGSIM 汇总与复核"),
        ])
    navsim_section = ""
    navsim_nav = ""
    if args.navsim_summary:
        if args.interim:
            parser.error("NAVSIM results belong in the formal campaign report")
        navsim_section = navsim(args.navsim_summary)
        navsim_nav = '<a href="#navsim">NAVSIM</a>'
        text_summary = WORK / "navsim-text/summary.json"
        if text_summary.is_file():
            navsim_section += "\n" + render_navsim_text(load(text_summary), TASK, outdir)
            navsim_nav += '<a href="#navsim-text">推理文本补采</a>'
        sources.extend([
            (args.navsim_summary.resolve(), "NAVSIM 各模型逐种子、分项与评分 CSV 索引"),
            (WORK / "navsim/submission.json", "NAVSIM 计算计划与任务回执"),
            (TASK / "code/navsim/aggregate.py", "NAVSIM 全量覆盖与官方聚合入口"),
        ])
    files = " · ".join(source_link(outdir, p, label) for p, label in sources)
    document = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
:root{{color-scheme:light;font:16px/1.7 system-ui,"Noto Sans CJK SC",sans-serif;color:#192a3b;background:#f3f6f8}}
body{{max-width:1280px;margin:auto;padding:2rem 1.5rem;display:grid;grid-template-columns:11rem minmax(0,1fr);gap:2rem}}
nav{{position:sticky;top:2rem;align-self:start;padding-block:1rem}} nav a{{display:block;padding:.35rem 0}}
a{{color:#155978}} main{{min-width:0}} header{{border-bottom:2px solid #155978;padding:0 0 .6rem}}
section{{background:white;margin:1.25rem 0;padding:1.25rem 1.5rem;border:1px solid #dbe5eb;border-radius:8px}}
h1,h2,h3{{line-height:1.35;margin:.3em 0 .7em}} .table{{overflow:auto}} table{{width:100%;border-collapse:collapse}}
th,td{{padding:.55rem;border-bottom:1px solid #dbe5eb;text-align:center;white-space:nowrap}}
th:first-child{{text-align:left}} thead{{background:#ecf3f7}} summary{{cursor:pointer;margin:.8rem 0}} details{{margin-top:.9rem}}
@media(max-width:760px){{body{{display:block;padding:.75rem}}nav{{position:static;display:flex;gap:1rem;padding:.2rem 0;flex-wrap:wrap}}section{{padding:.85rem}}}}
</style><body><nav aria-label="目录"><a href="#outcomes">基线结果</a><a href="#hardware">基础设施</a><a href="#performance">性能与利用率</a>{anchor_nav}{hugsim_nav}{navsim_nav}<a href="#appendix">复核资料</a></nav>
<main><header><h1>{title}</h1><p>NuRec 26.01 · AlpaSim Evaluator 1.36.0 · {scope}</p>{primary}</header>
<section id="outcomes"><h2>AlpaSim 闭环基线</h2><p>{overview}</p>{main_results}{geometry}
<p>Scene Score 范围为 0～1，按场景等权汇总。At-fault Incident Distance 由 Evaluator 对每个种子计算观测总里程除以责任事件数，再按三个种子汇总。若某个种子没有责任事件，三种子结果可能显示为破折号，对应官方 JSON 的 null。</p></section>
<section id="hardware"><h2>基础设施验收</h2><p>每个活跃 PPU 独立运行仿真与驾驶服务。Warp 物理和统一的 Evaluator 使用 CPU，NuRec 渲染和驾驶推理使用 PPU。四模型共用自建 NuRec 26.10 GSplat，AlpaSim 0.197 的官方默认传感器镜像为 NRE 26.04。</p>{gates}<p>{gate_links}</p></section>
<section id="performance"><h2>性能与利用率</h2>{performance()}{activity}{utilization()}</section>
{anchor_section}
{hugsim_section}
{navsim_section}
<section id="appendix"><h2>复核资料</h2><details><summary>固定口径和服务版本</summary><p>种子为 20261121、20261122、20261123，已在 {summary['confirmed_driver_session_seeds']:,} 份 ASL 的驾驶器会话请求中逐条核验。驱动按会话种子与推理计数播种，公共配置采用 199 步和 2.2 秒记录预热。ReCogDrive 使用官方 IL／RL 与共用 VLM，经单独封装后接入同版 Runtime 与 Evaluator。下表为服务回执中的 RPC 版本标识。</p>{versions}</details><p>{files}</p></section></main></body></html>"""
    output = outdir / filename
    output.write_text(document, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
