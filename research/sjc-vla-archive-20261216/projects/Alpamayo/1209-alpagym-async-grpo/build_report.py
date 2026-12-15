"""Build the task report from validated run summaries."""

from html import escape
import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
OUTPUT = PACKAGE.parent / "doc/work-output" / PACKAGE.name / "report.html"
EVIDENCE = f"../../../{PACKAGE.name}/evidence"
RUNS = {
    "expert": [
        ("sync48-expert-192-v1", "同步 GRPO", "每卡采样及训练"),
        ("async48-expert-shared-12-4-m8", "共卡首档", "12 采样＋4 训练"),
        ("async48-expert-shared-10-6-m8", "共卡调整", "10 采样＋6 训练"),
        ("async48-expert-shared-10-6-b2", "共卡回放合批", "10 采样＋6 训练"),
        ("async48-expert-shared-11-5-b2", "共卡相邻档", "11 采样＋5 训练"),
        ("async48-expert-shared-9-7-b2", "共卡相邻档", "9 采样＋7 训练"),
        ("async48-expert-shared-12-4-b2", "共卡外侧复测", "12 采样＋4 训练"),
        ("async48-expert-split-6-6-4-m8", "分卡首档", "6 渲染＋6 驾驶＋4 训练"),
        ("async48-expert-split-4-8-4-m8", "分卡调整", "4 渲染＋8 驾驶＋4 训练"),
        ("async48-expert-split-4-8-4-b2", "分卡回放合批", "4 渲染＋8 驾驶＋4 训练"),
        ("async48-expert-split-3-9-4-b2", "分卡相邻档", "3 渲染＋9 驾驶＋4 训练"),
        ("async48-expert-split-4-7-5-b2", "分卡相邻档", "4 渲染＋7 驾驶＋5 训练"),
        ("async48-expert-split-5-8-3-b2", "分卡多配渲染", "5 渲染＋8 驾驶＋3 训练"),
        ("async48-expert-shared-11-5-warm", "共卡整轮预热", "11 采样＋5 训练"),
        ("async48-expert-shared-10-6-warm", "共卡整轮预热", "10 采样＋6 训练"),
        ("async48-expert-shared-12-4-warm", "共卡整轮预热", "12 采样＋4 训练"),
        ("async48-expert-split-4-8-4-warm", "分卡整轮预热", "4 渲染＋8 驾驶＋4 训练"),
        ("async48-expert-split-5-8-3-warm", "分卡整轮预热", "5 渲染＋8 驾驶＋3 训练"),
    ],
    "vlm": [
        ("sync48-vlm-192-v1", "同步 GRPO", "每卡采样及训练"),
        ("async48-vlm-shared", "共卡，批量 4", "8 采样＋8 训练"),
        ("async48-vlm-split", "分卡，批量 4", "4 渲染＋6 驾驶＋6 训练"),
        ("async48-vlm-shared-m8", "共卡，批量 8", "8 采样＋8 训练"),
        ("async48-vlm-split-m8", "分卡，批量 8", "4 渲染＋6 驾驶＋6 训练"),
    ],
}


def load(run):
    path = PACKAGE / "evidence" / f"{run}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def measured_runs(scope, fully_warmed):
    key = "fully_warmed_performance" if fully_warmed else "hot_performance"
    for run, label, layout in RUNS[scope]:
        row = load(run)
        if row is None or key not in row:
            continue
        if fully_warmed or run.startswith("sync") or "fully_warmed_performance" not in row:
            yield run, label, layout, row[key]


def leaders(scope):
    runs = list(measured_runs(scope, fully_warmed=True))
    choices = []
    reference = next((metrics["combinations_per_hour"] for run, _, _, metrics in runs
                      if run.startswith("sync")), None)
    for topology, title in (("shared", "渲染与驾驶共卡"), ("split", "渲染与驾驶分卡")):
        candidates = [row for row in runs if f"-{topology}" in row[0]]
        if not candidates:
            continue
        run, _, layout, metrics = max(candidates, key=lambda row: row[3]["combinations_per_hour"])
        rate = metrics["combinations_per_hour"]
        comparison = f"，较同步 {rate / reference - 1:+.1%}" if reference else ""
        choices.append(f'<p><strong>{title}</strong> {escape(layout)}，'
                       f'<a href="{EVIDENCE}/{run}.json">{rate:,.0f} 组合/小时</a>{comparison}。</p>')
    return "<div class='leaders'>" + "".join(choices) + "</div>" if choices else ""


def render_table(scope, fully_warmed=True):
    runs = list(measured_runs(scope, fully_warmed))
    reference = next((metrics["combinations_per_hour"] for run, _, _, metrics in runs
                      if run.startswith("sync")), None)
    lines = []
    for run, label, layout, m in runs:
        ratio = m["combinations_per_hour"] / reference - 1 if reference else None
        gain = "基准" if run.startswith("sync") else (f"{ratio:+.1%}" if ratio is not None else "待对照")
        cells = [label, layout, f'{m["combinations_per_hour"]:,.0f}', f'{m["mean_util_pct"]:.2f}%',
                 f'{m["mean_memory_gib"]:.2f}', f'{m["peak_memory_gib"]:.2f}', gain]
        lines.append("<tr>" + "".join(f"<td>{escape(s)}</td>" for s in cells)
                     + f'<td><a href="{EVIDENCE}/{run}.json">验收</a></td></tr>')
    if not lines:
        return "<p>等待首项验收。</p>"
    columns = ["配置", "每台节点分工", "组合/小时", "平均算力", "平均显存 GiB/卡", "单卡峰值 GiB", "吞吐变化", "记录"]
    headers = "".join(f"<th scope='col'>{col}</th>" for col in columns)
    return "<div class='table'><table><thead><tr>" + headers + "</tr></thead><tbody>" + "".join(lines) + "</tbody></table></div>"


def status(run, label):
    row = load(run)
    if not row:
        return f"<li>{escape(label)}待验收。</li>"
    cameras = row.get("camera_counts", [])
    camera_note = f"每趟使用 {cameras[0]} 路相机。" if len(cameras) == 1 else ""
    return (f"<li>{escape(label)}完成 {row['turns']} 趟、{row['steps']} 次更新。{camera_note}"
            f'<a href="{EVIDENCE}/{run}.json">验收</a></li>')


def expert_diagnostics():
    runs = ("async48-expert-shared-10-6-warm", "async48-expert-shared-11-5-warm",
            "async48-expert-split-4-8-4-warm")
    if not all(load(run) for run in runs):
        return ""
    return """<details><summary>动作专家配比为何这样选</summary>
<p>每遍清单每节点分到 64 个起点。共卡 10＋6 可同时开 30 个双趟组，每个位置开两组后剩余 4 个起点，少数采样进程需要再开一组。共卡 11＋5 可同时开 33 组，每个位置最多开两组即可排完。实测 10＋6 限流时间减少，单位时间内提交的有效组合仍更少。</p>
<p>分卡 4＋8＋4 两遍复跑全程没有触发限流，单趟仿真中位约 24 秒。共卡 11＋5 的单趟中位约 16 秒，且有更多卡同时采样。分卡的单卡峰值显存较低，端到端吞吐由采样供给限制。</p></details>"""


def rollout_stage():
    rows = []
    for topology, title in (("sync", "同步"), ("shared", "异步共卡"), ("split", "异步分卡")):
        baseline = load(f"batch96-{topology}-reference")
        reference = baseline["fully_warmed_performance"]["combinations_per_hour"] if baseline else None
        tuned = "双 Driver，每卡 2 组" if topology == "sync" else "双 Driver，每卡上限 4 组"
        for variant, name in (("reference", "原配方"), ("b4", "共享 Driver，Batch 上限 4"),
                              ("queue", "共享派发与预取"), ("tuned", tuned),
                              ("k4", "原 Driver，每卡 4 组"),
                              ("native-pipeline", "回放流水线，首步前置复用，训练 Batch 4"),
                              ("affinity", "共享派发与渲染缓存约束"),
                              ("2r", "2 渲染＋10 驾驶＋4 训练"), ("9d7t", "9 采样＋7 训练，每卡上限 4 组"),
                              ("k4-pipeline", "8 采样＋8 训练，回放流水线与首步 VLM 复用")):
            run = f"batch96-{topology}-{variant}"
            if run == "batch96-split-tuned":
                run = "batch96-split-tuned-v2"
            result = load(run)
            if not result or "fully_warmed_performance" not in result:
                continue
            if variant in ("tuned", "k4") and result.get("hot_peak_groups_per_driver"):
                name += f'，实到 {result["hot_peak_groups_per_driver"]} 组'
            if variant == "k4" and topology == "shared":
                name += "，8 采样＋8 训练"
            rates = result["fully_warmed_performance"]
            batch = result.get("rollout_mean_batch", 1)
            hits = result.get("prefetch_hits", 0)
            attempts = result.get("prefetch_rollouts", 0)
            change = (f'{rates["combinations_per_hour"] / reference - 1:+.1%}'
                      if reference and variant != "reference" else "–")
            values = (title, name, f'{rates["combinations_per_hour"]:,.0f}',
                      f'{rates["mean_util_pct"]:.2f}%', f'{rates["mean_memory_gib"]:.2f}',
                      f'{rates["peak_memory_gib"]:.2f}', change, f'{batch:.2f}',
                      f'{hits}/{attempts}' if attempts else '–')
            rows.append("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in values)
                        + f'<td><a href="{EVIDENCE}/{run}.json">验收</a></td></tr>')
    for variant, name in (("pipeline", "回放写入与驾驶重叠，训练合批"),
                          ("prefix", "回放流水线与首个驾驶请求的 VLM 前置复用"),
                          ("width1", "回放写入与驾驶重叠，逐条训练")):
        run = f"batch96-sync-{variant}"
        result = load(run)
        baseline = load("batch96-sync-reference")
        if not result or not baseline:
            continue
        rates = result["fully_warmed_performance"]
        ratio = rates["combinations_per_hour"] / baseline["fully_warmed_performance"]["combinations_per_hour"] - 1
        values = ("同步", name, f'{rates["combinations_per_hour"]:,.0f}', f'{rates["mean_util_pct"]:.2f}%',
                  f'{rates["mean_memory_gib"]:.2f}', f'{rates["peak_memory_gib"]:.2f}', f'{ratio:+.1%}', '1.00', '–')
        rows.append("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in values)
                    + f'<td><a href="{EVIDENCE}/{run}.json">验收</a></td></tr>')
    if not rows:
        return "<p>固定起点的完整热态对照待验收。</p>"
    columns = ("训练拓扑", "采样配置", "组合/小时", "平均算力", "平均显存 GiB/卡",
               "峰值显存 GiB/卡", "较该拓扑原配方", "实际平均 Batch", "预取命中/驾车趟数", "记录")
    return ("<div class='table'><table><thead><tr>" + "".join(f"<th scope='col'>{x}</th>" for x in columns)
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def rollout_recommendations():
    recipes = (
        ("同步", ("sync-width1", "sync-prefix", "sync-pipeline")),
        ("异步共卡", ("shared-k4-pipeline", "shared-9d7t", "shared-k4")),
        ("异步分卡", ("split-affinity", "split-2r")),
    )
    labels = {
        "sync-width1": "16 卡轮流采样和训练，驾驶与回放写盘重叠",
        "sync-prefix": "16 卡轮流采样和训练，回放流水线与首步 VLM 复用",
        "sync-pipeline": "16 卡轮流采样和训练，回放流水线与训练合批",
        "shared-k4-pipeline": "8 采样＋8 训练，每采样卡 4 组，回放流水线与首步 VLM 复用",
        "shared-9d7t": "9 采样＋7 训练，每采样卡最多 4 组",
        "shared-k4": "8 采样＋8 训练，每采样卡 4 组",
        "split-affinity": "4 渲染＋8 驾驶＋4 训练，每驾驶卡 3 组，缓存约束派发与预取",
        "split-2r": "2 渲染＋10 驾驶＋4 训练，每驾驶卡最多 4 组，固定派发",
    }
    baseline = load("batch96-sync-reference")
    if not baseline:
        return ""
    reference = baseline["fully_warmed_performance"]["combinations_per_hour"]
    items = []
    for title, names in recipes:
        candidates = [(name, load(f"batch96-{name}")) for name in names]
        if not all(row for _, row in candidates):
            continue
        name, result = max(candidates, key=lambda x: x[1]["fully_warmed_performance"]["combinations_per_hour"])
        throughput = result["fully_warmed_performance"]["combinations_per_hour"]
        items.append(f'<li><strong>{title}</strong>，{labels[name]}。较原同步配方 {throughput / reference - 1:+.1%}。'
                     f'<a href="{EVIDENCE}/{result["run"]}.json">{throughput:,.0f} 组合/小时</a></li>')
    if not items:
        return ""
    return '<div class="leaders"><p>96 起点热态两遍复跑选型</p><ul>' + "".join(items) + "</ul></div>"


def sustained_leaders():
    runs = [row for path in PACKAGE.joinpath("evidence").glob("batch96-bottleneck-*.json")
            if "fully_warmed_performance" in (row := load(path.stem)) and row.get("measured_groups") == 480]
    base = load("batch96-bottleneck-width2")
    if not base or not runs:
        return ""
    best = max(runs, key=lambda r: r["fully_warmed_performance"]["combinations_per_hour"])
    high = max(runs, key=lambda r: r["fully_warmed_performance"]["mean_util_pct"])
    metric = best["fully_warmed_performance"]
    high_util = high["fully_warmed_performance"]["mean_util_pct"]
    rate = metric["combinations_per_hour"]
    gain = rate / base["fully_warmed_performance"]["combinations_per_hour"] - 1
    return (f'<div class="leaders"><p>固定 96 起点完整预热后复跑五遍，三节点最佳实测 '
            f'<strong>{rate:,.0f} 有效组合/小时</strong>，较同口径原配方快 {gain:.1%}。'
            f'该配方平均算力 {metric["mean_util_pct"]:.2f}%，平均显存 {metric["mean_memory_gib"]:.2f} GiB/卡，'
            f'峰值 {metric["peak_memory_gib"]:.2f} GiB/卡。'
            f'<a href="{EVIDENCE}/{best["run"]}.json">最佳吞吐验收</a></p>'
            f'<p>同口径下热态平均算力最高 {high_util:.2f}%，本轮目标为 75%。'
            f'<a href="{EVIDENCE}/{high["run"]}.json">最高算力实测</a></p></div>')


def utilization_conclusion():
    profiles = [row for path in PACKAGE.joinpath("evidence").glob("batch96-*.json")
                if "fully_warmed_performance" in (row := load(path.stem)) and row["measured_groups"] == 192]
    if not profiles or not load("batch96-shared-k4-pipeline"):
        return ""
    high = max(profiles, key=lambda r: r["fully_warmed_performance"]["mean_util_pct"])
    return (f'<p>两遍复跑阶段的 48 卡热态平均算力最高观测为 '
            f'{high["fully_warmed_performance"]["mean_util_pct"]:.2f}%。同步轮的评分收尾主要用 CPU，'
            '采样和更新各有等待。异步分卡时，驾驶请求和渲染互相供数，训练仍受完整双趟回放到达速度约束。'
            '减少回放等待和场景切换能增加有效吞吐，强行增加合批或并发也可能延长单步时间。'
            '选型适用于本次三节点、固定起点、六相机短闭环，长期训练需重新复核。'
            f'<a href="{EVIDENCE}/{high["run"]}.json">最高利用率实测</a></p>')


def bottleneck_stage():
    variants = (("width2", "当前配方，动作专家前向 2 条"),
                ("width4", "动作专家前向 4 条"),
                ("oldest", "固定槽优先派发较早的遍次"),
                ("mmap", "优先早遍次并以内存映射读取回放"),
                ("width8", "动作专家前向 8 条"),
                ("pack", "前向 8 条，回放张量直接组装"),
                ("pinned", "前向 8 条，张量组装与传输重叠"),
                ("buffer64", "张量组装与传输重叠，每台最多 64 组在途"),
                ("9d7t", "每台 9 采样＋7 训练，维持 64 组在途"))
    rows = []
    completed = []
    for variant, name in variants:
        run = f"batch96-bottleneck-{variant}"
        result = load(run)
        if not result:
            continue
        p = result["fully_warmed_performance"]
        completed.append((name, run, p["combinations_per_hour"]))
        values = (name, f'{p["combinations_per_hour"]:,.0f}', f'{p["mean_util_pct"]:.2f}%',
                  f'{p["mean_memory_gib"]:.2f}', f'{p["peak_memory_gib"]:.2f}')
        links = f'<a href="{EVIDENCE}/{run}.json">验收</a>'
        if load(f"{run}-profile"):
            links += f' · <a href="{EVIDENCE}/{run}-profile.json">训练时间分解</a>'
        rows.append("<tr>" + "".join(f"<td>{escape(val)}</td>" for val in values) + f"<td>{links}</td></tr>")
    if not rows:
        return ""
    names = ("配置", "组合/小时", "平均算力", "平均显存 GiB/卡", "峰值显存 GiB/卡", "记录")
    heading = "".join(f'<th scope="col">{name}</th>' for name in names)
    name, run, rate = max(completed, key=lambda row: row[2])
    lead = (f'<p>五遍复跑的最高实测吞吐为 <strong>{rate:,.0f} 组合/小时</strong>，'
            f'配置为 {escape(name)}。<a href="{EVIDENCE}/{run}.json">验收结果</a></p>')
    baseline = load("batch96-bottleneck-width2-profile")
    notes = ""
    if baseline:
        overlap = baseline["mean_overlap_gpu_util_pct"]
        stages = baseline["median_seconds_per_trainer_rank_step"]
        notes = (f'<p>两条前向的原配方在采训重叠阶段，采样卡平均算力 {overlap["sampling"]:.2f}%，'
                 f'训练卡 {overlap["training"]:.2f}%。只计训练卡已收到决策至提交更新的窗口为 '
                 f'{baseline["mean_optimizer_window_gpu_util_pct"]:.2f}%。'
                 f'每训练卡每步的回放读取中位 {stages["replay_load_seconds"]:.2f} 秒，'
                 f'包含读取的回放与反向计算中位 {stages["replay_and_backward_seconds"]:.2f} 秒，'
                 f'梯度归约、整理与裁剪合计中位 {stages["reduce_and_clip_seconds"]:.2f} 秒。'
                 f'最后一次更新，各卡开始时间相差 {baseline["last_update_start_spread_seconds"]:.1f} 秒。'
                 f'<a href="{EVIDENCE}/batch96-bottleneck-width2-profile.json">逐卡与各步证据</a></p>')
    pinned = load("batch96-bottleneck-pinned")
    buffered = load("batch96-bottleneck-buffer64")
    if pinned and buffered:
        notes += (f'<p>在途上限从 48 提到 64 组后，三台含预热的累计限流时间从 '
                  f'{pinned["throttle_seconds"]:.1f} 秒降到 {buffered["throttle_seconds"]:.1f} 秒。'
                  f'一次更新内的平均版本差最高值从 {pinned["max_mean_lag"]:.2f} 增至 '
                  f'{buffered["max_mean_lag"]:.2f}，热态补采为 {buffered["hot_retry_groups"]} 组。'
                  f'<a href="{EVIDENCE}/batch96-bottleneck-buffer64.json">在途与版本时效验收</a></p>')
    roles = load("batch96-bottleneck-9d7t-profile")
    if roles:
        actor = roles["nodes"][0]["median_seconds_per_driver_decision"]
        notes += (f'<p>9 采样＋7 训练的逐调用记录显示，节点 0 每个驾驶决策的模型输入准备中位 '
                  f'{actor["prepare_model_inputs_s"]:.2f} 秒，VLM 生成 {actor["vlm_generation_s"]:.2f} 秒，'
                  f'动作专家含回放复制 {actor["expert_and_replay_copy_s"]:.2f} 秒。'
                  f'<a href="{EVIDENCE}/batch96-bottleneck-9d7t-profile.json">三节点驾驶计时</a></p>')
    return ('<details><summary>持续运行的算力复查</summary><p>每台采用 8 采样＋8 训练，另列配比对照。同一 96 起点清单完整预热后复跑五遍，'
            '共 480 组，每个起点开两趟。四项主指标计入整段热态，时间分解另单列采样与训练重叠窗口。</p>' + lead +
            '<div class="table"><table><thead><tr>' + heading + '</tr></thead><tbody>' + "".join(rows) +
            '</tbody></table></div>' + notes + '</details>')


def rollout_tradeoffs():
    sources = ("batch96-sync-reference", "batch96-sync-width1", "batch96-shared-b4",
               "batch96-split-queue", "batch96-split-affinity")
    if not all(load(run) for run in sources):
        return ""
    return f"""<details><summary>合批、并发和派发的取舍</summary>
<p>共卡合批把平均显存从 36.88 降到 18.02 GiB/卡，实际平均 Batch 2.21，端到端吞吐从 11,073 降到 7,727 组合/小时。多开一个 Driver 缓解了单引擎排队，两个 Driver 的配方在这份清单实际同时到达三组。四组真的跑满后，原独立 Driver 能把采样卡减到八张，腾出的卡用来训练。<a href="{EVIDENCE}/batch96-shared-b4.json">合批</a> · <a href="{EVIDENCE}/batch96-shared-tuned.json">双 Driver</a> · <a href="{EVIDENCE}/batch96-shared-k4.json">四组并发</a></p>
<p>分卡共享派发增加了场景切换。加入缓存约束后，单趟热态中位时间从约 24.2 秒降到 15.1 秒，吞吐从 8,202 提至 10,298 组合/小时。该配方每个采样位置只在两个可热存的场景间派发。<a href="{EVIDENCE}/batch96-split-queue.json">无缓存约束</a> · <a href="{EVIDENCE}/batch96-split-affinity.json">两场景缓存约束</a></p>
<p>同步的逐条训练版把平均评分收尾从 2.92 秒降到 1.59 秒，更新与发布则从 8.60 秒增到 8.83 秒。这里的计时用于判断瓶颈，选型用最终有效吞吐。双 Driver 同步对照的三个节点均提交了四次更新，退出时受运行中改动启动脚本影响，队列回执为失败。表中保留原始结果作为诊断。<a href="{EVIDENCE}/batch96-sync-width1-r0/result.json">同步逐轮记录</a> · <a href="{EVIDENCE}/batch96-sync-tuned.json">退出异常记录</a></p>
</details>"""


def local_driver_diagnostics():
    variants = (("native", "原驾驶输入路径"), ("input", "首步完整输入复用"),
                ("batch", "驾驶请求合批与异步写入"), ("cpu2", "驾驶端两条 CPU 线程"),
                ("resize", "复用逐帧缩放结果"), ("device", "PPU 图像缩放及输入准备"),
                ("batch2", "每卡两份 Driver，等待 80 ms 合批"),
                ("copy", "驾驶时异步复制动作专家回放"),
                ("10d6t", "每台 10 采样＋6 训练"),
                ("split4r", "每台 4 渲染＋8 驾驶＋4 训练"),
                ("split2r", "每台 2 渲染＋10 驾驶＋4 训练"),
                ("split2r5t", "每台 2 渲染＋9 驾驶＋5 训练，绑定就近 CPU"),
                ("combined", "异步回放复制与 PPU 图像处理"),
                ("mini16", "本地批次 16，每次并行重算 8 条决策"),
                ("vision-v2", "按图像尺寸合批并复用历史视觉特征"),
                ("numa-v2", "两颗 CPU 均摊角色，并绑定就近 CPU"),
                ("vision-fast", "用像素对照降低视觉缓存校验开销"),
                ("vision9d7t", "视觉复用配方改为 9 采样＋7 训练"),
                ("decode-graph", "官方图解码与原始驾驶流程"),
                ("decode-compiled", "编译图解码，异步复制该路径的回放"),
                ("score-overlap", "CPU 评分期间接着采样"),
                ("render-share", "两个固定场景共用一个渲染进程"),
                ("render-parallel", "共用渲染进程内用两条线程出图"),
                ("cleanup-control", "本地文件回放，单线程回收"),
                ("cleanup-parallel", "本地文件回放，四线程回收"),
                ("replay-memory-v2", "有界内存回放，超额落盘"),
                ("decode-cleanup", "编译解码、评分重叠和四线程回收"),
                ("split-files", "各场景独立渲染，评分重叠与四线程回收"),
                ("decode-memory", "编译解码与有界内存回放"),
                ("decode-8d8t", "编译解码，8 采样＋8 训练"),
                ("decode-split", "编译解码，2 渲染＋9 驾驶＋5 训练"),
                ("split-6t", "编译解码，2 渲染＋8 驾驶＋6 训练"),
                ("split-1r7t", "共用渲染后端，1 渲染＋8 驾驶＋7 训练"),
                ("prefix-graph", "首步前置状态复用后进入图解码"),
                ("force-gt", "复用跟随录制轨迹阶段的相机画面"),
                ("controller-reuse-v2", "跨回合复用同一控制求解器的编译结果"))
    rows = []
    for variant, label in variants:
        run = f"local32-bottleneck-{variant}"
        result = load(run)
        if not result:
            continue
        rates = result["fully_warmed_performance"]
        values = (label, f'{rates["combinations_per_hour"]:,.0f}', f'{rates["mean_util_pct"]:.2f}%',
                  f'{rates["mean_memory_gib"]:.2f}', f'{rates["peak_memory_gib"]:.2f}')
        links = f'<a href="{EVIDENCE}/{run}.json">验收</a>'
        if load(f"{run}-profile"):
            links += f' · <a href="{EVIDENCE}/{run}-profile.json">分段计时</a>'
        rows.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + f"<td>{links}</td></tr>")
    if not rows:
        return ""
    columns = ("诊断配置", "组合/小时", "平均算力", "平均显存 GiB/卡", "峰值显存 GiB/卡", "记录")
    heading = "".join(f'<th scope="col">{label}</th>' for label in columns)
    before = load("local32-bottleneck-native-profile")
    cache = load("local32-bottleneck-input-profile")
    note = ""
    if before and cache:
        row = cache["nodes"][0]
        first = before["nodes"][0]["median_seconds_per_first_decision"]["prepare_model_inputs_s"]
        cached = row["median_seconds_per_first_decision"]["prepare_model_inputs_s"]
        hits = row["driver_input_cache"]
        note = (f'<p>完全一致的首步输入复用命中 {hits["hits"]}/{hits["requests"]}，首步模型输入准备中位由 '
                f'{first:.2f} 秒降至 {cached:.2f} 秒。'
                f'<a href="{EVIDENCE}/local32-bottleneck-input-profile.json">输入缓存复核</a></p>')
    device_check = load("device-resize-warm-reward-check")
    if device_check:
        note += (f'<p>PPU 图像处理保留相同相机和输入结构。固定场景、起点、种子和初始权重的 '
                 f'{device_check["paired_trajectories"]} 趟对照中，单趟奖励最大绝对差为 '
                 f'{device_check["maximum_abs_reward_difference"]:.2g}。'
                 f'<a href="{EVIDENCE}/device-resize-warm-reward-check.json">实际奖励复核</a> · '
                 f'<a href="{EVIDENCE}/device-resize-dsw.json">像素差核对</a></p>')
    batches = load("local32-bottleneck-batch2")
    if batches:
        note += (f'<p>把同卡 Driver 副本数降到 2、批收集间隔设为 80 ms 后，实际平均批大小为 '
                 f'{batches["rollout_mean_batch"]:.2f}，峰值显存 '
                 f'{batches["fully_warmed_performance"]["peak_memory_gib"]:.2f} GiB/卡。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-batch2.json">实际批大小分布</a></p>')
    transition_pack = load("expert-transition-pack-dsw")
    if transition_pack:
        baseline, _, packed = transition_pack["results"]
        note += (f'<p>四个去噪步合并前向在 DSW 合成回放上将单步耗时由 '
                 f'{baseline["seconds"]:.3f} 秒降至 {packed["seconds"]:.3f} 秒。'
                 f'整条动作的对数概率比最大偏差达 {packed["joint_logratio_max_abs"]:.2f}，'
                 f'梯度相对误差 {packed["gradient_relative_l2"]:.1%}，试验在数值检查处终止。'
                 f'<a href="{EVIDENCE}/expert-transition-pack-dsw.json">单卡回放数值检查</a></p>')
    visual = load("vision-frame-batch-cache-dsw")
    if visual:
        note += (f'<p>单卡合成输入中，复用 22 张历史画面中的 16 张，把视觉编码从 '
                 f'{visual["original_seconds_median"]:.3f} 秒降到 {visual["cached_vision_seconds_median"]:.3f} 秒。'
                 f'视觉投影逐值相同，真实闭环的收益另按上表验收。'
                 f'<a href="{EVIDENCE}/vision-frame-batch-cache-dsw.json">视觉投影核对</a></p>')
    graph = load("upstream-decode-graph-dsw")
    if graph:
        note += (f'<p>官方图解码在 DSW 合成的 22 图输入上把 VLM 生成中位从 '
                 f'{graph["eager_seconds_median"]:.3f} 秒降至 {graph["graph_seconds_median"]:.3f} 秒。'
                 f'三组固定种子的生成 token 全部一致，KV 和连续动作存在小幅数值差。'
                 f'<a href="{EVIDENCE}/upstream-decode-graph-dsw.json">图解码数值对照</a></p>')
    fast_vision = load("local32-bottleneck-vision-fast-profile")
    native_vision = load("local32-bottleneck-numa-v2-profile")
    if fast_vision and native_vision:
        a = native_vision["nodes"][0]["median_seconds_per_driver_decision"]
        b = fast_vision["nodes"][0]["median_seconds_per_driver_decision"]
        note += (f'<p>快速全像素校验使真实驾驶请求的视觉编码中位由 {a["vision_features_s"]:.2f} 秒降到 '
                 f'{b["vision_features_s"]:.2f} 秒。初始权重、起点及种子相同的 64 趟回放，奖励逐条相同。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-vision-fast-profile.json">真实视觉计时</a> · '
                 f'<a href="{EVIDENCE}/vision-fast-warm-reward-check.json">固定策略奖励核对</a></p>')
    graph_run = load("local32-bottleneck-decode-graph-profile")
    if graph_run and native_vision:
        a = native_vision["nodes"][0]["median_seconds_per_driver_decision"]
        b = graph_run["nodes"][0]["median_seconds_per_driver_decision"]
        g = graph_run["nodes"][0]["driver_graph_decode"]
        note += (f'<p>真实闭环中 {g["graph_decisions"]}/{g["total_decisions"]} 次有效决策用了图解码，VLM 生成'
                 f'中位由 {a["vlm_generation_s"]:.2f} 秒降至 {b["vlm_generation_s"]:.2f} 秒，'
                 f'动作专家含回放复制的中位由 {a["expert_and_replay_copy_s"]:.2f} 秒增至 '
                 f'{b["expert_and_replay_copy_s"]:.2f} 秒。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-decode-graph-profile.json">真实调用路径</a> · '
                 f'<a href="{EVIDENCE}/decode-graph-warm-reward-check.json">固定策略奖励核对</a></p>')
    compiled = load("local32-bottleneck-decode-compiled-profile")
    if compiled:
        node = compiled["nodes"][0]
        note += (f'<p>编译图解码、视觉复用及异步回放复制合用时，VLM 生成中位为 '
                 f'{node["median_seconds_per_driver_decision"]["vlm_generation_s"]:.2f} 秒。'
                 f'最后一个组合参与更新后，距离这次试跑结束仍有 {node["settling_after_last_group_s"]:.1f} 秒。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-decode-compiled-profile.json">驾驶和提交时刻</a></p>')
    prefix_graph = load('local32-bottleneck-prefix-graph-profile')
    if prefix_graph:
        node = prefix_graph['nodes'][0]
        calls = node['driver_graph_decode']
        first = node['median_seconds_per_first_decision']['vlm_generation_s']
        rpc = node.get('median_rollout_rpc_profile', {})
        drive = rpc.get('alpasim_rpc_duration_seconds_sum/driver/drive')
        control = rpc.get('alpasim_rpc_duration_seconds_sum/controller/run_controller_and_vehicle')
        render = rpc.get('alpasim_rpc_duration_seconds_sum/sensorsim/batch_render_rgb')
        note += (f'<p>复用首步前置状态后继续用图解码，{calls["graph_decisions"]}/{calls["total_decisions"]} 次 '
                 f'有效决策走图解码。首步 VLM 生成中位为 {first:.2f} 秒。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-prefix-graph-profile.json">驾驶记录</a></p>')
        if all(value is not None for value in (drive, control, render)):
            note += (f'<p>从 AlpaSim 工作者记录的逐趟时间看，驾驶请求累计中位 {drive:.2f} 秒，'
                     f'车辆控制 {control:.2f} 秒，渲染请求 {render:.2f} 秒。并发调用的累计值可彼此重叠。'
                     f'<a href="{EVIDENCE}/local32-bottleneck-prefix-graph-profile.json">仿真服务计时</a></p>')
    frame_cache = load('local32-bottleneck-force-gt-profile')
    reward_check = load('force-gt-warm-reward-check')
    if prefix_graph and frame_cache and reward_check:
        field = 'alpasim_rpc_duration_seconds_count/sensorsim/batch_render_rgb'
        first = prefix_graph['nodes'][0]['median_rollout_rpc_profile'][field]
        fewer = frame_cache['nodes'][0]['median_rollout_rpc_profile'][field]
        note += (f'<p>跟随录制轨迹时可以复用 AlpaSim 保存的相机画面，驾驶模型接手后按实时位置渲染。'
                 f'每趟批量出图请求中位从 {first:.0f} 次降为 {fewer:.0f} 次。'
                 f'初始策略相同的 {reward_check["matched_initial_policy_rollouts"]} 趟回合，奖励最大绝对差 '
                 f'{reward_check["maximum_reward_absolute_difference"]:.2g}。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-force-gt-profile.json">出图请求记录</a> · '
                 f'<a href="{EVIDENCE}/force-gt-warm-reward-check.json">匹配奖励核对</a></p>')
    for name, title in (("cleanup-control", "单线程回收"), ("cleanup-parallel", "四线程回收"),
                        ("replay-memory-v2", "内存回放")):
        data = load(f"local32-bottleneck-{name}-profile")
        if data is None:
            continue
        row = data["nodes"][0]
        note += (f'<p>{title}在最后一个组合提交后，训练空步收尾 '
                 f'{row["trainer_drain_after_last_group_s"]:.2f} 秒，等待剩余回放回收 '
                 f'{row["replay_cleanup_drain_s"]:.2f} 秒。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-{name}-profile.json">实际收尾</a></p>')
    memory = load("local32-bottleneck-replay-memory-v2-profile")
    if memory:
        stores = memory["nodes"][0]["driver_replay_storage"]
        note += (f'<p>每个驾驶进程使用 2 GiB 的回放预算。960 次有效决策中 '
                 f'{stores.get("memory", 0)} 条回放走本机内存，{stores.get("file", 0)} 条走本地文件。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-replay-memory-v2-profile.json">回放存储记录</a></p>')
    mini16 = load("local32-bottleneck-mini16-profile")
    mini8 = load("local32-bottleneck-10d6t-profile")
    if mini16 and mini8:
        wait8 = mini8["median_seconds_per_trainer_rank_step"]["ready_collective_seconds"]
        wait16 = mini16["median_seconds_per_trainer_rank_step"]["ready_collective_seconds"]
        note += (f'<p>每卡每次更新的决策数由 8 增至 16，训练卡等齐数据和其他训练卡的中位时间由 '
                 f'{wait8:.2f} 秒增至 {wait16:.2f} 秒，吞吐下降。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-mini16-profile.json">本地批次等待</a></p>')
    width = load('expert-forward-width-dsw')
    if width and 'relative_gradient_difference' in width['width_16']:
        note += (f'<p>同一批合成回放一次并行 16 条时，单卡峰值分配显存为 '
                 f'{width["width_16"]["peak_allocated_gib"]:.1f} GiB，'
                 f'相对两批 8 条的梯度 L2 差为 {width["width_16"]["relative_gradient_difference"]:.1%}。'
                 '闭环训练沿用一次 8 条决策。'
                 f'<a href="{EVIDENCE}/expert-forward-width-dsw.json">单卡数值复核</a></p>')
    split = load("local32-bottleneck-split4r-cards")
    if split:
        renderers = split["nodes"][0]["renderers"].values()
        util = sum(card["util_pct"] for card in renderers) / len(renderers)
        note += (f'<p>4 渲染＋8 驾驶＋4 训练的热态渲染卡平均算力为 {util:.2f}%。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-split4r-cards.json">分卡逐卡记录</a></p>')
    split2 = load("local32-bottleneck-split2r-cards")
    if split2:
        renderers = split2["nodes"][0]["renderers"].values()
        util = sum(card["util_pct"] for card in renderers) / len(renderers)
        note += (f'<p>改为 2 渲染＋10 驾驶＋4 训练后，渲染卡平均算力增至 {util:.2f}%，同时提高有效吞吐。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-split2r-cards.json">两张渲染卡的记录</a></p>')
    render_split = load("local32-bottleneck-split2r5t-cards")
    pooled_render = load("local32-bottleneck-render-share-cards")
    if render_split and pooled_render:
        by_run = [d["nodes"][0]["renderers"].values() for d in (render_split, pooled_render)]
        peaks = [max(card["peak_gib"] for card in cards) for cards in by_run]
        utils = [sum(card["util_pct"] for card in cards) / len(cards) for cards in by_run]
        note += (f'<p>两个场景共用渲染进程后，进程数由 32 减至 16。渲染卡峰值显存由 '
                 f'{peaks[0]:.2f} 降至 {peaks[1]:.2f} GiB/卡，渲染卡平均算力由 '
                 f'{utils[0]:.2f}% 升至 {utils[1]:.2f}%，整机有效吞吐下降。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-render-share-cards.json">渲染显存和利用率</a></p>')
    parallel_render = load("local32-bottleneck-render-parallel-cards")
    if parallel_render:
        cards = parallel_render["nodes"][0]["renderers"].values()
        peak = max(card["peak_gib"] for card in cards)
        note += (f'<p>给每个共用进程两条渲染线程，并使用四线程回放回收，恢复了两场景的并行出图。'
                 f'渲染卡峰值显存为 {peak:.2f} GiB/卡，固定初始策略的 64 趟奖励最大绝对差约 7.5×10⁻⁷。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-render-parallel-cards.json">渲染卡实测</a> · '
                 f'<a href="{EVIDENCE}/parallel-render-warm-reward-check.json">奖励复核</a></p>')
    single_render = load('local32-bottleneck-split-1r7t-profile')
    dual_render = load('local32-bottleneck-long-split-profile')
    if single_render and dual_render:
        field = 'alpasim_rpc_duration_seconds_sum/sensorsim/batch_render_rgb'
        single = single_render['nodes'][0]['median_rollout_rpc_profile'][field]
        dual = dual_render['nodes'][0]['median_rollout_rpc_profile'][field]
        note += (f'<p>分卡试验把两个渲染卡合到一个，单趟出图调用累计中位由 {dual:.2f} 秒增至 {single:.2f} 秒。'
                 '单渲染卡试验的有效吞吐下降，分卡配方采用两张渲染卡。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-split-1r7t-profile.json">单渲染卡诊断</a> · '
                 f'<a href="{EVIDENCE}/local32-bottleneck-long-split-profile.json">双渲染卡长测</a></p>')
    return ('<details><summary>单节点驾驶与输入诊断</summary><p>一台 16 卡 DLC 使用固定 32 起点，'
            '每起点两趟。完整预热后统计五遍共 160 个有效组。单节点结果用于选下一档三节点试验。</p>'
            '<div class="table"><table><thead><tr>' + heading + '</tr></thead><tbody>' + "".join(rows) +
            '</tbody></table></div>' + note + '</details>')


def sustained_local_diagnostics():
    rows = []
    for variant, title in (("long-memory", "有界内存回放"), ("long-file", "编译解码与本地文件回放"),
                           ("long-decode-memory", "编译解码与有界内存回放"),
                           ("long-affinity", "同批起点在已预热的两个位置间派发"),
                           ("long-fixed-v2", "全程图解码与录制轨迹阶段图像缓存"),
                           ("long-prefer-home", "固定位置优先，完成后接等候的已预热起点"),
                           ("long-split", "分卡 2 渲染＋8 驾驶＋6 训练"),
                           ("long-8d8t-v2", "共卡 8 采样＋8 训练，在途上限 64 组"),
                           ("long-buffer80", "共卡 9 采样＋7 训练，在途上限 80 组"),
                           ("long-8d8t-home", "共卡 8 采样＋8 训练，固定位置优先"),
                           ("long-8d8t-numa", "共卡 8 采样＋8 训练，仿真和驾驶使用就近 CPU"),
                           ("soak-8d8t-fixed", "100 遍复跑，8 采样＋8 训练固定派发"),
                           ("soak-8d8t-home", "100 遍复跑，8 采样＋8 训练收尾接活")):
        run = f"local32-bottleneck-{variant}"
        result = load(run)
        if result is None:
            continue
        perf = result['fully_warmed_performance']
        values = (title, f'{result["measured_groups"]:,}', f'{perf["combinations_per_hour"]:,.0f}',
                  f'{perf["mean_util_pct"]:.2f}%',
                  f'{perf["mean_memory_gib"]:.2f}', f'{perf["peak_memory_gib"]:.2f}',
                  str(result['hot_retry_groups']), f'{result["max_mean_lag"]:.2f}')
        refs = f'<a href="{EVIDENCE}/{run}.json">验收</a>'
        if load(f'{run}-profile'):
            refs += f' · <a href="{EVIDENCE}/{run}-profile.json">持续运行记录</a>'
        rows.append('<tr>' + ''.join(f'<td>{escape(x)}</td>' for x in values) + f'<td>{refs}</td></tr>')
    if not rows:
        return ''
    columns = ('长测配方', '热态有效组', '组合/小时', '平均算力', '平均显存 GiB/卡', '峰值显存 GiB/卡',
               '热态补采组', '最高的更新平均版本差', '记录')
    header = ''.join(f'<th scope="col">{column}</th>' for column in columns)
    note = ''
    file_run = 'local32-bottleneck-long-file'
    memory_run = 'local32-bottleneck-long-decode-memory'
    file_result, memory_result = load(file_run), load(memory_run)
    file_profile, memory_profile = load(f'{file_run}-profile'), load(f'{memory_run}-profile')
    if all((file_result, memory_result, file_profile, memory_profile)):
        gain = (memory_result['fully_warmed_performance']['combinations_per_hour']
                / file_result['fully_warmed_performance']['combinations_per_hour'] - 1)
        file_load = file_profile['median_seconds_per_trainer_rank_step']['replay_load_seconds']
        memory_load = memory_profile['median_seconds_per_trainer_rank_step']['replay_load_seconds']
        note = (f'<p>同一编译解码配方下，有界内存比四线程文件回放多完成 {gain:.2%} 的有效组。'
                f'每训练副本每步处理回放读入的中位时间为内存 {memory_load:.3f} 秒、文件 {file_load:.3f} 秒。'
                f'<a href="{EVIDENCE}/{memory_run}-profile.json">有界内存记录</a> · '
                f'<a href="{EVIDENCE}/{file_run}-profile.json">本地文件记录</a></p>')
    affinity = load('local32-bottleneck-long-affinity-profile')
    if file_profile and affinity:
        file_active = file_profile['nodes'][0]['active_simulation_lane_fraction_by_time_segment'][-1]
        affinity_active = affinity['nodes'][0]['active_simulation_lane_fraction_by_time_segment'][-1]
        note += (f'<p>两个已预热位置共同派发时，最后五分之一时间内的仿真位置活跃占比从 '
                 f'{file_active:.1%} 增至 {affinity_active:.1%}。频繁切换拉长了前面的复跑，'
                 '这档总体吞吐低于固定派发。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-long-affinity-profile.json">派发和收尾记录</a></p>')
    fixed = load('local32-bottleneck-long-fixed-v2')
    if fixed:
        note += (f'<p>固定派发使用首步图解码及录制轨迹帧缓存后，64 组在途上限触发 '
                 f'{fixed["throttle_events"]} 次，累计 {fixed["throttle_seconds"]:.1f} 秒。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-long-fixed-v2.json">在途限制记录</a></p>')
    preferred = load('local32-bottleneck-long-prefer-home')
    if fixed and preferred:
        fixed_rate = fixed['fully_warmed_performance']['combinations_per_hour']
        preferred_rate = preferred['fully_warmed_performance']['combinations_per_hour']
        note += (f'<p>空闲位置只在自己的任务跑完后接熟悉的起点，热态切换 {preferred["hot_clip_switches"]} 次。'
                 f'同一批热态种子下，吞吐比固定派发高 {preferred_rate / fixed_rate - 1:.1%}。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-long-prefer-home-profile.json">固定位置优先记录</a></p>')
    balanced = load('local32-bottleneck-long-8d8t-v2')
    if fixed and balanced:
        fixed_rate = fixed['fully_warmed_performance']['combinations_per_hour']
        balanced_rate = balanced['fully_warmed_performance']['combinations_per_hour']
        note += (f'<p>固定派发把一张采样卡调给训练后，吞吐提高 {balanced_rate / fixed_rate - 1:.1%}，'
                 f'在途限流共 {balanced["throttle_seconds"]:.1f} 秒。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-long-8d8t-v2.json">8 采样＋8 训练验收</a></p>')
    soak_fixed = load('local32-bottleneck-soak-8d8t-fixed')
    soak_home = load('local32-bottleneck-soak-8d8t-home')
    if soak_fixed and soak_home:
        default = soak_fixed['fully_warmed_performance']
        fastest = soak_home['fully_warmed_performance']
        gain = fastest['combinations_per_hour'] / default['combinations_per_hour'] - 1
        memory = fastest['peak_memory_gib'] - default['peak_memory_gib']
        note += (f'<p>100 遍复跑时，收尾接活比固定派发快 {gain:.1%}，峰值显存高 {memory:.2f} GiB/卡。'
                 f'两档各完成 {soak_fixed["measured_groups"]:,} 个有效组。日常配方选 8 采样＋8 训练的固定派发。'
                 f'<a href="{EVIDENCE}/local32-bottleneck-soak-8d8t-fixed-profile.json">固定派发</a> · '
                 f'<a href="{EVIDENCE}/local32-bottleneck-soak-8d8t-home-profile.json">收尾接活</a></p>')
    bundle = load('local32-staged-runtime-smoke')
    if bundle:
        note += (f'<p>打包后的运行入口通过 16 卡冒烟，完整预热后又完成 {bundle["measured_groups"]} 个有效组。'
                 f'<a href="{EVIDENCE}/local32-staged-runtime-smoke.json">发布包闭环验收</a></p>')
    return ('<details><summary>单节点固定起点长测</summary><p>固定 32 个起点，每个起点两趟。'
            '完整预热后，30 遍统计 960 组，100 遍统计 3,200 组。计时包含最后一组成功更新后的回放回收。'
            '各段的有效组提交数量、实测 RPC 计时及存储路径见持续运行记录。'
            '共享派发预热两遍，各档热态种子相同。RPC 样本数为零的档位只使用其吞吐、显存和训练计时。</p>'
            '<div class="table"><table><thead><tr>' + header + '</tr></thead><tbody>' + ''.join(rows) +
            '</tbody></table></div>' + note + '</details>')


def rollout_card_diagnostics():
    runs = {"batch96-split-tuned-v2": "异步分卡，每驾驶卡 4 组",
            "batch96-shared-tuned": "异步共卡，每采样卡 4 组",
            "batch96-shared-k4": "异步共卡，8 采样＋8 训练",
            "batch96-shared-9d7t": "异步共卡，9 采样＋7 训练",
            "batch96-shared-native-pipeline": "异步共卡，回放流水线与训练合批",
            "batch96-shared-k4-pipeline": "异步共卡，8＋8 与回放流水线",
            "batch96-split-queue": "异步分卡，共享派发与预取",
            "batch96-shared-queue": "异步共卡，共享派发与预取",
            "batch96-split-k4": "异步分卡，原 Driver 每卡 4 组",
            "batch96-split-affinity": "异步分卡，共享派发与渲染缓存约束",
            "batch96-split-2r": "异步分卡，2 渲染＋10 驾驶＋4 训练",
            "batch72-split-fixed": "异步分卡，固定 72 个起点",
            "batch96-sync-pipeline": "同步，回放写入与训练合批",
            "batch96-sync-width1": "同步，回放写入与逐条训练",
            "batch96-sync-prefix": "同步，首个驾驶请求的 VLM 前置复用"}
    roles = {"renderers": "渲染", "drivers": "驾驶或采样", "trainers": "训练",
             "sampling": "采样", "scoring_tail": "评分收尾", "update_and_publish": "更新与发权重"}
    rows = []
    for run, label in runs.items():
        profile = load(f"{run}-cards")
        if not profile:
            continue
        for role, name in roles.items():
            cards = [device for rank in profile["nodes"] for device in rank.get(role, {}).values()]
            if not cards:
                continue
            values = [device["util_pct"] for device in cards]
            coverage = min(device["coverage"] for device in cards)
            rows.append(f"<tr><td>{escape(label)}</td><td>{name}</td><td>{len(cards)}</td>"
                        f"<td>{sum(values)/len(values):.1f}%</td><td>{min(values):.1f}%–{max(values):.1f}%</td>"
                        f"<td>{coverage:.0%}</td><td><a href='{EVIDENCE}/{run}-cards.json'>逐卡读数</a></td></tr>")
    if not rows:
        return ""
    names = ("配方", "角色或阶段", "卡数", "平均算力", "各卡范围", "最低采样覆盖", "记录")
    heading = "".join(f"<th scope='col'>{name}</th>" for name in names)
    compare = [load(f"batch96-shared-{variant}") for variant in ("reference", "tuned")]
    note = ""
    if all(compare):
        first, second = (row["fully_warmed_performance"] for row in compare)
        first_busy, second_busy = (rate["mean_util_pct"] * row["devices"] * 36 / rate["combinations_per_hour"]
                                   for rate, row in zip((first, second), compare, strict=True))
        note = (f'<p>共卡双 Driver 把平均算力使用率从 {first["mean_util_pct"]:.2f}% 提到 '
                f'{second["mean_util_pct"]:.2f}%，每完成一个有效组的忙碌卡秒从 {first_busy:.2f} 增至 '
                f'{second_busy:.2f}。选型用每小时成功用于训练的组合数。</p>')
    return ("<details><summary>热态算力诊断</summary>" + note +
            "<div class='table'><table><thead><tr>" + heading +
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></details>")


def replay_checks():
    path = "sync-expert-gradient-check"
    gradient = load(path)
    if not gradient:
        return ""
    return ("<details><summary>回放流水线和冻结 VLM 复用</summary>"
            "<p>驾驶线程返回轨迹，节点本地写入线程保存该次决策的回放。会话关闭等待所有写入成功，"
            "评分和训练继续读取完整回放。动作专家训练把决策合批，保留原损失归一化。"
            f"单卡两条真实回放对照中，逐条与合批的最大对数概率差为 {gradient['max_logprob_abs']:.4g}，"
            f"BF16 梯度相对 L2 差为 {gradient['gradient_relative_l2']:.2%}。"
            f'<a href="{EVIDENCE}/{path}.json">逐条与合批复核</a></p>'
            "<p>首个驾驶请求的图像、文字、历史轨迹所形成的模型输入完全一致时复用冻结 VLM 的前置状态。"
            "CoT、动作专家采样和回放仍各自计算。"
            f'<a href="{EVIDENCE}/sync-native-prefix-dsw/result.json">单卡闭环复核</a></p></details>')


def smaller_fixed_cohort():
    run = "batch72-split-fixed"
    result = load(run)
    co = load("batch96-shared-k4")
    split = load("batch96-split-reference")
    context = ""
    if co and split and "hot_clip_switches" in co and "hot_clip_switches" in split:
        context = (f'<p>96 组共卡的 8＋8 配方让每个采样位置固定接一个起点，热态场景切换 '
                   f'{co["hot_clip_switches"]} 次。96 组分卡的原配方有 72 个采样位置，'
                   f'热态场景切换 {split["hot_clip_switches"]} 次。</p>')
    if not result:
        return context
    rates = result["fully_warmed_performance"]
    return (context + f'<p>异步分卡的 72 组试跑每台固定 24 个起点。热态复跑 144 组，'
            f'实测 {rates["combinations_per_hour"]:,.0f} 组合/小时，平均算力 {rates["mean_util_pct"]:.2f}%，'
            f'平均显存 {rates["mean_memory_gib"]:.2f} GiB/卡，峰值 {rates["peak_memory_gib"]:.2f} GiB/卡。'
            f'实测起点切换 {result["hot_start_switches"]} 次。清单和 96 组试验分别列报。'
            f'<a href="{EVIDENCE}/{run}.json">72 组验收</a></p>')


def main():
    expert = render_table("expert")
    vlm = render_table("vlm")
    evidence = "".join(status(run, label) for run, label in [
        ("async48-expert-smoke-v3", "三节点动作专家闭环"),
        ("async48-expert-stream-b2-smoke", "动作专家合批与逐卡就绪"),
        ("async48-vlm-stream-smoke", "三节点 VLM 闭环"),
        ("async48-15-nurec", "原始 1.5-10B 与 NuRec"),
        ("async48-edge-l3", "原始 Edge 与 L3 六相机"),
    ])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AlpaGym 异步 GRPO 验收</title>
<style>
:root{{color-scheme:light;--ink:#152734;--accent:#125e53;--line:#d7e0df;--soft:#eef5f3}}
*{{box-sizing:border-box}}body{{margin:0;background:#fafcfb;color:var(--ink);font:16px/1.65 system-ui,sans-serif}}
.frame{{max-width:1320px;margin:auto;display:grid;grid-template-columns:176px minmax(0,1fr);gap:36px;padding:48px 26px}}
nav{{position:sticky;top:32px;align-self:start;border-left:2px solid var(--line);padding:0 0 0 17px}}
nav a{{display:block;margin:10px 0}}h1,h2{{line-height:1.25}}h1{{font-size:clamp(32px,4vw,53px);margin:0 0 12px}}
h2{{font-size:24px;margin-top:42px}}a{{color:var(--accent)}}section{{scroll-margin-top:24px}}
.table{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}}
.leaders{{background:var(--soft);border-left:4px solid var(--accent);padding:5px 16px;margin:18px 0}}
.leaders p{{margin:8px 0}}.leaders:empty{{display:none}}
th,td{{padding:10px 8px;border-bottom:1px solid var(--line);text-align:center}}
th{{background:var(--soft);color:#224b44}}th:nth-child(-n+2),td:nth-child(-n+2){{text-align:left}}
tbody tr:hover{{background:var(--soft)}}details{{border-top:1px solid var(--line);padding:12px 0}}summary{{cursor:pointer}}
@media(max-width:760px){{.frame{{display:block;padding:24px 16px}}nav{{position:static;margin-bottom:24px}}nav a{{display:inline-block;margin:4px 14px 4px 0}}}}
</style></head><body><div class="frame">
<nav aria-label="目录"><a href="#rollout">采样优化</a><a href="#expert">动作专家</a><a href="#vlm">VLM</a><a href="#accept">接入验收</a><a href="#method">测量口径</a></nav>
<main><header><h1>AlpaGym 异步 GRPO 验收</h1>
<p>三台 DLC 共 48 张 PPU。每个场景起点开两趟。每台就地采样、评分和训练，节点之间同步梯度。</p></header>
<section id="rollout"><h2>固定起点上的采样优化</h2>
{sustained_leaders()}
<p>固定同一份 96 起点清单，每个起点两趟。统计完整预热后的两遍复跑，共 192 组。共享派发把任务交给已跑过该起点的采样位置，预热两遍以增加可用位置。推理合批记录实际前向批大小，预取命中表示开车时用到了提前准备的请求。</p>
{rollout_recommendations()}{utilization_conclusion()}{rollout_stage()}{smaller_fixed_cohort()}{rollout_tradeoffs()}{rollout_card_diagnostics()}{replay_checks()}{bottleneck_stage()}{local_driver_diagnostics()}{sustained_local_diagnostics()}</section>
<section id="expert"><h2>2 Edge 动作专家</h2>{leaders('expert')}{expert}{expert_diagnostics()}</section>
<section id="vlm"><h2>2 Edge VLM</h2>{leaders('vlm')}{vlm}</section>
<section id="accept"><h2>短闭环与模型、渲染器接入</h2><ul>{evidence}</ul>
<p>本轮用三个独立 DLC 任务完成跨机实跑。统一任务入口已核对平台环境变量和卡数覆盖。四节点实跑待获得第四台可用 DLC。</p>
<p>团队版 <code>20261210-sustained-grpo</code> 的打包入口已通过 16 卡短闭环。北京时间 12 月 10 日 08:30 收尾时，三个候补作业仍在排队。最后一台原实验节点排空后到期停止，公共池登记已退役。<a href="{EVIDENCE}/deadline-dlc-status.json">截止时云端状态</a> · <a href="{EVIDENCE}/dlc-release.json">节点释放回执</a></p>
<p><a href="/mnt/data/alpasim/0.197.0-ppu22/alpagym/async-grpo/README.md">团队异步启动说明</a> · <a href="{EVIDENCE}/team-publication/releases/20261210-sustained-grpo/ACCEPTANCE.json">发布验收摘要</a></p></section>
<section id="method"><h2>测量口径</h2>
<p>先让固定的 192 个场景起点各开两趟，完成一次全清单预热。计时阶段在原来的节点和采样进程上复跑同样的起点。动作专家计两遍共 384 组，VLM 计一遍 192 组。一个双趟组的所有有效决策参与成功更新后计入吞吐。训练和最后一批收尾计入有效工作用时。</p>
<details><summary>早期配比筛选记录</summary>
<p>早期窗口只跳过前 96 个起点，仍包含第一次跑其余起点的开销。下表保留当时的窗口口径。</p>
<h3>2 Edge 动作专家</h3>{render_table('expert', fully_warmed=False)}
<h3>2 Edge VLM</h3>{render_table('vlm', fully_warmed=False)}</details>
<details><summary>代码、实验和启动方式</summary><p>
<a href="../../../{PACKAGE.name}/PLAN.md">任务计划</a> ·
<a href="../../../{PACKAGE.name}/README.md">启动说明</a> ·
<a href="../../../{PACKAGE.name}/scenes-batch-96.json">96 起点清单</a> ·
<a href="../../../{PACKAGE.name}/scenes-batch-72.json">72 起点清单</a> ·
<a href="{EVIDENCE}/nodes.json">节点清单</a> ·
<a href="{EVIDENCE}/sync-release.sha256">同步基线源版本</a></p></details>
</section></main></div></body></html>
""", encoding="utf-8")


if __name__ == "__main__":
    main()
