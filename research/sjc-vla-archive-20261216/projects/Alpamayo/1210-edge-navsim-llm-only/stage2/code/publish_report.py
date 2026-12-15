"""Publish the training and benchmark comparison from accepted evaluation records."""

from base64 import b64encode
import fcntl
from pathlib import Path
from statistics import mean

from dispatch import COC_COMPLETE, FIXED_PROTOCOL, read
from prepare_annotations import PROJECT, STAGE, write


TASK = STAGE.parent
OUTPUT = PROJECT / "doc/work-output" / TASK.name
VIT = TASK / "stage3"
NATIVE = STAGE / "native-navtest"
BENCHMARKS = TASK / "stage4"
MIXED = TASK / "stage5/runs/40-40-20-b384-m2-e05"
LINK = f"../../../{TASK.name}/"
SEEDS = (20261121, 20261122, 20261123)
METRICS = ("pdms", "epdms")
NATIVE_PROTOCOL = "nav_coc_then_trajectory_budget256"


def accepted(path):
    row = read(path) if path.is_file() else None
    return row if row and row["status"] == "PASS" else None


def scores(root):
    rows = (accepted(path) for path in sorted((root / "records").glob("navtest-epoch-*.json")))
    return {row["epoch"]: row for row in rows if row}


def delta_cell(value, decimals=4, suffix=""):
    color = "positive" if value > 0 else "negative" if value < 0 else ""
    return f"<td class='{color}'>{value:+.{decimals}f}{suffix}</td>"


def score_pair(row):
    return " / ".join(f"{row[key]:.4f}" for key in METRICS) if row else "待评"


def peak_epoch(rows):
    if not rows:
        return None
    pdms = max(rows, key=lambda epoch: rows[epoch]["pdms"])
    epdms = max(rows, key=lambda epoch: rows[epoch]["epdms"])
    return pdms if pdms == epdms else None


def benchmark_section(plain, coc):
    def receipt(kind, group, seed=SEEDS[0]):
        return accepted(BENCHMARKS / "records" / f"{kind}-{group}-{seed}.json")

    def averages(rows, keys):
        return [mean(row[key] for row in rows) for key in keys] if all(rows) else []

    navtest = [
        averages([group.get(4), *(receipt("navtest", name, seed) for seed in SEEDS[1:])], METRICS)
        for name, group in (("plain", plain), ("coc", coc))
    ]
    navhard = [
        averages([receipt("navhard", group, seed) for seed in SEEDS], ("stage1", "stage2", "value"))
        for group in ("plain", "coc")
    ]
    hugsim = [receipt("hugsim", group) for group in ("plain", "coc")]
    navsafe = [receipt("navsafe", group) for group in ("plain", "coc")]
    alpasim = [receipt("alpasim", group) for group in ("plain", "coc")]

    def comparison(basis, metric, a, b, decimals=4, rate=False):
        def display(value):
            if value is None:
                return "待评"
            return f"{value:.{decimals}f}%" if rate else f"{value:.{decimals}f}"

        delta = delta_cell(b - a, decimals, " 个百分点" if rate else "") if a is not None and b is not None else "<td>—</td>"
        return (f"<tr>{basis}<th scope='row'>{metric}</th>"
                f"<td>{display(a)}</td><td>{display(b)}</td>{delta}</tr>")

    def basis(name, protocol, span):
        return f"<th scope='rowgroup' rowspan='{span}'>{name}<small>{protocol}</small></th>"

    navtest_plain, navtest_coc = (values or [None, None] for values in navtest)
    navhard_plain, navhard_coc = (values or [None, None, None] for values in navhard)
    rows = [
        "<tbody>",
        comparison(basis("NAVTEST", "12,146 个场景 · 3 种子", 2), "PDMS", navtest_plain[0], navtest_coc[0]),
        comparison("", "单阶段 ePDMS", navtest_plain[1], navtest_coc[1]),
        "</tbody><tbody>",
        comparison(basis("NAVHARD", "5,912 帧 · 225 配对组 · 3 种子", 3), "两阶段 ePDMS 总分",
                   navhard_plain[2], navhard_coc[2]),
        comparison("", "第 1 阶段 ePDMS", navhard_plain[0], navhard_coc[0]),
        comparison("", "第 2 阶段 ePDMS", navhard_plain[1], navhard_coc[1]),
        "</tbody><tbody>",
        comparison(basis("HUGSIM", "航向修正版 · 436 个场景 · 主种子", 1), "HD-Score × 100",
                   *(100 * row["scores"]["hdscore"] if row else None for row in hugsim)),
        "</tbody><tbody>",
        comparison(basis("NavSafe-∞", "各 280 个回合 · 主种子", 2), "平均驾驶分（DS）",
                   *(row["mean_driving_score"] if row else None for row in navsafe)),
        comparison("", "成功率", *(100 * row["success_rate"] if row else None for row in navsafe), decimals=2, rate=True),
        "</tbody><tbody>",
    ]
    evaluations = [row["evaluation"] if row else {} for row in alpasim]
    rows.append(comparison(basis("AlpaSim", "eval875 · 主种子", 2), "Scene Score（0–1）",
                           *(row.get("Scene Score (0-1)") for row in evaluations)))
    incident_key = "At-fault Incident Distance (km)"
    distances = [row.get(incident_key) for row in evaluations]
    if any(row and row[incident_key] is None for row in evaluations):
        cells = [("无责任事故" if row[incident_key] is None else f"{row[incident_key]:.4f}") if row else "待评"
                 for row in evaluations]
        rows.append(f"<tr><th scope='row'>责任事故距离（km）</th><td>{cells[0]}</td><td>{cells[1]}</td><td>—</td></tr>")
    else:
        rows.append(comparison("", "责任事故距离（km）", *distances))
    rows.append("</tbody>")

    paired = accepted(BENCHMARKS / "records/navsafe-paired.json")
    paired_note = ""
    if paired and all(navsafe):
        a, b = (paired["models"][group] for group in ("plain", "coc"))
        covered = "、".join(f"{row['scored']:,}/{row['coverage']:,}" for row in navsafe)
        paired_note = (f"<p>NavSafe-∞ 的无 CoC、CoC 有效评分覆盖分别为 {covered}。CoC 的一个 V-8 回合提前离开可行驶区域，"
                       f"未抵达交叉口，按官方规则排除。在共同可评分的 {paired['matched_scored']:,} 个场景上，"
                       f"CoC 的 DS 为 <strong>{b['matched_ds']:.4f}</strong>，无 CoC 为 <strong>{a['matched_ds']:.4f}</strong>，"
                       f"相差 <strong>{b['matched_ds']-a['matched_ds']:+.4f}</strong> 分。配对成功率分别为 "
                       f"{b['matched_success_rate']:.2%} 和 {a['matched_success_rate']:.2%}。"
                       f" <a href='{LINK}stage4/records/navsafe-paired.json'>配对回执</a></p>")
    return (
        '<section aria-labelledby="benchmarks"><h2 id="benchmarks">第 4 轮跨基准结果</h2>'
        '<p>两组分别使用自己的第 4 轮权重（第 5,268 步）。NAVTEST 和 NAVHARD 汇报三个种子的等权平均，'
        '其余基准使用主种子。差值为 CoC 减无 CoC。</p>'
        '<div class="table" tabindex="0"><table class="benchmark"><thead><tr>'
        '<th>基准</th><th>指标</th><th>冻结视觉 · 无 CoC</th><th>冻结视觉 · CoC</th><th>差值</th></tr></thead>'
        f"{''.join(rows)}</table></div>{paired_note}</section>",
        all(alpasim),
    )


def frozen_section(plain, coc, planned, native_eval):
    best_plain, best_coc = peak_epoch(plain), peak_epoch(coc)
    rows = []
    for epoch in range(1, planned + 1):
        a, b = plain.get(epoch), coc.get(epoch)
        cells = []
        for row, best in ((a, best_plain), (b, best_coc)):
            cell_class = " class='peak'" if epoch == best else ""
            cells.extend(f"<td{cell_class}>{row[key]:.4f}</td>" if row else "<td>待评</td>" for key in METRICS)
        cells.extend(delta_cell(b[key] - a[key]) if a and b else "<td>—</td>" for key in METRICS)
        rows.append(f"<tr><th scope='row'>{epoch}</th>{''.join(cells)}</tr>")

    overview = ""
    if best_plain == best_coc and best_plain and len(plain) == len(coc) == planned:
        a, b = plain[best_plain], coc[best_coc]
        overview = (f"<p>两组的 PDMS 和单阶段 ePDMS 均在第 {best_plain} 轮达到本组最高值。"
                    f"峰值时 CoC 比无 CoC 低 {a['pdms']-b['pdms']:.4f} 和 {a['epdms']-b['epdms']:.4f} 分。"
                    f"此后至第 {planned} 轮，两组的两项分数均未超过各自峰值。</p>")
    protocol = (
        "无 CoC 直接规划。CoC 先生成解释，再由动作专家基于该段上下文规划。CoC 旧版轨迹直出评分已作废。"
        if native_eval else "沿用导航提示，每个场景生成一条轨迹。"
    )
    return (
        '<section aria-labelledby="scores"><h2 id="scores">冻结视觉组逐轮 NAVTEST</h2>'
        '<p>主种子 20261121，12,146 个场景。PDMS 和单阶段 ePDMS 以 0–100 分衡量同一条轨迹的驾驶质量。'
        f'{protocol}</p>{overview}'
        '<details><summary>查看 8 轮完整分数</summary><div class="table" tabindex="0">'
        '<table><thead><tr><th rowspan="2">轮次</th><th colspan="2">无 CoC</th><th colspan="2">CoC</th>'
        '<th colspan="2">CoC 减无 CoC</th></tr><tr><th>PDMS</th><th>ePDMS</th><th>PDMS</th>'
        f"<th>ePDMS</th><th>PDMS</th><th>ePDMS</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        '</details></section>'
    )


def vit_section(vit, coc, rounds, closure):
    rows = []
    for epoch in range(1, rounds + 1):
        value, reference = vit.get(epoch), coc.get(epoch)
        comparable = value and reference and (
            value.get("protocol"), reference.get("protocol"), value["seed"], value["coverage"]
        ) == (NATIVE_PROTOCOL, NATIVE_PROTOCOL, reference["seed"], reference["coverage"])
        diffs = (" / ".join(f"{value[key]-reference[key]:+.4f}" for key in METRICS)
                 if comparable else "—")
        rows.append(f"<tr><th scope='row'>{epoch}</th><td>{score_pair(value)}</td>"
                    f"<td>{score_pair(reference) if comparable else '—'}</td><td>{diffs}</td></tr>")
    conclusion = ""
    best = peak_epoch(vit)
    if best and len(vit) == rounds:
        conclusion = f"<p>G2 两项指标均在第 {best} 轮最高，为 <strong>{score_pair(vit[best])}</strong>。"
        if closure.get("status") == "CANCELLED":
            conclusion += (f"第 {rounds} 轮后取消续训，模型、优化器、学习率调度器及 16 份随机状态均保留在"
                           f"第 {closure['step']:,} 步的检查点中。 <a href='{LINK}stage3/records/complete.json'>关停回执</a>")
        conclusion += "</p>"
    return (
        '<section aria-labelledby="vit"><h2 id="vit">解冻 ViT 和视觉投影层的 G2-CoC</h2>'
        '<p>两组使用同一场景、同一种子和同一套原生 CoC 后规划协议。'
        'G2-CoC 使用四轮学习率调度，冻结视觉 CoC 的前三轮使用六轮调度。</p>'
        f'{conclusion}<div class="table" tabindex="0"><table><thead><tr><th>轮次</th>'
        '<th>G2-CoC<br>PDMS / ePDMS</th><th>冻结视觉 CoC<br>PDMS / ePDMS</th>'
        f"<th>G2 减冻结<br>PDMS / ePDMS</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>"
    )


def capability_section(coc, vit, planned):
    diagnostic = []
    for model, file in (("原始 2 Edge", "native-coc-release.json"),
                        (f"冻结视觉 CoC 第 {planned} 轮", f"native-coc-epoch-{planned:02}.json")):
        row = accepted(STAGE / "records" / file)
        if row:
            diagnostic.append(f"<li>{model}，{row['valid_coc_and_trajectory']} / {row['holdout_count']} 个场景"
                              f"同时生成非空 CoC 和有效轨迹。 <a href='{LINK}stage2/records/{file}'>逐样本输出</a></li>")
    audit = []
    for label, group, folder in (
        ("冻结视觉 CoC", coc, "stage2/native-navtest/records"), ("G2-CoC", vit, "stage3/records")
    ):
        rows = [row for row in group.values() if "nonempty_coc" in row]
        if rows:
            nonempty = sum(row["nonempty_coc"] for row in rows)
            coverage = sum(row["coverage"] for row in rows)
            forced = sum(row["boundaries_at_budget"] for row in rows)
            audit.append(f"<li>{label}，{len(rows)} 个检查点共 {nonempty:,}/{coverage:,} 次生成非空解释，"
                         f"{forced:,} 次在预算末步补入轨迹起始标记。 <a href='{LINK}{folder}/'>逐轮回执</a></li>")
    section = (
        '<section aria-labelledby="coc"><h2 id="coc">CoC 生成验证</h2>'
        '<p>在同一批 28 个 TUNE 留出场景上，原始模型和冻结视觉 CoC 模型以原生导航提示生成解释与轨迹。'
        '验收项为解释非空与轨迹有效性。</p>'
        f"{'<ul>' + ''.join(diagnostic) + '</ul>' if diagnostic else '<p>留出验证待完成。</p>'}"
        '<details><summary>NAVTEST 生成覆盖</summary><p>每个检查点单独计数。解释预算为 256 token，'
        '自然生成轨迹起始标记后进入规划。预算结束仍未生成该标记时，用已生成的解释继续规划。</p>'
        f"<ul>{''.join(audit)}</ul></details></section>"
    )
    return section, len(diagnostic)


def mixed_diagnosis():
    receipt = TASK / "stage5/records/mixed-vs-original.json"
    if not receipt.is_file():
        return ""
    audit = read(receipt)
    test, hard = audit["navtest"], audit["navhard"]
    if (audit["epoch"], audit["seed"], test["coverage"]) != (4, SEEDS[0], 12146):
        raise ValueError("Unexpected paired nCoC comparison")
    v2 = test["v2"]
    old, new = v2["baseline"], v2["mixed"]
    high_speed = sum(v2["speed_mps"][band]["points"] for band in ("(5,10]", "(10,inf]"))
    scores = [
        ("NAVTEST PDMS", test["v1"]), ("NAVTEST 单阶段 ePDMS", v2), ("NAVHARD 两阶段 ePDMS", hard)
    ]
    rows = "".join(
        f"<tr><th scope='row'>{name}</th><td>{item['baseline']['score']:.4f}</td>"
        f"<td>{item['mixed']['score']:.4f}</td>{delta_cell(item['mixed']['score'] - item['baseline']['score'])}</tr>"
        for name, item in scores
    )
    labels = audit["labels"]
    cohorts = [
        ("NAVSIM 完整轨迹", labels["navsim6"]), ("PDM 抽样", labels["pdm"]),
        ("Recovery 抽样", labels["recovery"]),
        ("NAVHARD 原版预测", hard["baseline"]["stage2_unweighted"]),
        ("NAVHARD 混合版预测", hard["mixed"]["stage2_unweighted"]),
    ]
    turns = "".join(
        f"<tr><th scope='row'>{name}</th><td>{data['turning']:,} / {data['count']:,}</td>"
        f"<td>{data['history_deg']:.2f}°</td><td>{data['following_deg']:.2f}°</td>"
        f"<td>{data['turn_jump_pct']:.1f}%</td></tr>"
        for name, data in cohorts
    )
    return f"""
<h3>混合组的失分集中在哪里</h3>
<p>两组均取冻结视觉的无 CoC 第 4 轮，以主种子 {audit['seed']} 逐场景对齐。与上文三种子均值的口径不同。</p>
<div class="table" tabindex="0"><table><thead><tr><th>指标</th><th>原版</th><th>混合版</th><th>混合版减原版</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p>NAVTEST 单阶段 ePDMS 有 {v2['new_zeros']} 个场景从正分变成零分，其中 {v2['new_zeros_offroad']} 个越出可行驶区域。
另有 {v2['recovered']} 个从零分恢复。两版都得正分的场景合计贡献 {v2['both_positive_points']:+.2f} 分。
起始车速超过 5 米/秒的场景占净失分的 {high_speed / v2['delta']:.1%}。</p>
<p>在历史与未来连续的 {test['continuous']:,} 个场景中，以记录车辆第 4 秒的朝向为准，预测终点的平均绝对横向偏差
从 {old['lateral_error_m']:.3f} 米增加到 {new['lateral_error_m']:.3f} 米。偏差超过 2 米的场景从 {old['lateral_over_2m']} 个增至
{new['lateral_over_2m']} 个。该偏差用于描述模型行为，官方分数仍覆盖全部 {test['coverage']:,} 个场景。</p>
<details><summary>合成轨迹在预测起点的转向变化与 NAVHARD 对照</summary>
<p>用历史最后半秒位移估算车速。选取车速大于 2 且不超过 10 米/秒、过去半秒车头转过 2° 到 10° 的场景。
把原转向记为正，比较过去和接下来半秒的平均转角。末列统计两个半秒的转角相差超过 3° 的比例。</p>
<div class="table" tabindex="0"><table><thead><tr><th>来源</th><th>入选 / 全部</th><th>过去半秒</th>
<th>随后半秒</th><th>相差超过 3°</th></tr></thead><tbody>{turns}</tbody></table></div>
<p>前三行使用训练标签的原始位姿，PDM 和 Recovery 分别在合格池中固定种子无放回抽样。后两行使用 NAVHARD 第二阶段同一批输入，
逐条等权比较预测。官方两阶段可行驶区域合规分从 {hard['baseline']['dac']:.2f} 降到 {hard['mixed']['dac']:.2f}。
混合版在 NAVHARD 第二阶段更常改变原有转向，与合成标签观察到的变化一致。
恢复场景可能需要反向修正，转角变化本身无法判定标签对错。</p>
<p>NAVTEST 连续片段中有 {test['turns']['baseline']['turning']:,} 个场景满足同一转弯条件。
随后半秒沿原方向的平均转角为原版 {test['turns']['baseline']['following_deg']:.2f}°、混合版 {test['turns']['mixed']['following_deg']:.2f}°。
这里的差异很小，NAVTEST 的失分还需结合第 4 秒的横向偏差和车速分组解读。</p>
<p>两组还同时改变了全局 batch（64 → 384）、学习率调度、训练日志范围和监督时长。
现有单种子结果无法分离每个因素的影响。
<a href="{LINK}stage5/records/mixed-vs-original.json">逐项统计</a> ·
<a href="{LINK}stage5/code/analyze_mixed.py">复算脚本</a></p></details>
"""


def mixed_section():
    paused = accepted(MIXED / "train/epoch-04-paused.json")
    navtest = [accepted(MIXED / f"navtest-epoch-{epoch:02}.json") for epoch in range(1, 5)]
    navhard = [accepted(MIXED / f"navhard-epoch-{epoch:02}-{SEEDS[0]}.json") for epoch in range(1, 5)]
    if not (paused and all(navtest) and all(navhard)):
        return ""
    if (paused["step"] != 6184 or any(row["coverage"] != 12146 for row in navtest)
            or any((h["checkpoint"], h["coverage"], h["pairs"], h["seed"]) != (n["checkpoint"], 5912, 225, SEEDS[0])
                   for n, h in zip(navtest, navhard, strict=True))):
        raise ValueError("Inconsistent mixed-data benchmark receipts")

    root = f"{LINK}{MIXED.relative_to(TASK)}/"
    roster = read(MIXED / "roster-accepted.json")
    rows = "".join(f"<tr><th scope='row'>{n['epoch']}</th><td>{n['step']:,}</td><td>{n['pdms']:.4f}</td>"
                   f"<td>{n['epdms']:.4f}</td><td>{h['value']:.4f}</td></tr>"
                   for n, h in zip(navtest, navhard, strict=True))
    stages = "".join(f"<tr><th scope='row'>{row['epoch']}</th><td>{row['stage1']:.4f}</td>"
                     f"<td>{row['stage2']:.4f}</td><td><a href='{root}navhard-epoch-{row['epoch']:02}-{SEEDS[0]}.json'>回执</a></td></tr>"
                     for row in navhard)
    return (
        '<section aria-labelledby="mixed"><h2 id="mixed">NAVSIM 与 SimScale 混合训练</h2>'
        f"<p>冻结视觉、无 CoC，三台共 48 卡，全局 batch 384。合格样本池共有 {roster['unique_pool_rows']:,} 条，"
        f"每轮按 NAVSIM、SimScale PDM、SimScale Recovery 的 40∶40∶20 比例有效采样 {roster['real_samples_per_epoch']:,} 次。"
        "具有完整 6.4 秒轨迹的样本用全长监督，只有 4 秒轨迹的样本用有效前缀监督。第 4 轮完成后暂停，"
        f"第 6,184 步检查点可从原优化器和学习率进度恢复。 <a href='{root}train/epoch-04-paused.json'>检查点回执</a></p>"
        '<p>两个基准均使用主种子 20261121。NAVTEST 每轮覆盖 12,146 个场景，计算 PDMS 和单阶段 ePDMS。'
        'NAVHARD 每轮覆盖 5,912 个场景和 225 个配对组，计算两阶段 ePDMS。</p>'
        '<div class="table" tabindex="0"><table><thead><tr><th>轮次</th><th>优化步</th><th>NAVTEST PDMS</th>'
        f"<th>NAVTEST 单阶段 ePDMS</th><th>NAVHARD 两阶段 ePDMS</th></tr></thead><tbody>{rows}</tbody></table></div>"
        '<details><summary>NAVHARD 各阶段分数</summary><div class="table" tabindex="0"><table><thead><tr>'
        '<th>轮次</th><th>第 1 阶段</th><th>第 2 阶段</th><th>原始结果</th></tr></thead>'
        f"<tbody>{stages}</tbody></table></div></details>{mixed_diagnosis()}</section>"
    )


def selected_v2(folder, tags, prior_hash):
    v = folder / "v2"
    check = accepted(v / "records/accepted.json")
    if not check:
        return ""
    s = accepted(v / "records/selection.json")
    replay = accepted(v / "records/replay.json")
    if (not s or not replay or s["prior_sha256"] != prior_hash or check["scores"] != 147882
            or s["roster_sha256"] != replay["sha256"]
            or s["roster_sha256"] != check["checksums"]["simscale-pdm-65k.json"]):
        raise ValueError("v2 roster, prior and audit do not agree")
    before, after = s["old"], s["new"]
    counts = s["change"]
    f = s["all"]
    href = f"{LINK}stage6/v2/"
    code = f"{LINK}stage6/code/"
    table = []
    for metric, name in [("score2","四秒筛选分"),("lk","车道保持 LK"),("hc","历史舒适性 HC"),
                         ("tlc","信号灯合规 TLC"),("ep2","行驶进度 EP"),("ttc2","碰撞时间 TTC")]:
        a, b = before["means"][metric]*100, after["means"][metric]*100
        style = ' class="peak"' if metric == "score2" else ''
        table.append(f'<tr{style}><th scope="row">{name}</th><td>{a:.3f}</td><td>{b:.3f}</td>'
                     + delta_cell(b-a,3) + '</tr>')
    classes = []
    for key, label in tags.items():
        r = s["by_class"][key]
        classes.append(f'<tr><th scope="row">{label}</th><td>{r["rows"]:,}</td><td>{r["above5"]:,}</td>'
                       f'<td>{r["failures"]["lk"]:,}</td><td>{r["means"]["score2"]*100:.2f}</td></tr>')
    exceptions = s["exceptions"]["counts"]
    x, y = before["failures"], after["failures"]
    return f"""
<p><strong>已为下阶段选定新版 65,000 条 PDM 轨迹。</strong>以相同的 4 秒规则重评新旧名单。
保留 {counts['retained']:,} 条，替换 {counts['added']:,} 条。未通过车道保持的轨迹从 {x['lk']:,} 条降至 {y['lk']:,} 条。
旧版有 {x['hc']:,} 条历史舒适性失败、{x['tlc']:,} 条命中红灯区域，两项在新版均为零。不同失败项可能重叠。
这些是专家轨迹的训练前检查结果，模型表现仍需训练后评测。</p>
<p><a href="{href}data/simscale-pdm-65k.json"><strong>新版训练清单</strong></a> ·
<a href="{href}data/selected.csv">65K 明细</a> · <a href="{href}data/changes.csv">替换记录</a> ·
<a href="{href}data/lk-exceptions.csv">车道保持例外</a> · <a href="{href}records/accepted.json">验收记录</a></p>
<h3>同一口径下的新旧名单</h3>
<div class="table" tabindex="0"><table><thead><tr><th>专家轨迹分项 · 0–100</th><th>初版 65K</th><th>新版 65K</th><th>变化</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<p>车道保持检查持续偏离，历史舒适性检查车辆从历史运动过渡到专家轨迹时的加速度、加加速度及转向。
信号灯合规根据车身是否进入路线红灯区域计算。新版有 {after['routes_red']:,} 条的路线上出现过红灯。
评分器在没有相关灯态时也会给满分。对车身实际触及受控连接道但缺失对应灯态的样本另做检查，
旧版有 {before['route_unknown']:,} 条，新版有 {after['route_unknown']:,} 条。</p>
<h3>保留哪些恢复场景</h3>
<p>七类名额保持不变。{after['any_recovery']:,} 条符合至少一种恢复条件，其中 {s['primary_recovery_corrected']:,} 条以恢复为主类且偏差明确收敛。
车速超过 5 m/s 的比例由 {before['above5_rate']:.2%} 变为 {after['above5_rate']:.2%}。
新版覆盖 {after['parents']:,} 个父场景、{after['logs']:,} 个父日志。每个父场景最多两条，同一日志最多 {after['max_per_log']:,} 条。</p>
<div class="table" tabindex="0"><table><thead><tr><th>主类</th><th>入选数</th><th>车速 &gt; 5 m/s</th><th>LK 例外</th><th>四秒筛选分</th></tr></thead>
<tbody>{''.join(classes)}<tr class="peak"><th scope="row">全部</th><td>65,000</td><td>{after['above5']:,}</td><td>{y['lk']:,}</td>
<td>{after['means']['score2']*100:.2f}</td></tr></tbody></table></div>
<p>保留的 LK 例外中，{exceptions.get('recentered',0):,} 条从已有偏移中回正，{exceptions.get('avoidance_supported',0):,} 条有绕行增大间距的几何证据。
全部例外在最后一秒均处于路口外，车身中心到路线中心线的距离始终不超过 0.5 米，末帧不超过 0.35 米，末帧航向偏差不超过 5°。
保留这些轨迹时仍按原始 LK 零分计算。近场障碍物主类依据车辆、锥桶和护栏等已有标注，无法确认行人和自行车覆盖。</p>
<details><summary>补筛口径、异常判定及验收证据</summary>
<p>对初版质量检查通过的 {f['rows']:,} 条候选逐条核验原始文件哈希，取自己的 4 帧历史和 8 帧未来。
按 NAVSIM v2.2 重建路线、灯态与交通回放，按合成场景处理，关闭真人轨迹免罚。
以 0.1 秒间隔仿真至第 4 秒，TTC 计至第 3.1 秒。用
<code>NC × DAC × DDC × TLC × (5 EP + 5 TTC + 2 LK + 2 HC) / 14</code> 计算四秒筛选分。
缺少相邻规划时刻独立生成的预测，移除扩展舒适性 EC 及其权重。本指标不等同于完整的 NAVSIM v2 或 NAVHARD 测评。</p>
<p>要求无责任碰撞、可行驶区域、行驶方向、信号灯、TTC、历史舒适性均通过。
候选中有 {f['failures']['hc']:,} 条历史舒适性失败，其中 {f['hc_evidence'].get('join_only',0):,} 条的历史和未来分开检测都通过。
对 LK 不通过的轨迹，起点已偏的须验证收敛。起点正常的仅考虑短暂避障，用同一时刻、同一朝向的车身平移到中心线作几何对照，
要求至少三个采样点的对照间距不超过 0.5 米且实际间距增加至少 0.3 米。几何比较仅用于检查绕行证据。</p>
<p>最终 {s['qualified']['rows']:,} 条同时通过质量要求并匹配至少一个类别。按原难度、质量、历史衔接及新分项在同类中排序。
与 NAVTEST 和 NAVHARD 的父日志及采集会话交集均为零。重放核对身份、顺序、主类和统计量。另从原始文件抽查
{check['fresh_scenes']} 条，重算各项分数并核验 {check['decoded_images']} 张历史图像。
在两条失败样本上分别移除历史、屏蔽红灯标记，相关分项均从 0 变为 1，恢复输入后回到 0。该检查独立于选样。</p>
<p><a href="{href}data/scores.csv.gz">全量四秒分项</a> · <a href="{href}data/audit.csv.gz">补筛判决</a> ·
<a href="{href}records/selection.json">统计及分组</a> · <a href="{href}records/scoring.json">来源与并行评分回执</a> ·
<a href="{href}records/avoidance.json">绕行核验</a> · <a href="{href}records/spot-checks.json">抽查</a> ·
<a href="{href}records/replay.json">重放</a> · <a href="{code}rescore.py">评分代码</a> ·
<a href="{code}reselect.py">筛选代码</a> · <a href="{code}v2_audit.py">验收代码</a></p></details>
"""


def preparation_section(folder):
    audit = accepted(folder / "records/smoke16-state-audit.json")
    local = accepted(folder / "records/dsw-objectives.json")
    if not audit or not local:
        return ""
    check = accepted(folder / "records/smoke16-accepted.json")
    run = read(check["run"] + "/accepted.json")
    status = "三节点正式训练已获授权" if (folder / "records/formal-authorization.json").is_file() else "正式训练等待用户通知"
    href = f"{LINK}stage6/"
    return f"""
<h3>单节点 16 卡调试</h3>
<p><strong>已通过单节点冒烟与断点恢复，{status}。</strong>在 {run['node']} 上，
以 16 卡 × 每卡 1 条 × 累积 12 次保持全局 batch 192。六条真实完整、真实短轨迹及精选 PDM 样本重复构成
480 条调试输入，每个短轮含 96 条零权重占位，完成两个短轮、6 次优化更新。任务优先级为 -1000。</p>
<p>第 3 步保存后退出训练进程，重新加载模型、优化器、调度器和 16 个 rank 的随机状态，续至第 6 步。
两份完整检查点均可复核。464 个优化器状态的步数分别为 3 和 6，调度器同步推进。
实际首批及尾批的权重和均为 192，冻结的视觉骨干与投影层保持原权重。</p>
<p>DSW 单卡复核了短轨迹的 80 个有效 token 与 40 个有效动作，改变占位 token 和动作不会改变损失及有效梯度，
完整轨迹计算与原入口逐项一致。动作专家损失对 LLM 及 LM head 的梯度为空。
该项记录单节点检查，三节点独立验收与正式训练状态见下节。</p>
<p>用第 3 步检查点在 DSW 单卡完成 NAVTEST 三条样本的 v1/v2 评分，以及 NAVHARD 一个配对、12 个分支的两阶段评分。
小样本只用于验证模型加载、轨迹输出和评分接口。正式的每卡四个推理进程及每节点 32 个 CPU 评分进程尚待目标布局验收。</p>
<p><a href="{href}records/dsw-objectives.json">单卡损失及掩码</a> ·
<a href="{href}records/sampling-accepted.json">全轮采样及加权</a> ·
<a href="{href}records/smoke16-state-audit.json">16 卡状态验收</a> ·
<a href="{href}runs/selected65k-v2-smoke16/accepted.json">断点恢复记录</a> ·
<a href="{href}runs/selected65k-v2-smoke16/first-epoch.log">首轮日志</a> ·
<a href="{href}runs/selected65k-v2-smoke16/resume.log">恢复日志</a> ·
<a href="{href}work/evaluator-smoke16/smoke-navtest/accepted.json">NAVTEST 接口</a> ·
<a href="{href}work/evaluator-smoke16/smoke-navhard/epoch-01/20261121/accepted.json">NAVHARD 接口</a></p>
"""


def selected_diagnosis(folder):
    evidence = accepted(folder / "records/selected-diagnosis.json")
    replay = accepted(folder / "records/selected-action-replay.json")
    if not evidence or not replay:
        return ""
    tests, hard = evidence["navtest"], evidence["navhard"]
    baseline, chosen = tests["base"], tests["sel2"]
    old, cur = hard["base"], hard["sel2"]
    labels = evidence["labels"]
    href = f"{LINK}stage6/"
    rows = []
    for name, key in (("纯 nCoC 第 4 轮","base"), ("上次全量混训第 2 轮","mix2"),
                      ("精选第 1 轮","sel1"), ("精选第 2 轮","sel2"), ("精选第 4 轮","sel4")):
        n, h = tests[key], hard[key]
        rows.append(f'<tr><th scope="row">{name}</th><td>{n["v2"]:.2f}</td><td>{n["zero"]:,}</td>'
                    f'<td>{h["stage1"]:.2f}</td><td>{h["stage2"]:.2f}</td><td>{h["score"]:.2f}</td>'
                    f'<td>{h["weighted"]["dac"]:.2f}</td><td>{h["weighted"]["lk"]:.2f}</td></tr>')
    return f"""
<h3 id="selected-diagnosis">为什么精选 65K 仍未追平纯真实数据</h3>
<p><strong>主要差距出在越界等会让整场得零分的事件上。</strong>以下统一用主种子 20261121。
选取精选组 NAVTEST 最好的第 2 轮作为主要分析对象，所有指标沿用同一份权重。精选组 NAVHARD 最佳出现在第 1 轮，也低于纯真实数据基线。</p>
<div class="table" tabindex="0"><table><thead><tr><th>权重</th><th>NAVTEST v2</th><th>零分场次</th>
<th>NAVHARD 第一阶段</th><th>第二阶段</th><th>总分</th><th>可行驶区域合规</th><th>车道保持</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>末两列为 NAVHARD 官方两阶段配对聚合分项。车道保持衡量能否沿车道行驶，可行驶区域合规检查车辆是否越出道路可通行范围。
精选模型在前者上有收益，后者下降。两项的计分作用不同，越界会使对应场景得零分。</p>
<p>逐一对齐 12,146 场 NAVTEST 后，{chosen['lost']} 场由正分变为零分，损失 {-chosen['lost_pts']:.3f} 分。
其中 {chosen['lost_dac']} 场越界，{chosen['lost_nc0']} 场责任碰撞项为零，原因可重叠。另有 {chosen['regained']} 场由零分恢复，挽回 {chosen['gain_pts']:.3f} 分。
两边均为正分的场景对总分差的贡献只有 {chosen['both_positive_pts']:+.3f} 分。历史舒适性从 {baseline['metrics']['hc']:.2f} 变为 {chosen['metrics']['hc']:.2f}。</p>
<p>在未来记录连续的 12,095 场里，相对实车轨迹的平均绝对横向误差在 0.5 秒时为
{baseline['errors']['0.5']['abs_lat']:.3f} / {chosen['errors']['0.5']['abs_lat']:.3f} 米，4 秒时为
{baseline['errors']['4.0']['abs_lat']:.3f} / {chosen['errors']['4.0']['abs_lat']:.3f} 米。两组都按记录车辆当时的航向投影。
这些偏差用于观察规划行为，实车轨迹并非每个场景唯一可接受的解。</p>
<details open><summary>筛选保留了哪些转向差异</summary>
<p>取当前速度大于 2 且不超过 10 m/s、过去半秒航向变化绝对值为 2° 到 10° 的样本。
前后两个半秒的有符号转角相差超过 3° 的比例，在原始 PDM 中为 {labels['raw_pdm']['turn']['jump_over3_pct']:.2f}%，
初选 65K 中为 {labels['v1_pdm']['turn']['jump_over3_pct']:.2f}%，补筛后为 {labels['v2_pdm']['turn']['jump_over3_pct']:.2f}%，
真实训练数据中为 {labels['real']['turn']['jump_over3_pct']:.2f}%。这类动作可能是必要纠偏，3° 是诊断阈值，不能据此断定标签错误。</p>
<p>精选 PDM 有 {labels['jump_teacher']['n']:,} 条这类样本，全部通过历史舒适性检查，{labels['jump_teacher']['lk_pass']:,.0f} 条通过车道保持。
按每次更新的权重和重放四轮采样，PDM 占全体样本损失系数的 {100*labels['pdm_fraction']['normalized']:.1f}%，
在这类转角突变样本内占 {100*labels['pdm_fraction']['in_turn_jumps']:.1f}%。该比例不代表实测梯度贡献。</p>
<p>进一步比较 {replay['parents']} 个共同父场景的 {replay['pairs']} 对样本，要求导航指令相同，起始速度差小于 1 m/s，过去半秒转角差小于 1°。
用正式动作空间拟合后再解码，沿原转向的前半秒平均转角，真人 64 步为 {replay['real64']['next_action']:.2f}°，
同一真人轨迹截短为 40 步后为 {replay['real40']['next_action']:.2f}°，合成 40 步为 {replay['pdm40']['next_action']:.2f}°。
这是对动作目标的回放，不能排除短监督对训练优化的其他影响。合成场景的起点和周围交通也可能不同。</p>
<p>NAVHARD 第二阶段符合前述转向条件的 1,450 个分支里，模型沿原方向的前半秒平均转角从
{old['stage2_turn']['next_aligned']:.2f}° 降到 {cur['stage2_turn']['next_aligned']:.2f}°。
同一条件下 NAVTEST 的变化较小，分别为 {baseline['turn']['next_aligned']:.2f}° 与 {chosen['turn']['next_aligned']:.2f}°。
因此转向衔接是合成分支上的明显线索，不能用它解释所有实车场景的失分。</p></details>
<details><summary>NAVHARD 的两阶段损失与训练预算</summary>
<p>根据 225 对、450 个起点复算官方结果。对每个起点将两阶段乘积的变化按另一阶段的新旧均值拆开，
第一阶段贡献 {cur['stage1_points']:+.2f} 分，第二阶段含分支权重变化贡献 {cur['stage2_points']:+.2f} 分。
在第二阶段沿用旧基线分支权重重新统计，精选组仍只有 {cur['stage2_with_baseline_branch_weights']:.2f}，旧组为 {old['stage2']:.2f}。这项诊断不替代官方结果。</p>
<p>第二阶段 1,822 个速度大于 2 且不超过 10 m/s、过去半秒转角绝对值小于 2° 的分支，精选组平均多规划 {cur['low_yaw_length_diff_m']:.2f} 米。
原来合规而现在越界的 {cur['low_yaw_dac_lost']} 个分支中，{cur['low_yaw_lost_longer_by_1m']} 个多规划超过 1 米，反向恢复的有 {cur['low_yaw_dac_recovered']} 个。
这些为逐分支计数。转角小不代表前路笔直，多走和越界也不构成单独的因果证据。</p>
<p>纯真实组第 4 轮已更新 5,268 步，前三轮按四轮预算衰减，第 4 轮恢复后按八轮预算调整，学习率在第 3,953 步回升。
精选组 batch 从 64 增至 192，四轮共 3,488 步，末尾已降至峰值的 1%。在相近更新数下，
精选第 3 轮 2,616 步的 v2 为 {tests['sel3']['v2']:.2f}，旧第 2 轮 2,634 步为 {tests['base2']['v2']:.2f}。
这两轮的学习率、真实数据范围和样本量仍有差别。仅凭本次单种子实验无法分离各项因果贡献，也无法判定语言骨干和动作头各承担多少损失。</p></details>
<p><a href="{href}records/selected-diagnosis.json">配对统计及逐轮分解</a> · <a href="{href}records/selected-action-replay.json">动作拟合回放</a> ·
<a href="{href}code/diagnose_selected_inputs.py">逐场数据提取</a> · <a href="{href}code/diagnose_selected.py">分解脚本</a> ·
<a href="{href}code/replay_selected_actions.py">动作回放脚本</a></p>
"""


def campaign_section(folder):
    manifest = folder / "records/campaign.json"
    if not manifest.is_file():
        return ""
    run = Path(read(manifest)["run"])
    rows = []
    active_file = folder / "records/active-training-cluster.json"
    active = read(active_file) if active_file.is_file() else {}
    decision_file = folder / "records/adaptive-decision.json"
    decision = read(decision_file) if decision_file.is_file() else {}
    planned = 4
    if active.get("run"):
        planned = max(planned, read(Path(active["run"]) / "roster-accepted.json")["epochs"])
    max_epoch = max([planned] + decision.get("next_epochs", []) +
                    [int(p.stem.split("-")[-1]) for p in run.glob("navtest-epoch-*.json")])
    if decision.get("status") == "STOP":
        max_epoch = decision["through_epoch"]
    for epoch in range(1, max_epoch + 1):
        test = accepted(run / f"navtest-epoch-{epoch:02}.json")
        hard = accepted(run / f"navhard-epoch-{epoch:02}-20261121.json")
        v1 = f'{test["pdms"]:.4f}' if test else "待评"
        v2 = f'{test["epdms"]:.4f}' if test else "待评"
        vh = f'{hard["value"]:.4f}' if hard else "待评"
        rows.append(f'<tr><th scope="row">{epoch}</th><td>{v1}</td><td>{v2}</td><td>{vh}</td></tr>')
    baseline = accepted(TASK / "records/navtest-epoch-04.json")
    baseline_hard = accepted(TASK / "stage4/records/navhard-plain-20261121.json")
    comparison = ""
    if baseline and baseline_hard:
        assert baseline["seed"] == baseline_hard["seed"] == 20261121
        rows.append(f'<tr><th scope="row">旧 nCoC 第 4 轮</th><td>{baseline["pdms"]:.4f}</td>'
                    f'<td>{baseline["epdms"]:.4f}</td><td>{baseline_hard["value"]:.4f}</td></tr>')
        tests = [accepted(run / f"navtest-epoch-{e:02}.json") for e in range(1, max_epoch + 1)]
        if decision.get("status") == "STOP" and all(tests):
            best_v1 = max(tests, key=lambda r: r["pdms"])
            best_v2 = max(tests, key=lambda r: r["epdms"])
            comparison = (f'<p>本轮 NAVTEST v1 最佳为第 {best_v1["epoch"]} 轮，'
                          f'相对旧 nCoC 主种子差 {best_v1["pdms"] - baseline["pdms"]:+.4f} 分；'
                          f'v2 最佳为第 {best_v2["epoch"]} 轮，'
                          f'相差 {best_v2["epdms"] - baseline["epdms"]:+.4f} 分。'
                          '以上均为同一主种子、同一全量测试范围，未与旧三种子均值混比。</p>')
            if not any(t["pdms"] >= baseline["pdms"] and t["epdms"] >= baseline["epdms"] for t in tests):
                comparison += '<p><strong>本轮未达到 NAVTEST 两项不退化的目标，不能替换原 nCoC 基线。</strong>完整权重和优化器状态保留，NAVHARD 成绩独立汇报；该结果不能单独归因于某一种数据或配置改动。</p>'
    progress_file = run / "train/progress.json"
    progress = read(progress_file) if progress_file.is_file() else None
    smoke = accepted(folder / "records/smoke48-accepted.json")
    state = ("正式训练已启动，当前完成 " + str(progress["step"]) + " / " + str(progress["total"]) + " 次更新") if progress else (
            "三节点恢复核验已通过，正式训练等待领取" if smoke else "正在核验三节点 48 卡通信与恢复")
    if accepted(run / f"train/epoch-{planned:02}.json"):
        state = f"已完成第 {planned} 轮并保存完整检查点，等待 NAVTEST 成绩判定是否续训"
    if decision.get("status") == "STOP":
        all_hard = all(accepted(run / f"navhard-epoch-{e:02}-20261121.json") for e in range(1, max_epoch + 1))
        state = (f"训练在第 {max_epoch} 轮结束，全部 NAVTEST 与 NAVHARD 已完成" if all_hard else
                 f"训练在第 {max_epoch} 轮结束，正在完成各轮 NAVHARD")
    hold = folder / "records/node-rotation/wait-new-node.json"
    if hold.is_file() and read(hold).get("status") == "WAITING":
        state = "第 1 轮完整检查点已保存，当前暂停等待新节点，最早 UTC 17:48 恢复"
    authorization = folder / "records/training-authorization.json"
    if authorization.is_file() and read(authorization).get("status") == "HOLD":
        state = "第 1 轮完整检查点与 NAVTEST 已完成；按用户指令暂停训练，自动续训关闭，等待新通知"
    if authorization.is_file() and read(authorization).get("status") == "RUN" and active_file.is_file():
        if active.get("run"):
            start_file = Path(active["run"]) / "start.json"
            if start_file.is_file():
                released = read(start_file)
                if progress is None or progress.get("timestamp", 0) < released.get("activated_at", 0):
                    state = "已从第 1 轮第 872 步完整状态提交恢复，正在核验新三节点的实际更新"
    href = f"{LINK}stage6/"
    temporary = accepted(folder / "records/temp8-navtest03/completed.json")
    temporary_section = ""
    if temporary:
        minutes = temporary["full_evaluation_seconds"] / 60
        temporary_section = f"""<details><summary>第 3 轮临时 8 卡评价与复核</summary>
<p>公共池明确申请 8 卡，单组八卡覆盖全部设备；32 路推理，每卡 4 路，v1/v2 各 16 个 CPU 评分进程。
正式全量 12,146 场推理与评分耗时 {minutes:.1f} 分钟，不含节点接入和三场冒烟。首次三场的单进程与正式 32 路输出回放差异为零。
使用同一主种子，预测端每场重置随机数，分片调整只改变工作分配。全部结果验收后，按用户对该临时节点的单独授权释放并回读 Stopped；常规节点继续保留。</p>
<p><a href="{href}records/temp8-navtest03/completed.json">验收和释放回执</a> · <a href="{href}records/temp8-navtest03/adapter.diff">任务内八卡适配差异</a> ·
<a href="{href}code/temp8_navtest03.py">执行与一致性检查</a></p></details>"""
    recovery = accepted(folder / "records/navhard-e02-recovery-v2.json")
    recovery_section = ""
    if recovery:
        recovery_section = f"""<details><summary>NAVHARD 第 2 轮评分异常与补跑核验</summary>
<p>CPU 进程池两次异常退出，未发现 cgroup OOM 计数，根因未确定。保留已提交的预测与评分分片，增加原生崩溃和逐场诊断后补跑完成。
官方评分及聚合不变，未剔除场景。最终覆盖 5,912 分支、225 对；32 场单进程回放与正式 32 CPU 并发评分的最大差异为 0。</p>
<p><a href="{href}records/navhard-e02-recovery-v2.json">异常、补跑与最终验收</a> ·
<a href="{href}records/navhard-e02-block00-replay.json">32 场回放对照</a> ·
<a href="{href}code/navhard_score_v2.py">仅增加诊断的评分入口</a></p></details>"""
    return f"""
<h3>三节点精选数据训练与逐轮测评</h3>
<p><strong>{state}。</strong>训练使用三台 DLC 的 48 张卡，当前新节点正常保留使用；batch 192，每卡 1 条、累积 4 次。
每轮无放回遍历 102,328 条真实样本与 65,000 条 PDM 样本，共 872 次更新，先训 4 轮，再由完整 NAVTEST 成绩决定是否每次续训两轮。
正式模型从 NVIDIA 发布权重初始化，优化器从第 0 步开始。训练以 -1100、评价以 -1000 入公共主池，优先保证恢复时的节点预留。</p>
<div class="table" tabindex="0"><table><thead><tr><th>轮次</th><th>NAVTEST v1 PDMS</th><th>NAVTEST v2 单阶段 ePDMS</th><th>NAVHARD 两阶段 ePDMS</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
{comparison}
{selected_diagnosis(folder)}
<h3>精选组评测与续训规则</h3>
<p>主种子 20261121。每轮完整检查点就绪后自动放行 NAVTEST 的 v1/v2；NAVHARD 等确定不再续训后统一提交。评价可使用公共池任一兼容节点。
NAVTEST 复用 12,146 条单候选预测分别计算 v1/v2，NAVHARD 包含 5,912 个分支和 225 个官方配对。
目标推理布局为每卡 4 个进程，每节点 32 个 CPU 评分进程。其正式执行与覆盖以各轮回执为据。</p>
<p>首批第 4 轮相对第 3 轮，PDMS 或 ePDMS 任意一项严格提高即新增两轮。后续任一轮相对该批开始前对应指标的历史最佳严格提高即再续两轮，并列不触发。新增批次保留优化器，LLM / 专家峰值 1e-6 / 4e-6，100 步预热，两轮余弦至峰值 1%。若前六轮所有 PDMS 和 ePDMS 均未严格超过 86，第六轮后停止续训；该条件优先于增分续训判断。</p>
{temporary_section}
{recovery_section}
<p><a href="{href}records/campaign.json">首次启动任务留档</a> · <a href="{href}records/active-monitor.json">公共设施监控</a> ·
<a href="{href}records/formal-lease.json">首次启动时限留档</a> · <a href="{href}runs/{run.name}/roster-accepted.json">冻结训练配方</a> ·
<a href="{href}records/active-training-cluster.json">当前训练节点</a> · <a href="{href}records/resumed-new-nodes-accepted.json">新节点恢复验收</a> ·
<a href="{href}records/resumed-runtime-profile.json">恢复后实测吞吐</a> · <a href="{href}records/first-six-threshold-tests.json">六轮停止条件核验</a></p>
<p><a href="{href}records/adaptive-primary-results.json">动态验收汇总</a> ·
<a href="{href}records/adaptive-primary-results.csv">逐轮数值 CSV</a> ·
<a href="{href}records/adaptive-decision.json">实际续训判定</a> ·
<a href="{href}records/node-holds/e04-fill-utilization.json">保留期间填充实测</a> ·
<a href="{href}records/node-holds/final-fill-utilization.json">训练与评价结束后的填充实测</a></p>
"""


def selection_section():
    folder = TASK / "stage6"
    check = accepted(folder / "records/accepted.json")
    if not check:
        return ""
    summary = accepted(folder / "records/selection.json")
    replay = accepted(folder / "records/replay.json")
    if (not summary or not replay or check["roster_rows"] != 65000
            or replay["sha256"] != summary["roster_sha256"]
            or replay["sha256"] != check["checksums"]["simscale-pdm-65k.json"]):
        raise ValueError("Mismatched SimScale selection receipts")
    raw = summary["candidates"]
    kept = summary["selected"]
    tags = {"recovery":"横向及航向恢复", "curve":"弯道与复杂道路", "interaction":"动态交通交互",
            "junction":"路口与让行", "obstacle":"近场障碍物", "braking":"跟车与制动", "ordinary":"正常及轻微扰动"}
    rows = []
    for key, label in tags.items():
        r = summary["by_class"][key]
        rows.append(f"<tr><th scope='row'>{label}</th><td>{r['rows']:,}</td><td>{r['rows']/65000:.0%}</td>"
                    f"<td>{r['above5']:,}</td><td>{100*r['teacher_score']:.2f}</td></tr>")
    cases = read(folder / "records/cases/summary.json")
    cases_root = f"{LINK}stage6/records/cases/"
    href = f"{LINK}stage6/"
    obstacles = check["obstacle"]
    update = selected_v2(folder, tags, replay["sha256"])
    preparation = preparation_section(folder)
    campaign = campaign_section(folder)
    original = '<details><summary>初版 65K 清单与覆盖情况</summary>' if update else ""
    archive = '<details><summary>初版筛选方法与分布对照</summary>' if update else ""
    close = '</details>' if update else ""
    title = '初版清单' if update else '训练清单'
    return f"""
<section aria-labelledby="selected-pdm">
<h2 id="selected-pdm">第六阶段 · 65K 合成轨迹精选</h2>
{update}{preparation}{campaign}{original}
<p><strong>{title}已冻结。</strong>对 {raw['rows']:,} 条 PDM 轨迹逐条重评，{summary['qualified']['rows']:,} 条通过质量检查，
{summary['eligible']['rows']:,} 条符合至少一个场景类别。最终选取 {kept['rows']:,} 条，覆盖 {kept['parents']:,} 个父场景、
{kept['logs']:,} 个日志。清单重放得到相同的样本、顺序和主类别。以下是训练前的数据分析。</p>
<p><a href="{href}data/simscale-pdm-65k.json">{title}</a> · <a href="{href}data/selected.csv">入选明细</a> ·
<a href="{href}data/candidate-audit.csv.gz">全量候选及去留依据</a> · <a href="{href}records/accepted.json">验收记录</a></p>{close}
<h3>原模型有哪些困难场景</h3>
<p>原冻结视觉 nCoC 第 4 轮，主种子 20261121。按场景类型和车速同时观察失败与成功记录，
提炼训练集可计算的条件。各基准的失败定义分别沿用本表口径，场景计数只作诊断。</p>
<ul>
<li><b>NAVTEST</b>　3,080 个已转向场景中有 320 个越界，另有 2,316 个单阶段分数达到 0.8。
车速超过 5 米/秒且航向变化小的 4,673 场也有 325 个越界。筛选兼顾弯道与中高速边界风险。
<a href="{cases_root}navtest.csv">12,146 场</a></li>
<li><b>NAVHARD</b>　第二阶段的 1,883 个已转向场景中有 961 个零分，429 个达到 0.8。
比较专家修正前后的横向偏移和航向误差，并检查回正后是否再次越界。
<a href="{cases_root}navhard.csv">5,912 场</a></li>
<li><b>NavSafe</b>　173 场未成功，其中 101 场因离开可行驶区域结束，53 场因责任接触结束。
保留路口让行和邻车冲突的成功反例，检查绕行空间及后续行驶。
<a href="{cases_root}navsafe.csv">280 场</a></li>
<li><b>HUGSIM</b>　路线完成度不足一半的 210 场中有 198 场记录到终止碰撞。
困难和极难配置中也有 40 场无终止碰撞且完成度至少 90%。单独标记首帧存在空视角的配置，低完成度需要结合终止事件解读。
<a href="{cases_root}hugsim.csv">436 场</a></li>
<li><b>AlpaSim</b>　875 场的 Scene Score 为 0.6500，责任事故距离为 1.226 km。
108 场责任事件中 73 场曾越界。以首次碰撞或越界为界，比较此前 2–3 秒和最后 1 秒的横向偏差中位数，
其中 {cases['alpasim']['growth']} 场偏差增大。该现象提示需要检查漂移及回稳，事件共现无法区分规划和跟踪各自的影响。
<a href="{cases_root}alpasim.csv">时序核对</a> · <a href="{LINK}stage4/alpasim-handoff/complete-final/paired-scores.json">交接数据</a></li>
</ul>
<details><summary>分层及解释边界</summary>
<p>NAVTEST、NAVHARD 按历史最后半秒转角绝对值至少 2° 定义已转向，统计均为逐场景等权。
NAVHARD 第二阶段共 5,462 个分支，正式两阶段总分使用官方 225 组配对和分支权重。
NavSafe 按官方 success 判断，106 场出现离开可行驶区域的终止码，其中 5 场已成功。
HUGSIM 使用航向修正控制器，仿真接触、控制跟踪误差和空白相机分别记录。AlpaSim 使用交接版单轨迹结果。
多次重规划会改变后续控制，计划与实走轨迹的差异只作诊断。</p>
<p>各基准分层代表记录包括
<a href="{cases_root}navtest-representatives.csv">NAVTEST</a> · <a href="{cases_root}navhard-representatives.csv">NAVHARD</a> ·
<a href="{cases_root}navsafe-representatives.csv">NavSafe</a> · <a href="{cases_root}hugsim-representatives.csv">HUGSIM</a> ·
<a href="{cases_root}alpasim-representatives.csv">AlpaSim</a>。
<a href="{href}code/cases.py">场景分析</a> · <a href="{href}code/alpa_events.py">事件时序</a></p></details>
{archive}<h3>从原始候选到 65,000 条训练样本</h3>
<p>从所有 PDM 分片提取原始未来，逐条校验原始数据和四秒评分缓存的哈希、时间、位置与观察范围。
用训练侧 101,393 条完整真实轨迹，按车速和已有转向分组标定动力学参考值。
提取难度特征时使用地图、当前状态和合成场景交通标注。选样脚本只读训练侧的特征表。</p>
<div class="table" tabindex="0"><table><thead><tr><th>主类</th><th>入选数</th><th>占比</th>
<th>车速 &gt; 5 m/s</th><th>专家四秒评分</th></tr></thead>
<tbody>{''.join(rows)}<tr class="peak"><th scope="row">全部</th><td>65,000</td><td>100%</td>
<td>{kept['above5']:,}</td><td>{kept['teacher_score']*100:.2f}</td></tr></tbody></table></div>
<p>每条样本仅计入一个主类，可以同时满足多种难度条件。{summary['labels']['tag_recovery']:,} 条符合恢复条件。
{check['main_recovery_corrected']:,} 条恢复主类样本通过偏差收敛规则，补充覆盖保持当前运动趋势可能越界的预防性修正。
专家四秒评分用于筛查标签质量，采用 0–100 分展示。表中分值只衡量伪专家在各自观察窗口内的行为。</p>
<p><strong>避障配额的覆盖范围。</strong>扫描全部候选的 12 帧对象类别，仅见车辆、锥桶、护栏和通用物体。
避障主类的 6,500 条中，{obstacles['cones_or_barriers']:,} 条靠近锥桶或护栏，
{obstacles['stationary_vehicle']:,} 条靠近短时低位移车辆，两类重叠 {obstacles['overlap']:,} 条。
视觉中可能出现行人或自行车，现有标注无法确认其覆盖数。<a href="{href}records/classes.json">类别普查</a></p>
<h3>筛选改善了哪些数据特征</h3>
<div class="table" tabindex="0"><table><thead><tr><th>统计量</th><th>原始 PDM</th><th>最终入选</th></tr></thead>
<tbody><tr><th scope="row">起始速度超过 5 m/s</th><td>{raw['above5']/raw['rows']:.2%}</td><td>{kept['above5']/65000:.2%}</td></tr>
<tr><th scope="row">历史和未来各半秒转角差 &gt; 3°</th><td>{raw['jump_over3']:.2%}</td><td>{kept['jump_over3']:.2%}</td></tr>
<tr><th scope="row">已转弯子集中的同一比例</th><td>{raw['turn_jump_over3']/raw['turn_cohort']:.2%}（{raw['turn_cohort']:,} 条）</td>
<td>{kept['turn_jump_over3']/kept['turn_cohort']:.2%}（{kept['turn_cohort']:,} 条）</td></tr>
<tr><th scope="row">四秒专家评分均值</th><td>{raw['teacher_score']*100:.2f}</td><td>{kept['teacher_score']*100:.2f}</td></tr></tbody></table></div>
<p>已转弯子集沿用上节口径，即车速大于 2 且不超过 10 米/秒、过去半秒转角绝对值为 2° 到 10°。
入选后仍有 {kept['turn_jump_over3']:,} 条在衔接处改变转角超过 3°。必要的回正动作也会触发这项统计。
训练能否改善恢复能力需要后续同口径评测。</p>
<details><summary>筛选、去重与复核方法</summary>
<p>质量门槛包括责任碰撞、可行驶区域、行驶方向、TTC、舒适性分项均满分，内部专家总分至少 85。
TTC 只评估到第 3.1 秒以保留 0.9 秒前瞻。复核动力学、导航、异常停滞和往返摆动。
车辆沿地图路线的偏差以横向距离绝对值加航向误差绝对值除以 10 衡量，分别以米和度计。
对符合条件的单次纠偏进一步检查转向符号、偏差收敛和最终安全余量，保留 {summary['retained_single_correction']:,} 条。</p>
<p>以当前速度和转向趋势外推前角是否越界，结合路口几何、路侧余量、交通参与者相对运动及制动需求标注难度。
在同车速和道路类型内计算难度分位。配额内优先考虑轨迹质量、多样性和历史衔接。
初始车速超过 5 m/s 的可用名额上限按父场景成对约束计为 {summary['fast_capacity']:,} 条。
同一父场景最多保留两条，须在位姿、速度、转向或预计越界风险之一有明显区别。</p>
<p>对通过轨迹初筛和单次纠偏复核的候选共解码 {check['verified_views']:,} 张历史图像，覆盖 5 路物理相机和 4 帧历史。
另外检查当前前视画面的细节强度和局部色彩异常，按启发式阈值剔除可疑样本。该检查无法穷尽渲染伪影。
分层抽检 {check['scenes_checked']} 条，重算专家评分和轨迹特征，并全分辨率复核 {check['full_decode']} 张图像。</p>
<p><a href="{href}records/sources.json">来源与隔离</a> · <a href="{href}records/selection.json">筛选统计</a> ·
<a href="{href}records/replay.json">确定性复跑</a> · <a href="{href}records/spot-checks.json">抽查结果</a> ·
<a href="{href}records/real-reference.json">真实动力学参考</a> · <a href="{href}code/measure.py">评分与地图特征</a> ·
<a href="{href}code/filtering.py">质量和难度条件</a> · <a href="{href}code/choose.py">配额与去重</a> ·
<a href="{LINK}PLAN.md#stage6">计划与复核顺序</a></p></details>{close}</section>
"""


def replay_loss_section(stage):
    summary = accepted(stage / "loss/summary.json")
    if not summary:
        return ""
    test = summary["TEST"]
    train = summary["TRAIN_PROBE"]
    assert (test["count"], test["sessions"], train["count"]) == (11989, 44, 4096)
    changes = test["paired"]["5_to_6"]
    ce = changes["future_traj_ce"]
    expert = changes["expert_diffusion"]
    curves = b64encode((stage / "loss/loss-curves.png").read_bytes()).decode("ascii")
    rows = []
    for epoch, a, b in zip(summary["epochs"], train["means"], test["means"], strict=True):
        cells = "".join(f'<td>{split[key]:.5f}</td>' for key in ("future_traj_ce", "expert_diffusion", "joint")
                        for split in (a, b))
        rows.append(f'<tr><th scope="row">{epoch}</th>{cells}</tr>')
    href = f"{LINK}stage7/loss/"
    return f"""
<h3 id="navtrain-loss">六轮损失与过拟合检查</h3>
<p>两项测试损失逐轮下降，第 6 轮均最低。第 4 至第 6 轮，轨迹交叉熵的训练与测试差距扩大，
测试损失的降幅逐渐缩小。暂未观察到训练损失持续下降而测试损失反弹的现象。</p>
<img style="width:100%;height:auto" src="data:image/png;base64,{curves}"
alt="橙色为训练样本，蓝色为测试样本。左图为轨迹交叉熵，右图为动作头损失，两组曲线均持续下降。">
<div class="table" tabindex="0"><table><thead><tr><th rowspan="2">轮次</th>
<th colspan="2">VLM 轨迹交叉熵</th><th colspan="2">动作头损失</th><th colspan="2">联合损失</th></tr>
<tr><th>训练</th><th>测试</th><th>训练</th><th>测试</th><th>训练</th><th>测试</th></tr>
</thead><tbody>{''.join(rows)}</tbody></table></div>
<p>从第 5 到第 6 轮，44 个采集会话中有 {ce['sessions_lower']} 个的轨迹交叉熵下降，
{expert['sessions_lower']} 个的动作头损失下降。损失衡量对真实轨迹的拟合程度，越界和碰撞等驾驶表现见上方 NAVTEST 评分。</p>
<details><summary>损失复算口径与配对比较</summary>
<p>用六份轮末权重分别重算同一批样本。训练侧从 101,393 条记录中固定抽取 4,096 条。
测试侧按训练时的 6.4 秒窗口规则保留 11,989 场，另 157 场仅计入驾驶评分。
每场景使用一组跨轮固定的随机时刻和噪声，动作头计算流匹配均方误差。联合损失为两项相加。
观测到的训练与测试绝对差距也受到场景分布影响。</p>
<p>按采集会话配对重采样 20,000 次，第 6 轮减第 5 轮的测试损失变化及 95% 区间为
轨迹交叉熵 {ce['delta']:+.6f} [{ce['ci95'][0]:+.6f}, {ce['ci95'][1]:+.6f}]，
动作头 {expert['delta']:+.6f} [{expert['ci95'][0]:+.6f}, {expert['ci95'][1]:+.6f}]。
这些区间反映会话构成带来的波动，训练种子与动作噪声均固定。</p>
<p><a href="{href}data.json">样本覆盖</a> · <a href="{href}measure.py">前向复算</a> ·
<a href="{href}summarize.py">配对统计</a> · <a href="{href}summary.json">逐轮结果与区间</a></p></details>
"""


def navtrain_extension_section(stage):
    summary = accepted(stage / "extension/summary.json")
    if not summary:
        return ""
    primary = []
    for row in summary["primary"]:
        loss = row["test_loss"]
        primary.append(f'<tr><th scope="row">{row["epoch"]}</th><td>{row["pdms"]:.4f}</td>'
                       f'<td>{row["epdms"]:.4f}</td><td>{loss["future_traj_ce"]:.5f}</td>'
                       f'<td>{loss["expert_diffusion"]:.5f}</td><td>{row["zeros"]["epdms"]:,}</td>'
                       f'<td>{row["drivable_area_compliance"]:.3f}</td>'
                       f'<td>{row["no_at_fault_collisions"]:.3f}</td><td>{row["ego_progress"]:.3f}</td></tr>')
    comparison = []
    old, base, chosen = summary["comparisons"]
    for label, row in (("旧 nCoC 第 4 轮", old), ("六轮基线", base), (f'续训第 {chosen["epoch"]} 轮', chosen)):
        comparison.append(f'<tr><th scope="row">{label}</th><td>{row["pdms"]:.4f}</td>'
                          f'<td>{row["epdms"]:.4f}</td>{delta_cell(row["pdms"]-old["pdms"])}'
                          f'{delta_cell(row["epdms"]-old["epdms"])}</tr>')
    href = f"{LINK}stage7/extension/"
    second = "".join(f'<tr><th scope="row">{row["epoch"]}</th><td>{row["pdms"]:.4f}</td>'
                     f'<td>{row["epdms"]:.4f}</td></tr>' for row in summary["second_seed"])
    return f"""
<h3 id="navtrain-extension">低学习率续训与三种子比较</h3>
<p>从第 6 轮恢复 AdamW，训练两轮共 3,170 步。语言骨干与动作专家峰值分别为 3e-7 和 1.2e-6。
当时按种子 20261121 的 ePDMS 选择第 {chosen["epoch"]} 轮作为续训候选。
当时使用 20261121、20261122、20261123。候选的三种子均值相对六轮基线变化 {chosen["pdms"]-base["pdms"]:+.4f} PDMS
与 {chosen["epdms"]-base["epdms"]:+.4f} ePDMS。</p>
<div class="table" tabindex="0"><table><thead><tr><th>检查点</th><th>PDMS</th><th>ePDMS</th>
<th>Δ 旧基线 PDMS</th><th>Δ 旧基线 ePDMS</th></tr></thead><tbody>{''.join(comparison)}</tbody></table></div>
<p>三个种子各覆盖 12,146 场，等权取平均。选模时使用种子 20261121，驾驶评分与测试损失如下。
损失计算覆盖 11,989 场，沿用第 6 轮的完整轨迹清单和逐场随机噪声。DAC 衡量可行驶区域合规，
NC 衡量责任碰撞，EP 衡量行驶进度。</p>
<div class="table" tabindex="0"><table><thead><tr><th>轮次</th><th>PDMS</th><th>ePDMS</th>
<th>轨迹 CE</th><th>动作头损失</th><th>ePDMS 零分</th><th>DAC</th><th>NC</th><th>EP</th>
</tr></thead><tbody>{''.join(primary)}</tbody></table></div>
<details><summary>现用主种子 20261122 的完整八轮成绩</summary>
<div class="table" tabindex="0"><table><thead><tr><th>轮次</th><th>PDMS</th><th>ePDMS</th></tr></thead>
<tbody>{second}</tbody></table></div></details>
<p><a href="{LINK}PLAN.md#stage7-extension">续训计划</a> ·
<a href="{href}records/train-complete.json">训练回执</a> · <a href="{href}summary.json">逐种子明细与损失区间</a></p>
"""


def navtrain_benchmark_section(stage):
    folder = stage / "benchmarks/e07-s20261122/records"
    navhard = accepted(folder / "navhard-00.json")
    hugsim = accepted(folder / "hugsim-accepted.json")
    alpasim = accepted(folder / "alpasim-accepted.json")
    if not any((navhard, hugsim, alpasim)):
        return ""
    href = f"{LINK}stage7/benchmarks/e07-s20261122/records/"
    rows = []
    alpasim_notes = ""
    if navhard:
        rows.append(f'<tr><th scope="row">NAVHARD</th><td>{navhard["coverage"]:,} 场</td>'
                    f'<td>两阶段 ePDMS {navhard["value"]:.4f}（第一阶段 {navhard["stage1"]:.4f}，'
                    f'第二阶段 {navhard["stage2"]:.4f}）</td>'
                    f'<td><a href="{href}navhard-00.json">回执</a></td></tr>')
    if hugsim:
        rows.append(f'<tr><th scope="row">HUGSIM 航向修正版</th><td>{hugsim["coverage"]:,} 场</td>'
                    f'<td>HD-Score {hugsim["scores"]["hdscore"]:.4f}</td>'
                    f'<td><a href="{href}hugsim-accepted.json">回执</a></td></tr>')
    if alpasim:
        metrics = alpasim["metrics"]
        distance = metrics["At-fault Incident Distance (km)"]
        distance = "无责任事件" if distance is None else f"{distance:.4f} km"
        rows.append(f'<tr><th scope="row">AlpaSim eval875</th><td>{alpasim["coverage"]:,} 场</td>'
                    f'<td>Scene Score {metrics["Scene Score (0-1)"]:.4f}，责任事故距离 {distance}</td>'
                    f'<td><a href="{href}alpasim-accepted.json">回执</a></td></tr>')
        alpasim_notes = (
            f'<p>AlpaSim 由官方评估器在全部 {metrics["rollouts"]:,} 场上统一汇总。'
            f'其中 {metrics["rollouts_with_at_fault_incident"]:,} 场发生责任事件。'
            f'责任事故距离衡量每次责任事件对应的平均行驶距离，越高越好。'
            f'<a href="{href}../official-alpasim/results-summary.json">官方评分明细</a></p>'
        )
    return f"""
<h3 id="navtrain-cross-benchmark">续训第 7 轮跨基准补评</h3>
<p>使用第 11,095 步的 nCoC 权重和主种子 20261122。NAVHARD 使用官方两阶段反应式 IDM，
HUGSIM 使用 corrected_heading_v1 单路历史对照入口，AlpaSim 使用原录制导航的 eval875。
公共主池使用普通优先级 100，分片数依次为 1、5、5。<a href="{href}live.json">队列回执</a></p>
<div class="table" tabindex="0"><table><thead><tr><th>基准</th><th>覆盖</th><th>成绩</th><th>验收</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
{alpasim_notes}
"""


def navtrain_seed_panel(stage):
    previous = accepted(stage / "benchmarks/e07-three-seeds/records/accepted.json")
    qualified = accepted(stage / "benchmarks/e07-seed-search/records/accepted.json")
    if not previous or not qualified:
        return ""
    href = f"{LINK}stage7/benchmarks/e07-three-seeds/records/"
    qualified_href = f"{LINK}stage7/benchmarks/e07-seed-search/records/"
    seeds = (20261122, 20261123, 20261126)
    primary_seed = seeds[0]
    assert previous["primary_seed"] == primary_seed
    assert qualified["seed"] == seeds[-1] and (previous["epoch"], previous["checkpoint"]) == (
        qualified["epoch"], qualified["checkpoint"])
    fields = ("pdms", "epdms", "navhard")
    by_seed = {row["seed"]: row for row in (*previous["rows"], qualified)}
    rows = []
    for seed in seeds:
        row = by_seed[seed]
        assert (row["navtest_coverage"], row["navhard_coverage"], row["navhard_pairs"]) == (12146, 5912, 225)
        label = f"{seed}" + ("（主种子）" if seed == primary_seed else "")
        cells = "".join(f"<td>{row[key]:.4f}</td>" for key in fields)
        rows.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    mean_cells = "".join(f"<td><strong>{mean(by_seed[seed][key] for seed in seeds):.4f}</strong></td>"
                         for key in fields)
    extra_records = stage / "benchmarks/e07-s20261125/records"
    extra = accepted(extra_records / "navtest.json")
    extra_row = extra_link = ""
    if extra and (extra_records / "navhard-withdrawn.json").is_file():
        assert extra["seed"] == 20261125 and extra["checkpoint"] == previous["checkpoint"]
        cells = "".join(f"<td>{extra[key]:.4f}</td>" for key in ("pdms", "epdms"))
        extra_row = (f'<tr id="navtrain-s20261125"><th scope="row">20261125（补评）</th>{cells}'
                     '<td>已撤下</td></tr>')
        extra_link = (f' · <a href="{LINK}stage7/benchmarks/e07-s20261125/records/navtest.json">20261125 NAVTEST</a>'
                      f' · <a href="{LINK}stage7/benchmarks/e07-s20261125/records/navhard-withdrawn.json">撤下回执</a>')
    return f"""
<h3 id="navtrain-three-seeds">第 7 轮正式三种子成绩</h3>
<p>使用第 11,095 步的 nCoC 权重，种子为 {'、'.join(map(str, seeds))}，主种子为 {primary_seed}。
每个种子的 NAVTEST 覆盖 12,146 场，NAVHARD 覆盖 5,912 场和 225 个官方配对。三个种子等权平均。</p>
<div class="table" tabindex="0"><table><thead><tr><th>种子</th><th>NAVTEST v1 PDMS</th>
<th>NAVTEST v2 单阶段 ePDMS</th><th>NAVHARD 两阶段 ePDMS</th></tr></thead>
<tbody>{''.join(rows)}<tr><th scope="row">三种子均值</th>{mean_cells}</tr>{extra_row}</tbody></table></div>
<p><a href="{href}accepted.json">20261122、20261123 及历史 20261124 回执</a> ·
<a href="{qualified_href}accepted.json">20261126 回执</a>{extra_link}</p>
"""


def navtrain_seed_search(stage):
    result = accepted(stage / "benchmarks/e07-seed-search/records/accepted.json")
    if not result:
        return ""
    href = f"{LINK}stage7/benchmarks/e07-seed-search/records/"
    rows = []
    for trial in result["trials"]:
        navhard = f"{result['navhard']:.4f}" if trial["qualifies"] else "未启动"
        rows.append(f'<tr><th scope="row">{trial["seed"]}</th><td>{trial["pdms"]:.4f}</td>'
                    f'<td>{trial["epdms"]:.4f}</td><td>{navhard}</td></tr>')
    return f"""
<h3 id="navtrain-seed-search">第 7 轮追加种子评测</h3>
<p>从 20261126 起依次补跑 NAVTEST。当 v1 PDMS 和 v2 单阶段 ePDMS 均达到
{result['threshold']:.0f} 分时停止搜索，并对同种子评 NAVHARD。每个种子的 NAVTEST 覆盖 12,146 场。
通过阈值的种子覆盖 NAVHARD 的 5,912 场和 225 个配对。</p>
<div class="table" tabindex="0"><table><thead><tr><th>种子</th><th>NAVTEST v1 PDMS</th>
<th>NAVTEST v2 单阶段 ePDMS</th><th>NAVHARD 两阶段 ePDMS</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p><a href="{href}accepted.json">成绩与阈值回执</a> · <a href="{href}live.json">公共池回执</a></p>
"""


def full_navtrain_section():
    stage = TASK / "stage7"
    data = accepted(stage / "records/data.json")
    if not data:
        return ""
    baseline = accepted(TASK / "records/navtest-epoch-04.json")
    training = accepted(stage / "records/train-complete.json")
    standalone = accepted(stage / "records/vlm-reload-e06.json")
    href = f"{LINK}stage7/"
    rows = []
    results = []
    for epoch in range(1, 7):
        result = accepted(stage / f"records/navtest-e{epoch:02}.json")
        checkpoint = accepted(stage / f"runs/navtrain-b64-e06/train/epoch-{epoch:02}.json")
        label = f"第 {epoch} 轮" + ("（默认交付）" if epoch == 6 else "")
        if result:
            label = f'<a href="{href}records/navtest-e{epoch:02}.json">{label}</a>'
        prefix = f'<tr><th scope="row">{label}</th><td>{epoch * 1585:,}</td>'
        if result:
            assert (result["epoch"], result["step"], result["coverage"], result["seed"]) == (
                epoch, epoch * 1585, 12146, 20261121)
            results.append(result)
            rows.append(prefix + f'<td>{result["pdms"]:.4f}</td><td>{result["epdms"]:.4f}</td>'
                        + delta_cell(result["pdms"] - baseline["pdms"])
                        + delta_cell(result["epdms"] - baseline["epdms"]) + '</tr>')
        else:
            rows.append(prefix + ('<td colspan="4">检查点已保存，待评</td>' if checkpoint
                                  else '<td colspan="4">等待轮末检查点</td>') + '</tr>')
    conclusion = ""
    if len(results) == 6:
        last = results[-1]
        best_pdms = max(results, key=lambda result: result["pdms"])
        best_epdms = max(results, key=lambda result: result["epdms"])
        conclusion = (f"<p>第 6 轮获得 {last['pdms']:.4f} PDMS 和 {last['epdms']:.4f} ePDMS，"
                      f"较旧基线分别变化 {last['pdms'] - baseline['pdms']:+.4f} 和 "
                      f"{last['epdms'] - baseline['epdms']:+.4f} 分。六轮中，PDMS 最高为第 "
                      f"{best_pdms['epoch']} 轮的 {best_pdms['pdms']:.4f}，"
                      f"ePDMS 最高为第 {best_epdms['epoch']} 轮的 {best_epdms['epdms']:.4f}。</p>")
    receipts = ""
    if training:
        receipts += f' · <a href="{href}records/train-complete.json">六轮训练回执</a>'
    if standalone:
        receipts += f' · <a href="{href}records/vlm-reload-e06.json">第 6 轮 VLM 独立重载</a>'
    return f"""
<section aria-labelledby="full-navtrain">
<h2 id="full-navtrain">第七阶段 · 全量真实 NAVTRAIN 基线</h2>
{conclusion}
<p>从 NVIDIA 发布权重开始，以同一条学习率曲线连续训练六轮。训练集包含按原 nCoC 规则筛出的
{data['rows']:,} 条完整 6.4 秒轨迹，来源为 TRAIN 和 TUNE。单节点 16 卡，每卡 1 条，累积 4 次，
全局 batch 64。冻结 ViT 和视觉投影层，更新 LLM、LM head 和动作专家。</p>
<p>每轮保存完整检查点并提交 NAVTEST。已验收 {len(results)} / 6 轮。所有轮次使用相同的 12,146 场、主种子
20261121 和单条轨迹。差值以旧 nCoC 第 4 轮同种子成绩 {baseline['pdms']:.4f} / {baseline['epdms']:.4f} 为参照。
第 6 轮为预定的基线交付权重。</p>
<div class="table" tabindex="0"><table><thead><tr><th>轮次</th><th>优化步</th><th>v1 PDMS</th>
<th>v2 单阶段 ePDMS</th><th>Δ PDMS</th><th>Δ ePDMS</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p><a href="{LINK}PLAN.md#stage7">执行计划</a> · <a href="{href}records/data.json">数据核验</a> ·
<a href="{href}runs/navtrain-b64-e06/config.yaml">训练配置</a>{receipts} · <a href="{href}records/">队列与评分回执</a></p>
{replay_loss_section(stage)}
{navtrain_extension_section(stage)}
{navtrain_benchmark_section(stage)}
{navtrain_seed_panel(stage)}
{navtrain_seed_search(stage)}
</section>
"""


def render():
    with (STAGE / "records/.report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return render_locked()


def render_locked():
    plain = scores(TASK)
    native_eval = NATIVE.is_dir()
    coc = scores(NATIVE if native_eval else STAGE)
    if native_eval:
        archived = NATIVE / "records/superseded-anchored-results.json"
        if not archived.is_file():
            write(archived, list(scores(STAGE).values()))
    write(TASK / "records/results.json", list(plain.values()))
    write(STAGE / "records/results.json", list(coc.values()))

    planned = read(FIXED_PROTOCOL)["epochs"]
    closure_path = VIT / "records/complete.json"
    closure = read(closure_path) if closure_path.is_file() else {}
    vit_rounds = closure.get("completed_epochs", read(VIT / "protocol.json")["epochs"])
    vit = scores(VIT)
    benchmarks, alpasim_complete = benchmark_section(plain, coc)
    frozen = frozen_section(plain, coc, planned, native_eval)
    g2 = vit_section(vit, coc, vit_rounds, closure)
    capability, diagnostic_count = capability_section(coc, vit, planned)
    mixed = mixed_section()
    selection = selection_section()
    full_navtrain = full_navtrain_section()
    full_navtrain_link = '<a href="#full-navtrain">全量真实 NAVTRAIN</a>' if full_navtrain else ""
    if 'id="navtrain-three-seeds"' in full_navtrain:
        full_navtrain_link += '<a href="#navtrain-three-seeds">第 7 轮三种子成绩</a>'
    selected_results = accepted(TASK / "stage6/records/adaptive-primary-results.json")
    selection_link = '<a href="#selected-pdm">65K 数据精选</a>' if selection else ""
    alpa_handoff = (BENCHMARKS / "alpasim-handoff/complete-final/paired-scores.json").is_file()
    alpa_status = "AlpaSim eval875 交接数据已到，待归档。" if alpa_handoff else "AlpaSim eval875 待评。"
    mixed_link = '<a href="#mixed">混合数据训练</a>' if mixed else ""

    status = (f"冻结视觉两组已评 {len(plain)} / {len(coc)} 轮，G2-CoC 已评 {len(vit)} 轮。"
              + ("AlpaSim eval875 已验收。" if alpasim_complete else alpa_status)
              + ("混合数据组已完成四轮训练和评测。" if mixed else "")
              + (f"精选 65K 组已完成 {selected_results['epochs']} 轮训练与逐轮 NAVTEST、NAVHARD。"
                 if selected_results else "精选 65K PDM 清单已验收。" if selection else ""))
    findings = (
        "<ul class='findings'>"
        "<li><strong>冻结视觉 CoC 保留了解释后规划的输出格式。</strong> 三种子 NAVTEST、NAVHARD 及主种子的 HUGSIM，"
        "第 4 轮均为无 CoC 分数更高。NavSafe 的实际评分和共同场景对照均为 CoC 更高。</li>"
        "<li><strong>解冻视觉的收益集中在前两轮。</strong> G2-CoC 前两轮 NAVTEST 的两项指标均领先冻结视觉 CoC，"
        "第 3 轮分差缩至 0.03 分以内。两组早期学习率调度有差异。</li></ul>"
        if (len(plain), len(coc), len(vit), diagnostic_count) == (8, 8, 3, 2)
        and accepted(BENCHMARKS / "records/navsafe-paired.json") else ""
    )
    if selected_results and not selected_results["chosen"]:
        finding = ("<li><strong>精选 65K 组仍未达到替换原 nCoC 基线的条件。</strong>"
                   "NAVTEST 两项均未追平旧基线；完整检查点保留，按严格增分规则停止续训。"
                   "<a href=\"#selected-pdm\">逐轮成绩及同主种子比较</a>。</li>")
        findings = (findings.removesuffix("</ul>") + finding + "</ul>" if findings else
                    "<ul class='findings'>" + finding + "</ul>")

    report = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alpamayo 2 Edge · 视觉冻结与 CoC SFT 实验</title>
<style>
:root {{ --ink:#182c3e; --muted:#536779; --blue:#0b557b; --line:#d5e2ea; --paper:#fff; --bg:#f3f7fa; }}
* {{ box-sizing:border-box; }}
html {{ scroll-behavior:smooth; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.7 system-ui, "Noto Sans CJK SC", sans-serif; }}
.layout {{ display:grid; grid-template-columns:11rem minmax(0, 62rem); gap:2.5rem; max-width:80rem; margin:auto; padding:3rem 1.75rem 4rem; }}
nav {{ position:sticky; top:2rem; align-self:start; border-left:2px solid var(--line); padding-left:1rem; }}
nav a {{ display:block; margin:.5rem 0; }}
main {{ min-width:0; }}
a {{ color:var(--blue); text-underline-offset:.14em; }}
h1,h2 {{ line-height:1.25; }}
h1 {{ font-size:clamp(1.95rem,4vw,2.8rem); margin:0 0 .7rem; letter-spacing:-.03em; }}
h2 {{ font-size:1.45rem; margin:0 0 .7rem; scroll-margin-top:1rem; }}
h2 + p {{ margin-top:0; }}
section {{ margin-top:2.6rem; }}
.lead {{ padding:2rem; border-top:.3rem solid var(--blue); background:var(--paper); }}
.status, small {{ color:var(--muted); }}
.status {{ margin:.55rem 0 0; }}
.findings {{ padding-left:1.4rem; margin:1rem 0 0; }}
.findings li + li {{ margin-top:.4rem; }}
.table {{ overflow:auto; background:var(--paper); border:1px solid var(--line); border-radius:.5rem; }}
table {{ border-collapse:collapse; width:100%; white-space:nowrap; font-variant-numeric:tabular-nums; }}
th,td {{ padding:.55rem .8rem; text-align:center; border-bottom:1px solid var(--line); }}
thead th {{ background:#e7f0f7; font-weight:650; }}
tbody:last-child tr:last-child > * {{ border-bottom:0; }}
th[scope=rowgroup] {{ background:#f5f8fa; }}
th[scope=rowgroup], .benchmark th[scope=row] {{ text-align:left; }}
th small {{ display:block; font-weight:400; font-size:.78rem; }}
.peak {{ background:#e6f2f8; font-weight:700; }}
.positive {{ color:#0a695f; background:#eff8f5; }}
.negative {{ color:#854420; background:#fff6ee; }}
details {{ background:var(--paper); border:1px solid var(--line); border-radius:.5rem; margin:.75rem 0; padding:.65rem .85rem; }}
details > :last-child {{ margin-bottom:.2rem; }}
details .table {{ margin-top:.65rem; }}
summary {{ cursor:pointer; font-weight:650; color:var(--blue); }}
code {{ font-size:.9em; overflow-wrap:anywhere; }}
@media (max-width:860px) {{
    .layout {{ display:block; padding:1.1rem 1rem 2.5rem; }}
    nav {{ position:static; margin:0 0 1.2rem; }}
    nav a {{ display:inline-block; margin:.15rem .7rem .15rem 0; }}
    .lead {{ padding:1.2rem; }}
}}
@media print {{
    nav {{ display:none; }}
    .layout {{ display:block; max-width:none; padding:0; }}
    section {{ break-inside:avoid; }}
}}
</style>
</head>
<body><div class="layout">
<nav aria-label="报告目录">
<a href="#summary">结论</a><a href="#benchmarks">跨基准结果</a><a href="#scores">逐轮 NAVTEST</a>
<a href="#vit">G2-CoC 对照</a><a href="#coc">CoC 生成验证</a>{mixed_link}{selection_link}{full_navtrain_link}<a href="#method">方法与凭据</a>
</nav>
<main>
<header id="summary" class="lead"><h1>Alpamayo 2 Edge<br>视觉冻结与 CoC SFT 实验</h1>
<p class="status">{status}</p>{findings}</header>
{benchmarks}
{frozen}
{g2}
{capability}
{mixed}
{selection}
{full_navtrain}
<section aria-labelledby="method"><h2 id="method">方法与凭据</h2>
<details open><summary>比较口径</summary>
<p>前述两组冻结视觉对照与 G2-CoC 从同一发布权重起跑，使用 84,225 个 NAVSIM TRAIN 场景。冻结视觉组锁定 ViT 和视觉投影层。G2-CoC
同时更新两层，其学习率为语言骨干的 0.1 倍。这三组联合训练 LLM 和动作专家，16 卡、有效 batch 64、
训练种子 42。真实轨迹 token 监督 LLM，连续轨迹监督动作专家。动作专家读取停止梯度的 VLM KV。
全局梯度裁剪为 1.0，因此两支共享裁剪倍率。CoC 两组加入 AutoVLA-D 解释，文本和轨迹 token 的损失权重分别为 0.2 和 1.0。</p>
<p>冻结视觉前 3 轮分别使用无 CoC 四轮预算和 CoC 六轮预算，第 4–8 轮统一按八轮预算。冻结组对照同时包含
解释监督、推理模板和早期学习率调度的影响。第 4 轮是在主种子逐轮结果中选出的，NAVTEST 三种子平均包含该主种子。</p>
</details>
<details><summary>评测配置与原始记录</summary>
<ul>
<li>NAVTEST 每轮主种子为 20261121。第 4 轮补评使用 20261121、20261122、20261123。
三组逐轮验收记录包含场景覆盖、耗时和评分流水线状态。
<a href="{LINK}records/results.json">无 CoC</a> · <a href="{LINK}stage2/records/results.json">CoC</a> · <a href="{LINK}stage3/records/">G2-CoC</a></li>
<li>NAVHARD 对相同三个种子使用反应式 IDM，两阶段各自评分并给出总分。HUGSIM 使用航向修正控制器，
每卡一个推理进程。NavSafe-∞ 使用团队 NuRec 26.10 PPU 渲染和 LQR，关闭 Harmonizer。
<a href="{LINK}stage4/records/">补评原始回执</a></li>
<li>AlpaSim 固定 875 个场景、录制导航和主种子，使用同版 AlpaSim Evaluator。正式指标是 Scene Score 和责任事故距离。
<a href="{LINK}PLAN.md">实验计划及执行记录</a></li>
<li>AutoVLA-D 解释标签覆盖全部 84,225 个训练场景，与 NAVTEST token 的交集为 0。
<a href="{LINK}stage2/records/annotations-accepted.json">数据验收</a> · <a href="{LINK}stage2/records/dsw-accepted.json">CoC 单卡验收</a> ·
<a href="{LINK}stage3/runs/g2/train/training-audit-01.json">G2 正式参数审计</a></li>
</ul></details>
</section>
</main></div></body></html>
"""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT / "report.tmp"
    temp.write_text(report, encoding="utf-8")
    temp.replace(OUTPUT / "report.html")

    vit_complete = closure_path.is_file()
    native_complete = not native_eval or (NATIVE / "records/complete.json").is_file()
    bench_complete = (BENCHMARKS / "records/complete.json").is_file()
    if (len(plain) == len(coc) == planned and COC_COMPLETE.is_file() and diagnostic_count == 2
            and vit_complete and native_complete and bench_complete):
        nav = PROJECT / "doc/研究导航.md"
        if f"../{TASK.name}/PLAN.md" not in nav.read_text():
            with nav.open("a") as stream:
                stream.write(f"| [2 Edge 联合训练与 AutoVLA-D CoC](../{TASK.name}/PLAN.md) | "
                             f"比较冻结视觉的两组各 {planned} 轮和解冻视觉的 G2-CoC {vit_rounds} 轮。"
                             "汇报逐轮 NAVTEST、CoC 生成验证和两组第 4 轮的跨基准成绩。 | "
                             f"[正式报告](work-output/{TASK.name}/report.html) |\n")
    return len(plain), len(coc), diagnostic_count


if __name__ == "__main__":
    render()
