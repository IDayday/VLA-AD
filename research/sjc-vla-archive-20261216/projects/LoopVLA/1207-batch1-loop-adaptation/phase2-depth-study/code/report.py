"""Add the fixed-depth comparison to the existing Batch 1 report."""
import csv
from html import escape
from pathlib import Path
from statistics import mean

import numpy as np

from dispatch import DATA, GROUPS, ROOT, SEEDS, publish, read

PHASE1 = ROOT.parent
OUTPUT = PHASE1.parent / "doc/work-output" / PHASE1.name


def scene_scores(group, seed, task=ROOT):
    path = task / "evaluations" / f"g{group}/half-004/TEST/seed-{seed}/v2/scene-scores.csv"
    with path.open() as source:
        scores = {
            row["token"]: (row["session"], float(row["score"]))
            for row in csv.DictReader(source)
        }
    if len(scores) != 12146:
        raise ValueError(f"Unexpected paired population in {path}")
    return scores


def paired_ePDMS(group):
    sessions = {}
    for seed in SEEDS:
        baseline = scene_scores(3, seed, PHASE1)
        scores = scene_scores(group, seed)
        if scores.keys() != baseline.keys():
            raise ValueError(f"G{group}: incompatible NAVTEST population")
        for token, (session, value) in scores.items():
            other_session, other_value = baseline[token]
            if session != other_session:
                raise ValueError(f"Session mismatch for {token}")
            total, count = sessions.get(session, (0.0, 0))
            sessions[session] = total + value - other_value, count + 1
    totals, counts = np.asarray(list(sessions.values())).T
    draws = np.random.default_rng(20261207).integers(0, len(sessions), (10000, len(sessions)))
    intervals = np.quantile(100 * totals[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975])
    return {"delta": 100 * totals.sum() / counts.sum(), "ci95": intervals.tolist(),
            "sessions": len(sessions), "paired_predictions": int(counts.sum())}


def table(headers, rows):
    heading = "".join(f"<th>{escape(str(cell))}</th>" for cell in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"


def result_means(scores):
    return {v: mean(entry[v] for entry in scores.values()) for v in ("v1", "v2")}


def finish(groups):
    original = read(OUTPUT / "summary.json")
    native_scores = original["baseline"]["seeds"]
    two_pass = original["epoch2_NAVTEST"]["3"]["NAVTEST"]
    comparisons = {1: native_scores, 2: two_pass}
    comparisons.update({group - 2: groups[group]["NAVTEST"] for group in GROUPS})
    averages = {depth: result_means(scores) for depth, scores in comparisons.items()}
    effects = {g - 2: paired_ePDMS(g) for g in GROUPS}
    fixed_rows = [
        (depth, 28 + 10 * (depth - 1), f"{item['v1']:.4f}", f"{item['v2']:.4f}",
         f"{item['v2'] - averages[1]['v2']:+.4f}" if depth > 1 else "参考")
        for depth, item in averages.items()
    ]
    paired_rows = [
        (depth, f"{item['delta']:+.4f}", f"[{item['ci95'][0]:+.4f}, {item['ci95'][1]:+.4f}]",
         item["paired_predictions"], item["sessions"])
        for depth, item in effects.items()
    ]
    seeded = [
        (depth, seed, f"{r['v1']:.4f}", f"{r['v2']:.4f}")
        for depth, group in comparisons.items() for seed, r in group.items()
    ]
    tune = [
        (g - 2, int(half) / 2, f"{r['v1']:.4f}", f"{r['v2']:.4f}")
        for g, item in groups.items() for half, r in item["TUNE"].items()
    ]
    training = {g - 2: read(ROOT / "runs" / f"g{g}" / "end-002.json") for g in GROUPS}
    cost = [
        (depth, item["step"], f"{item['metrics']['train_runtime'] / 3600:.2f}",
         f"{item['memory_allocated_gib']:.2f}")
        for depth, item in training.items()
    ]
    best = max(averages, key=lambda depth: averages[depth]["v2"])
    summary = {"NAVTEST": comparisons, "means": averages, "paired_with_two_pass_ePDMS": effects,
               "TUNE_and_training": groups, "training_cost": training, "best_ePDMS_depth": best}
    publish(OUTPUT / "depth-study.json", summary)
    origin = "../../../" + PHASE1.name + "/" + ROOT.name
    section = f'''
<!-- phase2-depth-start -->
<section id="depth-study"><h2>第二阶段 · 联合循环深度</h2>
<p>保持第 10～19 层、逐轮 KV 对应和起始权重一致，以完整训练 2 个 epoch 的检查点比较 2 到 5 遍。原生单遍是四个联合循环模型的共同起始权重。</p>
<p>三种子平均 ePDMS 最高为 {best} 遍组的 {averages[best]['v2']:.4f}。每个种子使用相同的 12,146 个 NAVTEST 场景。</p>
{table(["总遍数","每侧执行层数","PDMS","ePDMS","较单遍 ΔePDMS"], fixed_rows)}
<h3>相对两遍组的配对差</h3>
{table(["总遍数","ΔePDMS","95% 区间","配对数","采集 session"],paired_rows)}
<p>配对区间采用相同种子与场景，按采集 session 作 10,000 次重采样。</p>
<details><summary>逐种子 NAVTEST</summary>{table(["总遍数","种子","PDMS","ePDMS"],seeded)}</details>
<details><summary>完整 TUNE 检查点成绩</summary>{table(["总遍数","轮次","PDMS","ePDMS"],tune)}</details>
<details><summary>16 卡训练用时与显存</summary>
{table(["总遍数","更新步","训练用时（小时）","rank 0 峰值分配显存（GiB）"],cost)}</details>
<p><a href="{origin}/PLAN.md">第二阶段计划</a> · <a href="depth-study.json">统计 JSON</a></p></section>
<!-- phase2-depth-end -->
'''
    report = OUTPUT / "report.html"
    source = report.read_text()
    start = source.find("<!-- phase2-depth-start -->")
    if start >= 0:
        end = source.index("<!-- phase2-depth-end -->", start) + len("<!-- phase2-depth-end -->")
        source = source[:start] + section.strip() + source[end:]
    else:
        source = source.replace('<a href="#evidence">', '<a href="#depth-study">循环深度</a><a href="#evidence">', 1)
        source = source.replace('<section id="evidence">', section + '<section id="evidence">', 1)
    if 'id="depth-study"' not in source:
        raise RuntimeError("Could not add the depth comparison to the Batch 1 report")
    temporary = report.with_suffix(".tmp")
    temporary.write_text(source)
    temporary.replace(report)
    publish(DATA / "completion.json", {"status": "PASS", "summary": str(OUTPUT / "depth-study.json")})
