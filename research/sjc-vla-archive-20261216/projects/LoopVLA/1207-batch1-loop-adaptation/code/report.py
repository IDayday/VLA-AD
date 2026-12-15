"""Reproduce the final LoopVLA report from accepted TUNE and NAVTEST outputs."""
import csv
from html import escape
import json
from pathlib import Path
import os
from statistics import mean

import numpy as np

from dispatch import DATA, EPOCH2_HALF, GROUPS, ROOT, SEEDS, publish, read

PROJECT = ROOT.parent
DEST = PROJECT / "doc/work-output" / ROOT.name
TITLES = {1: "仅动作头循环", 2: "仅 VLM 循环", 3: "联合逐轮对应", 4: "联合两遍读取 KV₂"}


def evaluation(group, half, split, seed):
    return ROOT / "evaluations" / f"g{group}" / f"half-{half:03}" / split / f"seed-{seed}"


def paired(group_a, half_a, group_b, half_b, version, split, seeds):
    sessions = {}
    for seed in seeds:
        def load(group, half):
            folder = evaluation(group, half, split, seed)
            with (folder / version / "scene-scores.csv").open() as f:
                return {r["token"]: (r["session"], float(r["score"])) for r in csv.DictReader(f)}
        left, right = load(group_a, half_a), load(group_b, half_b)
        if left.keys() != right.keys():
            raise ValueError("Paired predictions have different coverage")
        for token, (session, value) in left.items():
            reference_session, reference_value = right[token]
            if session != reference_session:
                raise ValueError(f"Session mismatch for {token}")
            total, count = sessions.get(session, (0.0, 0))
            sessions[session] = total + value - reference_value, count + 1
    totals, counts = np.asarray(list(sessions.values())).T
    samples = np.random.default_rng(20261207).integers(0, len(sessions), size=(10000, len(sessions)))
    draws = 100 * totals[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return {
        "delta": 100 * totals.sum() / counts.sum(),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "sessions": len(sessions),
        "pairs": int(counts.sum()),
    }


def link(name, path):
    return f'<a href="{escape(os.path.relpath(path, DEST), quote=True)}">{escape(name)}</a>'


def table(headers, rows):
    heading = "".join(f"<th>{escape(str(cell))}</th>" for cell in headers)
    rendered = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{rendered}</tbody></table>"


def finish():
    selections = {g: read(DATA / f"g{g}" / "selection.json") for g in GROUPS}
    if any(not item or not item["complete"] for item in selections.values()):
        raise RuntimeError("The four final NAVTEST evaluations must be accepted")
    epoch2 = {g: read(DATA / f"g{g}" / "epoch-002-navtest.json") for g in GROUPS}
    if any(not item or not item["complete"] for item in epoch2.values()):
        raise RuntimeError("The four epoch-2 NAVTEST evaluations must be accepted")
    upstream = PROJECT.parent / "Alpamayo/1127-batch4-edge-navsim-posttraining"
    baseline_ref = upstream / "selection/early_test/results/summary.json"
    baseline = read(baseline_ref)["g2/4/navtest"]
    rows = []
    test_details = []
    tune_rows = []
    coverage = {}
    for group, item in selections.items():
        predictions = item["NAVTEST"]
        averages = {version: mean(rec[version] for rec in predictions.values()) for version in ("v1", "v2")}
        rows.append((f"{group} · {TITLES[group]}", item["end_epoch"], item["best_half"]["v2"] / 2,
                     f"{averages['v1']:.4f}", f"{averages['v2']:.4f}",
                     f"{averages['v2'] - baseline['mean']['v2']:+.4f}"))
        for seed in SEEDS:
            test_details.append((group, seed, f"{predictions[str(seed)]['v1']:.4f}",
                                 f"{predictions[str(seed)]['v2']:.4f}", 12146))
        for half, values in item["TUNE"].items():
            tune_rows.append((group, int(half)/2, f"{values['v1']:.4f}", f"{values['v2']:.4f}", 17475))
        coverage[group] = {"TUNE": len(item["TUNE"]), "NAVTEST": 12146 * len(SEEDS)}
    final_pair = {
        version: paired(3, selections[3]["best_half"]["v2"], 4, selections[4]["best_half"]["v2"],
                        version, "TEST", SEEDS)
        for version in ("v1", "v2")
    }
    matched_pair = {
        version: paired(3, 4, 4, 4, version, "TUNE", SEEDS[:1]) for version in ("v1", "v2")
    }
    fixed_test_pair = {
        version: paired(3, EPOCH2_HALF, 4, EPOCH2_HALF, version, "TEST", SEEDS)
        for version in ("v1", "v2")
    }
    fixed_rows = []
    fixed_seed_rows = []
    for group, item in epoch2.items():
        scores = item["NAVTEST"]
        pdms, epdms = (mean(scores[str(s)][v] for s in SEEDS) for v in ("v1", "v2"))
        fixed_rows.append((f"{group} · {TITLES[group]}", f"{pdms:.4f}", f"{epdms:.4f}",
                           f"{epdms - baseline['mean']['v2']:+.4f}"))
        for seed in SEEDS:
            row = scores[str(seed)]
            fixed_seed_rows.append((group, seed, f"{row['v1']:.4f}", f"{row['v2']:.4f}", 12146))
    all_matched = [
        (int(half)/2, *(f'{values[v] - selections[4]["TUNE"][half][v]:+.4f}' for v in ("v1","v2")))
        for half, values in selections[3]["TUNE"].items() if half in selections[4]["TUNE"]
    ]
    rows.append(("已有单遍检查点", "—", "—", f'{baseline["mean"]["v1"]:.4f}',
                 f'{baseline["mean"]["v2"]:.4f}', "参考"))
    compare_rows = [
        (section, version, f'{rec["delta"]:+.4f}', f'[{rec["ci95"][0]:+.4f}, {rec["ci95"][1]:+.4f}]',
         rec["sessions"], rec["pairs"])
        for section, data in (("完整 TUNE · 2.0 epoch", matched_pair),
                              ("NAVTEST · 2.0 epoch", fixed_test_pair),
                              ("NAVTEST · 各自选模", final_pair))
        for version, rec in data.items()
    ]
    summary = {"coverage": coverage, "same_budget_at_epoch_2": matched_pair,
               "epoch2_NAVTEST_paired": fixed_test_pair, "epoch2_NAVTEST": epoch2,
               "selected_NAVTEST": final_pair, "selections": selections, "baseline": baseline}
    DEST.mkdir(parents=True, exist_ok=True)
    publish(DEST / "summary.json", summary)
    refs = [
        link("实验计划", ROOT / "PLAN.md"), link("续训决定及选模记录", DATA),
        link("逐场景轨迹与评分", ROOT / "evaluations"), link("验收记录", ROOT / "records"),
        link("报告统计 JSON", DEST / "summary.json"), link("起始单遍结果", baseline_ref),
    ]
    delta = fixed_test_pair["v2"]["delta"]
    low, high = fixed_test_pair["v2"]["ci95"]
    verdict = (
        "逐轮对应组的配对差区间在零以上" if low > 0 else
        "两遍读取第二份 KV 的组在配对比较中领先" if high < 0 else
        "配对区间包含零，逐轮对应的收益仍待确认"
    )
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoopVLA 第一批实验报告</title>
<style>
body{{margin:0;background:#f2f6f5;color:#172c29;font:16px/1.65 system-ui,sans-serif;display:grid;grid-template-columns:13rem minmax(0,1fr)}}
nav{{position:sticky;top:0;align-self:start;padding:2.5rem 1.5rem}}
nav a{{display:block;margin:.5rem 0}} a{{color:#166458}}
main{{max-width:72rem;width:calc(100% - 3rem);margin:2rem auto 4rem}}
section,header{{background:white;border:1px solid #d6e2df;border-radius:13px;margin-bottom:1rem;padding:1.5rem;overflow:auto}}
header{{background:#133c36;color:#fff}} h1,h2{{line-height:1.25}} h2{{margin-top:0}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{padding:.5rem;border-bottom:1px solid #dbe4e3;text-align:center}}
td:first-child,th:first-child{{text-align:left}} th{{background:#ecf5f1}}
summary{{cursor:pointer;font-weight:600;margin:1rem 0}}
@media(max-width:720px){{body{{display:block}}nav{{position:relative;padding:1rem}}nav a{{display:inline-block;margin-right:.8rem}}}}
</style>
<nav aria-label="目录"><a href="#epoch2">第 2 轮 NAVTEST</a><a href="#scores">选模 NAVTEST</a><a href="#kv">KV 对照</a><a href="#tune">检查点</a><a href="#evidence">复核材料</a></nav>
<main><header><h1>LoopVLA 第一批实验</h1><p>Alpamayo 2 Edge · 第 10～19 层共享权重执行两遍</p>
<p>固定第 2 轮权重的 NAVTEST 三种子平均 ePDMS 配对差（第 3 组减第 4 组）为 <strong>{delta:+.4f} 分</strong>。{verdict}。</p></header>
<section id="epoch2"><h2>第 2 轮 NAVTEST</h2>
<p>各组统一使用第 2 轮权重，三种子各覆盖 12,146 个场景。入选权重恰好为第 2 轮的组复用对应预测与评分。</p>
{table(["组别","PDMS","ePDMS","较单遍 ΔePDMS"], fixed_rows)}
<details><summary>逐种子成绩</summary>{table(["组","种子","PDMS","ePDMS","覆盖"],fixed_seed_rows)}</details></section>
<section id="scores"><h2>TUNE 选模后的 NAVTEST</h2>
<p>每个权重每个种子覆盖 12,146 个场景。两版指标使用同一条轨迹。</p>
{table(["组别","训练轮次","入选轮次","PDMS","ePDMS","较单遍 ΔePDMS"], rows)}
<details><summary>逐种子成绩</summary>{table(["组","种子","PDMS","ePDMS","覆盖"],test_details)}</details></section>
<section id="kv"><h2>第 3 组与第 4 组</h2>
<p>固定第 2 轮权重的 TUNE 和 NAVTEST 比较检验同一训练预算下的 KV 读法。各自选模后的 NAVTEST 反映共同续训及选模规则下的最终表现。</p>
{table(["对照","协议","配对差","95% 区间","采集 session","配对数"],compare_rows)}
<details><summary>共同检查点的差值</summary>{table(["轮次","ΔPDMS","ΔePDMS"],all_matched)}</details></section>
<section id="tune"><h2>每半轮检查点成绩</h2>
<p>四组使用训练种子 42。选模依据完整 TUNE 的 ePDMS，续训在偶数轮对照该组所有更早检查点的同指标最高分。</p>
<details><summary>查看完整 TUNE 记录</summary>{table(["组","轮次","PDMS","ePDMS","覆盖"],tune_rows)}</details></section>
<section id="evidence"><h2>复核材料</h2>
<p>对采集 session 做 10,000 次配对重采样。一个 session 内保留所有同种子配对。区间反映场景抽样变动。与单遍起点的差值也包含额外训练的影响。</p>
<ul>{''.join(f'<li>{ref}</li>' for ref in refs)}</ul></section></main></html>'''
    (DEST / "report.html").write_text(html)
    nav = PROJECT / "doc/研究导航.md"
    original = nav.read_text()
    entry = f"- [第一批实验 · 循环深度与逐轮 KV](../{ROOT.name}/PLAN.md) · [正式报告](work-output/{ROOT.name}/report.html)"
    if entry not in original:
        placeholder = "暂无已完成的研究任务。"
        updated = original.replace(placeholder, "", 1).rstrip() + "\n\n" + entry + "\n"
        temporary = nav.with_suffix(".tmp")
        temporary.write_text(updated)
        temporary.replace(nav)


if __name__ == "__main__":
    finish()
