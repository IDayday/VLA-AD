"""Publish the accepted main-seed scores once all three models finish."""

import csv
from html import escape
import io
import os
from pathlib import Path

from assets import EVAL_SEED, ROOT, TRAIN_SCENES, TRAIN_SEED, read, write


MODELS = {"ga1": "GA1", "ga2": "GA2", "ga2-ec": "GA2-EC"}
BENCHMARKS = {"navhard": 5912, "hugsim": 436, "alpasim": 875, "navsafe": 280}
HEADERS = ("模型", "权重", "NAVTEST v1 PDMS", "NAVTEST v2 ePDMS", "NAVHARD 两阶段 ePDMS（阶段 1 / 2）",
           "HUGSIM HD-Score / PDMS", "AlpaSim Scene Score / 责任事故间距 km", "NavSafe 驾驶分 / 成功率")
REPORT = ROOT.parent / "doc/work-output" / ROOT.name
BASELINE_SCORES = ROOT.parent / "1214-batch2-edge-navsim-drivor/records/benchmark-scorecard-20261122.csv"
BASELINE_NAVSAFE = ROOT.parent / "1214-navsafe-eight-fast/records/results.json"
BASELINES = (
    ("原始 Alpamayo 2 Edge", "edge", "base（Alpamayo 2 Edge）", "原权重"),
    ("新版 nCoC", "ncoc-e7", "base（nCOC）", "E7"),
)


def link(path, label):
    assert Path(path).is_file(), path
    return f'<a href="{escape(os.path.relpath(path, REPORT), quote=True)}">{escape(label)}</a>'


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def table(headers, rows, escape_values=True):
    headings = "".join(f"<th scope='col'>{escape(title)}</th>" for title in headers)
    cells = escape if escape_values else str
    body = "".join("<tr>" + f"<th scope='row'>{cells(row[0])}</th>" +
                   "".join(f"<td>{cells(value)}</td>" for value in row[1:]) + "</tr>" for row in rows)
    return f"<div class='table'><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>"


def score_table(rows):
    totals = [[value.split(" / ", 1)[0].split("（", 1)[0] for value in row[2:]] for row in rows]
    maxima = [max(map(float, column)) for column in zip(*totals, strict=True)]
    styled = []
    for row, row_totals in zip(rows, totals, strict=True):
        cells = [escape(value) for value in row[:2]]
        for value, total, maximum in zip(row[2:], row_totals, maxima, strict=True):
            if float(total) == maximum:
                cells.append(f"<strong class='best-score'>{escape(total)}</strong>{escape(value[len(total):])}")
            else:
                cells.append(escape(value))
        styled.append(cells)
    return table(HEADERS, styled, False)


def baseline_rows():
    with BASELINE_SCORES.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["model"]: row for row in csv.DictReader(stream)}
    navsafe = read(BASELINE_NAVSAFE)
    assert (navsafe["status"], navsafe["seed"]) == ("PASS", EVAL_SEED)
    brief, evidence = [], []
    for model, key, label, weight in BASELINES:
        row = rows[model]
        assert row["NAVTEST_coverage"] == "12146"
        assert all(row[f"{bench}_seed"] == str(EVAL_SEED) for bench in ("NAVTEST", "NAVHARD", "HUGSIM", "AlpaSim"))
        for bench, coverage in (("NAVHARD", "5912/5912"), ("HUGSIM", "436/436"), ("AlpaSim", "875/875")):
            assert (row[f"{bench}_status"], row[f"{bench}_progress"]) == ("已验收", coverage)
        safe_path = navsafe["models"][key]["receipt"]
        safe = read(safe_path)
        assert (safe["status"], safe["model"], safe["seed"], safe["summary"]["scored"]) == ("PASS", key, EVAL_SEED, 280)
        brief.append((label, weight, f"{float(row['NAVTEST_PDMS_v1']):.2f}",
                      f"{float(row['NAVTEST_ePDMS_v2_single_stage']):.2f}",
                      f"{float(row['NAVHARD_ePDMS_v2_two_stage']):.2f}（"
                      f"{float(row['NAVHARD_stage1']):.2f} / {float(row['NAVHARD_stage2']):.2f}）",
                      f"{float(row['HUGSIM_HD_Score']):.4f} / {float(row['HUGSIM_PDMS']):.4f}",
                      f"{float(row['AlpaSim_Scene_Score_0_1']):.4f} / {float(row['AlpaSim_At_fault_Incident_Distance_km']):.4f}",
                      f"{safe['summary']['driving_score_mean']:.2f} / {safe['summary']['success_rate']:.2%}"))
        test_paths = (row["NAVTEST_v1_receipt"], row["NAVTEST_receipt"])
        test = (link(test_paths[0], "双评分") if test_paths[0] == test_paths[1] else
                " · ".join(link(path, name) for path, name in zip(test_paths, ("v1", "v2"), strict=True)))
        evidence.append((label, weight, test, *(link(row[f"{bench}_receipt"], "验收回执")
                                               for bench in ("NAVHARD", "HUGSIM", "AlpaSim")),
                         link(safe_path, "验收回执")))
    return brief, evidence


def main():
    brief, evidence = baseline_rows()
    rounds = []
    selections = {}
    data = read(ROOT / "records/data-accepted.json")
    assert (data["status"], data["rows"]) == ("PASS", TRAIN_SCENES)
    initial = {}
    for group in ("g2", "g2v2"):
        train = ROOT / "runs" / f"formal-{group}"
        initial[group] = read(train / "initialization.json")["weights"]
        other = "g2" if group == "g2v2" else None
        if other:
            common = {name for name in initial[other].keys() & initial[group].keys()
                      if not name.startswith("scorers.")}
            assert common and all(initial[other][name] == initial[group][name] for name in common)
            for epoch in range(1, 11):
                paths = [(ROOT / "runs" / f"formal-{g}" / f"epoch-{epoch:02d}/accepted.json")
                         for g in (other, group)]
                a, b = (read(path)["coverage"] for path in paths)
                assert a == b and a["count"] == TRAIN_SCENES
    for model, label in MODELS.items():
        choice = ROOT / "records" / f"{model}-selected.json"
        selected = read(choice)
        assert selected["seed"] == EVAL_SEED and selected["model"] == model
        selections[model] = selected
        ledger = read(ROOT / "records" / f"{model}-benchmarks.json")
        receipts = {k: Path(ledger["jobs"][k]["directory"]) / "accepted.json" for k in BENCHMARKS}
        scores = {k: read(p) for k, p in receipts.items()}
        for k, s in scores.items():
            assert (s["status"], s["seed"], s["checkpoint_sha256"], s["coverage"]) == (
                "PASS", EVAL_SEED, selected["checkpoint_sha256"], BENCHMARKS[k])
        hard, hug, alpa, safe = [scores[k] for k in BENCHMARKS]
        assert hard["pairs"] == 225 and hug["protocol"] == "team_fast4_corrected_heading_v1"
        assert alpa["protocol"] == "team_single_eval_6_2_3" and safe["protocol"] == "generic_fast_4_4_1"
        if model == "ga2-ec":
            assert alpa["policy"] == "causal-inertial-lambda1"
        hug, alpa, safe = hug["scores"], alpa["scores"], safe["scores"]
        assert safe["scored"] == 280
        assert alpa["scenes"] == alpa["rollouts"] == BENCHMARKS["alpasim"]
        distance = alpa["At-fault Incident Distance (km)"]
        distance_text = "—" if distance is None else f"{distance:.4f}"
        alpa_score = f"{alpa['Scene Score (0-1)']:.4f} / {distance_text}"
        brief.append((label, f"E{selected['epoch']}", f"{selected['pdms']:.2f}", f"{selected['epdms']:.2f}",
                      f"{hard['value']:.2f}（{hard['stage1']:.2f} / {hard['stage2']:.2f}）",
                      f"{hug['hdscore']:.4f} / {hug['pdms']:.4f}", alpa_score,
                      f"{safe['driving_score_mean']:.2f} / {safe['success_rate']:.2%}"))
        for row in selected["compared"]:
            rounds.append((label, f"E{row['epoch']}", f"{row['pdms']:.4f}", f"{row['epdms']:.4f}",
                           link(row["navtest_receipt"], "双评分")))
        evidence.append((label, link(choice, "选权重"), link(selected["navtest_receipt"], "双评分"),
                         *(link(p, "验收回执") for p in receipts.values())))
    paired = []
    for before, after in zip(selections["ga2"]["compared"], selections["ga2-ec"]["compared"], strict=True):
        assert (before["epoch"], before["checkpoint_sha256"]) == (after["epoch"], after["checkpoint_sha256"])
        paired.append((f"E{before['epoch']}", f"{after['pdms'] - before['pdms']:+.4f}",
                       f"{after['epdms'] - before['epdms']:+.4f}"))
    REPORT.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(HEADERS)
    writer.writerows(brief)
    atomic_text(REPORT / f"benchmark-{EVAL_SEED}.csv", "\ufeff" + stream.getvalue())
    report = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>完整 NAVTRAIN 的 GA1、GA2 和 GA2-EC</title>
<style>
body{{margin:0;background:#f5f8fa;color:#172c3b;font:16px/1.65 system-ui,sans-serif}}
nav{{position:fixed;left:1.5rem;top:2rem;width:9rem}} nav a{{display:block;margin:.5rem 0}}
main{{margin:2rem 2rem 4rem 12rem;max-width:1280px}} a{{color:#0c6476}}
.table{{overflow:auto;border:1px solid #d8e5eb;border-radius:10px;background:#fff}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:.6rem .9rem;text-align:center;border-bottom:1px solid #e0ebef}}
thead{{background:#e6eef3}} tbody th,td{{white-space:nowrap}} th:first-child{{text-align:left}}
.best-score{{color:#b42318}}
summary{{cursor:pointer;font-weight:650}} section{{scroll-margin-top:1rem}}
@media(max-width:780px){{main{{margin:1rem}}nav{{position:static;width:auto;padding:1rem}}nav a{{display:inline;margin-right:1rem}}}}
</style></head><body>
<nav aria-label="目录"><a href="#scores">正式成绩</a><a href="#rounds">逐轮 NAVTEST</a><a href="#evidence">复核</a></nav>
<main><h1>完整 NAVTRAIN 的 GA1、GA2 和 GA2-EC</h1>
<p>GA1 和 GA2 分别从 nCOC E7 开始训练，均覆盖官方 NAVTRAIN {TRAIN_SCENES:,} 场，训练种子为 {TRAIN_SEED}。GA2-EC 对 GA2 的候选做因果惯性重排。三组评测使用主种子 {EVAL_SEED}。</p>
<section id="scores"><h2>正式成绩</h2>{score_table(brief)}
<p>红色标出各列最高主指标。NAVHARD 按两阶段总分，HUGSIM 按 HD-Score，AlpaSim 按 Scene Score，NavSafe 按驾驶分（DS）。两行基线引用同主种子的既有结果。</p>
<p>GA1 按 NAVTEST v1 PDMS 选权重。GA2 和 GA2-EC 各按其 NAVTEST v2 单阶段 ePDMS 选权重。三组动作头的 HUGSIM、AlpaSim 和 NavSafe 评测采用团队加速版入口。两行基线的 HUGSIM 引用既有航向修正版成绩。AlpaSim 使用 eval875 清单。</p>
<p>{link(REPORT / f'benchmark-{EVAL_SEED}.csv', '下载成绩 CSV')}</p></section>
<section id="rounds"><h2>逐轮 NAVTEST</h2><details><summary>展开三组的十轮成绩</summary>
{table(("模型", "轮次", "v1 PDMS", "v2 ePDMS", "来源"), rounds, False)}</details>
<details><summary>展开同轮 GA2-EC 相对 GA2 的差值</summary>
{table(("轮次", "v1 PDMS 差值", "v2 ePDMS 差值"), paired)}</details></section>
<section id="evidence"><h2>复核</h2><details><summary>展开权重、数据和官方评测回执</summary>
{table(("模型", "权重", "NAVTEST", "NAVHARD", "HUGSIM", "AlpaSim", "NavSafe"), evidence, False)}
<p>{link(ROOT / 'PLAN.md', '实验计划')} · {link(ROOT / 'records/data-accepted.json', '全量数据验收')}</p>
</details></section></main></body></html>"""
    atomic_text(REPORT / "report.html", report)
    write(ROOT / "records/results.json", dict(status="PASS", seed=EVAL_SEED, headings=HEADERS, scores=brief,
                                               report=str(REPORT / "report.html")))
    navigation = ROOT.parent / "doc/研究导航.md"
    original = navigation.read_text()
    if f"../{ROOT.name}/PLAN.md" not in original:
        entry = (f"| [GA1、GA2 与 GA2-EC 的完整 NAVTRAIN](../{ROOT.name}/PLAN.md) | "
                 "GA1 和 GA2 各用官方 103,288 场训练十轮。三组分别在 NAVTEST 选权重，"
                 "完成主种子的六项正式评测。 | "
                 f"[正式报告](work-output/{ROOT.name}/report.html) |\n")
        atomic_text(navigation, original.rstrip() + "\n" + entry)
    print(REPORT / "report.html", flush=True)


if __name__ == "__main__":
    main()
