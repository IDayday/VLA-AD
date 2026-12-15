"""Publish the chosen epoch-four measurements and the matched-epoch depth table."""
from depth_followup import DATA, REPORT, ROOT, SELECTED_GROUPS
from dispatch import publish, read
from report import result_means, table

ANCHOR = "depth-epoch-four"
ARTIFACT = REPORT / "depth-epoch-four.json"


def render(summary, selected, resumed=None):
    report = REPORT / "report.html"
    source = report.read_text()
    chart = table(["循环遍数", "第 4 轮 TUNE PDMS", "第 4 轮 TUNE ePDMS",
                   "第 4 轮 NAVTEST PDMS", "第 4 轮 NAVTEST ePDMS", "第 6 轮 NAVTEST ePDMS", "ΔePDMS（第 4 轮减第 6 轮）"], [
        (depth, f"{row['TUNE']['v1']:.4f}", f"{row['TUNE']['v2']:.4f}",
         f"{row['epoch_four']['v1']:.4f}", f"{row['epoch_four']['v2']:.4f}",
         f"{row['epoch_six']['v2']:.4f}", f"{row['epoch_four']['v2'] - row['epoch_six']['v2']:+.4f}")
        for depth, row in selected.items()
    ])
    seed_rows = [(depth, seed, f"{score['v1']:.4f}", f"{score['v2']:.4f}")
                 for depth, row in selected.items() for seed, score in row["NAVTEST"].items()]
    matched = ""
    if resumed:
        comparison = {**resumed, **selected}
        matched_table = table(["循环遍数", "第 2 轮 PDMS", "第 4 轮 PDMS", "第 2 轮 ePDMS", "第 4 轮 ePDMS", "ΔePDMS"], [
            (depth, f"{row['epoch_two']['v1']:.4f}", f"{row['epoch_four']['v1']:.4f}",
             f"{row['epoch_two']['v2']:.4f}", f"{row['epoch_four']['v2']:.4f}",
             f"{row['epoch_four']['v2'] - row['epoch_two']['v2']:+.4f}")
            for depth, row in comparison.items()
        ])
        tune_rows = [(depth, int(half) / 2, f"{score['v1']:.4f}", f"{score['v2']:.4f}")
                     for depth, row in resumed.items() for half, score in sorted(row["TUNE"].items())]
        seed_rows = [(depth, seed, f"{score['v1']:.4f}", f"{score['v2']:.4f}")
                     for depth, row in comparison.items() for seed, score in row["NAVTEST"].items()]
        matched = f'''
<h3>四种深度第 4 轮的 NAVTEST</h3>
{matched_table}
<p>2 遍和 3 遍组的余弦调度在第 4 轮结束，4 遍和 5 遍组的余弦调度在第 6 轮结束。第 4 轮的横向比较包含这项调度差异。</p>
<details><summary>2 遍和 3 遍组各次续训存档的 TUNE</summary>{table(["循环遍数", "轮次", "PDMS", "ePDMS"], tune_rows)}</details>'''
    selected_seeds = table(["循环遍数", "种子", "PDMS", "ePDMS"], seed_rows)
    section = f'''
<!-- depth-epoch-four-start -->
<section id="{ANCHOR}"><h2>第 4 轮 NAVTEST 与较浅模型续训</h2>
<p>4 遍和 5 遍组在完整 TUNE 的两项指标上均由第 4 轮权重取得最高分。补评使用 20261121、20261122、20261123 三个种子，每个种子覆盖 12,146 个 NAVTEST 场景。</p>
{chart}
{matched}
<details><summary>第 4 轮逐种子 NAVTEST</summary>{selected_seeds}</details>
<p><a href="{ARTIFACT.name}">统计 JSON</a> · <a href="../../../{ROOT.parent.name}/{ROOT.name}/PLAN.md">实验计划</a></p></section>
<!-- depth-epoch-four-end -->
'''
    marker = "<!-- depth-epoch-four-start -->"
    if marker in source:
        start = source.index(marker)
        closing = "<!-- depth-epoch-four-end -->"
        end = source.index(closing, start) + len(closing)
        source = source[:start] + section.strip() + source[end:]
    else:
        nav = '<a href="#evidence">'
        evidence = '<section id="evidence">'
        if nav not in source or evidence not in source:
            raise ValueError("Batch 1 report is missing its evidence section or navigation")
        source = source.replace(nav, f'<a href="#{ANCHOR}">第 4 轮补评</a>' + nav, 1)
        source = source.replace(evidence, section + evidence, 1)
    tmp = report.with_suffix(".depth-epoch-four-tmp")
    tmp.write_text(source)
    tmp.replace(report)
    publish(ARTIFACT, summary)


def selected_summary(chosen):
    deep = read(REPORT / "depth-continuation.json")
    return {group - 2: {**chosen[group], "epoch_two": deep[str(group - 2)]["previous"],
                        "epoch_four": result_means(chosen[group]["NAVTEST"]),
                        "epoch_six": deep[str(group - 2)]["current"]} for group in SELECTED_GROUPS}


def write_selected(chosen):
    if ARTIFACT.exists() and read(ARTIFACT).get("selected"):
        return
    selected = selected_summary(chosen)
    render({"selected": selected}, selected)


def finish(chosen, continued):
    selected = selected_summary(chosen)
    shallow_baseline = read(REPORT / "depth-study.json")["means"]
    shallow = {depth: {**continued[group], "epoch_two": shallow_baseline[str(depth)],
                       "epoch_four": result_means(continued[group]["NAVTEST"])}
               for depth, group in ((2, 3), (3, 5))}
    render({"selected": selected, "resumed": shallow}, selected, shallow)
    publish(DATA / "completion.json", {"status": "PASS", "summary": str(ARTIFACT)})
