"""Add the selected shallow checkpoint results to the Batch 1 report."""
from depth_followup import DATA, REPORT, ROOT
from dispatch import publish, read
from report import result_means, table


def finish():
    selection = read(DATA / "selection-completion.json")
    fixed = read(REPORT / "depth-epoch-four.json")
    summary, rows, seeded = {}, [], []
    for depth, group in ((2, 3), (3, 5)):
        row = selection["groups"][str(group)]
        assert row["complete"] and len(row["NAVTEST"]) == 3
        half = row["best_half"]["v2"]
        tune = row["TUNE"][str(half)]
        chosen = result_means(row["NAVTEST"])
        final = fixed["resumed"][str(depth)]["epoch_four"]
        summary[depth] = {"selection": row, "mean": chosen, "fixed_epoch_four": final}
        rows.append((depth, half / 2, f"{tune['v1']:.4f}", f"{tune['v2']:.4f}", f"{chosen['v1']:.4f}",
                     f"{chosen['v2']:.4f}", f"{final['v2']:.4f}", f"{chosen['v2'] - final['v2']:+.4f}"))
        seeded.extend((depth, seed, f"{score['v1']:.4f}", f"{score['v2']:.4f}")
                      for seed, score in row["NAVTEST"].items())
    artifact = REPORT / "depth-tune-selection.json"
    section = f'''
<!-- depth-tune-selection-start -->
<section id="depth-tune-selection"><h2>2 遍和 3 遍组的 TUNE 选模</h2>
<p>各组在 0.5 至 4 轮的 8 个检查点中，选完整 TUNE ePDMS 最高的权重。逐组三种子 NAVTEST 使用相同的 12,146 个场景。</p>
{table(["循环遍数", "入选轮次", "TUNE PDMS", "TUNE ePDMS", "NAVTEST PDMS", "NAVTEST ePDMS", "固定第 4 轮 ePDMS", "入选权重 ΔePDMS"], rows)}
<details><summary>入选权重的逐种子结果</summary>{table(["循环遍数", "种子", "PDMS", "ePDMS"], seeded)}</details>
<p><a href="{artifact.name}">统计 JSON</a> · <a href="../../../{ROOT.parent.name}/{ROOT.name}/PLAN.md">选模与评测配置</a></p></section>
<!-- depth-tune-selection-end -->
'''
    report = REPORT / "report.html"
    source = report.read_text()
    marker = "<!-- depth-tune-selection-start -->"
    if marker in source:
        start = source.index(marker)
        closing = "<!-- depth-tune-selection-end -->"
        end = source.index(closing, start) + len(closing)
        source = source[:start] + section.strip() + source[end:]
    else:
        nav = '<a href="#evidence">'
        anchor = '<section id="evidence">'
        if nav not in source or anchor not in source:
            raise ValueError("Batch 1 report evidence anchors are missing")
        source = source.replace(nav, '<a href="#depth-tune-selection">较浅组的选模结果</a>' + nav, 1)
        source = source.replace(anchor, section + anchor, 1)
    path = report.with_suffix(".selection-tmp")
    path.write_text(source)
    path.replace(report)
    publish(artifact, summary)


if __name__ == "__main__":
    finish()
