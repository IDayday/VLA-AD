"""Report the effect of additional epochs at the two deeper settings."""
from html import escape

from continuation import DATA, END_EPOCH, GROUPS, RUNS, START_HALF
from dispatch import publish, read
from report import OUTPUT, ROOT, result_means, table


def finish(groups):
    start_epoch = START_HALF // 2
    extra = END_EPOCH - start_epoch
    fixed = read(OUTPUT / "depth-study.json")
    originals = fixed["TUNE_and_training"]
    summary, comparison, tune, seeded = {}, [], [], []
    for group in GROUPS:
        depth = group - 2
        original = originals[str(group)]
        continued = groups[group]
        previous = result_means(original["NAVTEST"])
        current = result_means(continued["NAVTEST"])
        delta = {metric: current[metric] - previous[metric] for metric in ("v1", "v2")}
        row = [depth]
        for metric in ("v1", "v2"):
            row += [f"{previous[metric]:.4f}", f"{current[metric]:.4f}", f"{delta[metric]:+.4f}"]
        comparison.append(row)
        tune_by_half = {int(half): score for half, score in original["TUNE"].items()}
        tune_by_half.update(continued["TUNE"])
        best = {metric: max(sorted(tune_by_half), key=lambda half: tune_by_half[half][metric])
                for metric in ("v1", "v2")}
        tune.extend((depth, half / 2, f"{score['v1']:.4f}", f"{score['v2']:.4f}")
                    for half, score in sorted(tune_by_half.items()))
        for seed, score in continued["NAVTEST"].items():
            before = original["NAVTEST"][str(seed)]
            seeded.append((depth, seed, f"{before['v1']:.4f}", f"{score['v1']:.4f}",
                           f"{before['v2']:.4f}", f"{score['v2']:.4f}"))
        run = RUNS / f"g{group}"
        summary[depth] = dict(previous=previous, current=current, delta=delta, best_TUNE_half=best,
                              all_TUNE=tune_by_half, continuation=continued,
                              resume=read(run / "resume.json"), first_step=read(run / "first-step.json"))
    finding = "，".join(f"{depth} 遍组 {row['delta']['v2']:+.4f} 分" for depth, row in summary.items())
    section = f'''
<!-- phase2-continuation-start -->
<section id="depth-continuation"><h2>4 遍和 5 遍续训至第 {END_EPOCH} 轮</h2>
<p>从各自第 {START_HALF / 2:g} 轮恢复后继续训练 {extra} 轮。三种子 NAVTEST 平均 ePDMS 的变化为 {escape(finding)}。</p>
{table(["总遍数", "第 2 轮 PDMS", f"第 {END_EPOCH} 轮 PDMS", "ΔPDMS", "第 2 轮 ePDMS", f"第 {END_EPOCH} 轮 ePDMS", "ΔePDMS"], comparison)}
<p>每个种子评估相同的 12,146 个场景。两组沿用逐轮对应的 KV 和第 10～19 层共享参数。</p>
<details><summary>完整 TUNE 检查点成绩</summary>{table(["总遍数", "轮次", "PDMS", "ePDMS"], tune)}</details>
<details><summary>逐种子 NAVTEST</summary>{table(["总遍数", "种子", "第 2 轮 PDMS", f"第 {END_EPOCH} 轮 PDMS", "第 2 轮 ePDMS", f"第 {END_EPOCH} 轮 ePDMS"], seeded)}</details>
<p><a href="depth-continuation.json">统计 JSON</a> · <a href="../../../{ROOT.parent.name}/{ROOT.name}/PLAN.md">续训配置</a></p></section>
<!-- phase2-continuation-end -->
'''
    report = OUTPUT / "report.html"
    source = report.read_text()
    marker = "<!-- phase2-continuation-start -->"
    if marker in source:
        start = source.index(marker)
        end_marker = "<!-- phase2-continuation-end -->"
        end = source.index(end_marker, start) + len(end_marker)
        source = source[:start] + section.strip() + source[end:]
    else:
        nav = '<a href="#evidence">'
        destination = '<section id="evidence">'
        if nav not in source or destination not in source:
            raise RuntimeError("Could not locate the Batch 1 report section or navigation")
        source = source.replace(nav, '<a href="#depth-continuation">深度续训</a>' + nav, 1)
        source = source.replace(destination, section + destination, 1)
    artifact = OUTPUT / "depth-continuation.json"
    publish(artifact, summary)
    temporary = report.with_suffix(".continuation-tmp")
    temporary.write_text(source)
    temporary.replace(report)
    publish(DATA / "completion.json", {"status": "PASS", "epoch": END_EPOCH, "summary": str(artifact)})
