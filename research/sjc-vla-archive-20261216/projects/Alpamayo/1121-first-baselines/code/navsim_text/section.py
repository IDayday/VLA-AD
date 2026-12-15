"""Render the NAVSIM text replay section for the first-batch baseline report."""

from html import escape
import os
from pathlib import Path


METRICS = {
    "no_at_fault_collisions": "责任碰撞",
    "drivable_area_compliance": "越出可行驶区",
    "driving_direction_compliance": "行驶方向违规",
    "traffic_light_compliance": "交通灯违规",
}


def render(summary, task, outdir):
    work = task / "work/navsim-text"
    template = Path(__file__).with_name("report.html").read_text()
    total = summary["total"]
    numbers = "all text exact paired_text forced meta".split()
    coverage = []
    for split, counts in [*summary["splits"].items(), ("合计", total)]:
        coverage.append(table_row(split, *(f"{counts.get(name, 0):,}" for name in numbers)))
    causes = [table_row(label, *(f"{summary['zero_score_failure_metrics'][s].get(key, 0):,}" for s in summary["splits"]))
              for key, label in METRICS.items()]
    usage = []
    for row in summary["utilization"]:
        value = row["average_percent"]
        usage.append(table_row(row["node"], f"{row['observed']}/{row['minutes']}",
                               f"{value:.1f}%" if value is not None else "暂无样本"))
    examples = []
    for split, row in summary["examples"].items():
        path = task / row["record"]
        examples.append(f"<details><summary>{split} 样例 · {escape(row['scene'])}</summary>"
                        f"<p>导航提示 <code>{escape(row['navigation'])}</code></p>"
                        f"<blockquote lang='en'>{escape(row['text'])}</blockquote>"
                        f"<p>{link(outdir, path, '逐样本记录')}</p></details>")
    references = {
        "任务计划": task / "PLAN.md",
        "完整样本清单": work / "population.json",
        "提交清单与分片路径": work / "submission.json",
        "总体统计": work / "summary.json",
        "逐样本索引": work / "index.jsonl",
        "推理采集代码": Path(__file__).with_name("replay.py"),
        "验收脚本": Path(__file__).with_name("report.py"),
    }
    replacements = {
        "TOTAL": f"{total['all']:,}",
        "TEXT": f"{total['text']:,}",
        "PAIR": f"{total['paired_text']:,}",
        "INDEX": link(outdir, references["逐样本索引"], "逐样本 JSONL"),
        "COVERAGE": "\n".join(coverage),
        "CAUSES": "\n".join(causes),
        "USAGE": "\n".join(usage),
        "EXAMPLES": "\n".join(examples),
        "REFERENCES": "\n".join(f"<li>{link(outdir, path, label)}</li>" for label, path in references.items()),
    }
    for key, value in replacements.items():
        template = template.replace(f"@@{key}@@", value)
    return template


def table_row(*cells):
    return "<tr><th scope='row'>" + escape(cells[0]) + "</th>" + "".join(
        f"<td>{escape(text)}</td>" for text in cells[1:]) + "</tr>"


def link(outdir, path, label):
    if not path.is_file():
        raise FileNotFoundError(path)
    return f"<a href='{escape(os.path.relpath(path, outdir), quote=True)}'>{escape(label)}</a>"
