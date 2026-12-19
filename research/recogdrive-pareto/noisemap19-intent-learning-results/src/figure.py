"""Regenerate the summary figure directly from released counts."""
from pathlib import Path
import json, csv
from xml.sax.saxutils import escape


def chart(base):
    rows = list(csv.DictReader((base / "repeat_metrics.csv").open()))

    def val(a, k):
        (b,) = [
            r
            for r in rows
            if r["arm"] == a
            and r["metric"] == k
            and r["layer"] == "natural"
            and r["phase"] == "repeat"
        ]
        return float(b["mean"])

    names = ["原 C2", "专家单轨", "多解", "显式意图", "类高斯", "联合", "类别轮换"]
    arms = ["c2", "gt", "multi", "intent", "prior", "joint", "balanced"]
    labels = ["慢行", "巡航", "加速", "减速", "左变", "左转", "右变", "右转"]
    inks = ["#425572", "#546481", "#925634", "#006c61", "#824f93", "#295893", "#0b6381"]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 902" width="1000" height="902" role="img" aria-label="三种子自然组控制能力、自主单轨与显式意图混淆矩阵">',
        '<g font-family="sans-serif">',
    ]

    def rect(x, y, w, h, c, r=3):
        lines.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'
        )

    def text(x, y, t, size=15, c="#213b52", a="start", bold=400):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{a}" font-weight="{bold}">{escape(t)}</text>'
        )

    rect(0, 0, 1000, 902, "#f6f9fc", 0)
    text(36, 41, "请求控制与自主单轨", 23, bold=700)
    text(966, 40, "自然组 263 帧  /  41 个来源  /  3 个种子", 15, a="end")
    pos = [167, 435, 703]
    keys = ["pair", "single_PDMS", "single_F"]
    for j, desc in enumerate(["同噪声双命中率（%）", "自主单轨 PDMS", "五项通过率（%）"]):
        text(pos[j], 82, desc, 16, bold=600)
    for i, (a, n, c) in enumerate(zip(arms, names, inks)):
        y = 111 + 39 * i
        text(36, y + 5, n, 16, c, bold=600)
        for j, x in enumerate(pos):
            v = val(a, keys[j])
            high = 0.15 if j == 0 else 1
            assert 0 <= v <= high
            rect(x, y - 8, 179, 16, "#dbe4ee")
            if v:
                rect(x, y - 8, 179 * v / high, 16, c)
            text(x + 191, y + 5, f"{v:.4f}" if j == 1 else f"{v*100:.2f}", 14, c)
    text(36, 390, "条形从零开始。双命中率横轴上限为 15%，其余两列上限为 1 或 100%。", 14, "#587187")
    rect(28, 413, 944, 462, "#ffffff", 12)
    text(49, 449, "显式意图臂的请求与跟踪结果", 21, bold=700)
    text(951, 447, "有见证的请求  /  行内百分比  /  汇合三流计数", 14, "#587187", "end")
    for j, label in enumerate(["请求", "次数", *labels, "未过 F"]):
        text(
            78 if j == 0 else 163 if j == 1 else 240 + 83 * (j - 2),
            489,
            label,
            15,
            a="middle",
            bold=600,
        )
    tables = [
        json.loads((base / f"mf8-repeat-{s}" / "intent" / "summary.json").read_bytes())[
            "metrics"
        ]["natural"]["witness_matrix"]
        for s in (19, 37, 71)
    ]
    for i, label in enumerate(labels):
        y = 519 + i * 39
        counts = [sum(t[i][j] for t in tables) for j in range(9)]
        text(78, y + 6, label, 15, a="middle")
        text(163, y + 6, str(sum(counts)), 15, a="middle")
        for j, n in enumerate(counts):
            x = 240 + 83 * j
            r = n / sum(counts)
            rgb = (189, 65, 48) if j == 8 else (0, 102, 91) if i == j else (59, 99, 144)
            colour = "#" + "".join(
                f"{round(248-(248-u)*min(1,r*1.55)):02x}" for u in rgb
            )
            rect(x - 39, y - 16, 78, 34, colour)
            text(
                x,
                y + 5,
                f"{100*r:.1f}" if n else "·",
                14,
                "#ffffff" if r > 0.39 else "#243e56",
                "middle",
            )
    text(49, 852, "左变、右变按运动形态划分。上图先对来源等权，下图按请求次数汇总。", 14, "#587187")
    lines.append("</g></svg>")
    (base / "overview.svg").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    chart(Path(__file__).resolve().parents[1])
