"""Recreate the feedback figure and tables from public summaries."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[1]
d = json.loads((base / "data/teacher27.json").read_bytes())
a = d["levels"]
steps = (1, 2, 3, 4, 8, 16, 32)
rules = ("mean", "winner", "repeat", "ws")
cols = ("S", "WS", "W90", "F", "W", "low60", "severe")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.35))
for ax, field, title in zip(
    axs,
    ("S", "W90"),
    ("PDMS after redraw", "Feasible request match with PDMS ≥ 90 (%)"),
):
    for rule, c in zip(rules, ("#156C9A", "#C84138", "#067859", "#8150AB")):
        y = [a[rule + str(k)][field][0] for k in steps]
        ax.plot(range(len(y)), y, "o-", color=c, label=rule, lw=2, ms=4)
    ax.axhline(
        a["Dense4096"][field][0], ls="--", lw=1.3, label="Dense4096 V", color="#535860"
    )
    ax.set_xticks(range(7), steps)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#e2e6eb")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_xlabel("Feedback keys per request   ·   labels per frame = 8 × keys")
fig.legend(
    *axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False
)
fig.suptitle("D0  /  256 development frames, 13 logs, 16 held keys", color="#20374B")
fig.tight_layout(rect=(0, 0.09, 1, 0.98))
fig.savefig(base / "feedback.png", dpi=155)
ref = d["request_controls"]
with (base / "feedback.md").open("w") as f:

    def line(*v):
        print("| " + " | ".join(map(str, v)) + " |", file=f)

    print(
        "# 真值反馈与换键结果\n\n![每类反馈键数与独立换键得分](feedback.png)\n", file=f
    )
    print(
        "按发现键选择意图，再用互不重合的 16 个键估计单次得分。每帧真值成本为每类键数乘八。两条横虚线为仅看观测的 Dense4096 V。前两行不消耗真值。cyclic3 在 32 个重叠窗口内分别选择，每帧先平均。末两列为所选意图的发现均值偏差、最高单条得分相对换键得分的偏差。完整区间见 [JSON](data/teacher27.json)。\n",
        file=f,
    )
    line("规则", "真值数", *cols, "均值偏差", "峰值偏差")
    line(*(["---"] * (4 + len(cols))))
    for key, cost in (
        [("D0", 0), ("Dense4096", 0)]
        + [(r + str(k), 8 * k) for k in steps for r in rules]
        + [(r + "_cyclic3", "24/窗") for r in rules]
    ):
        v = a[key]
        line(
            key,
            cost,
            *[
                f"{v[k][0]:.2f}" if k in v else "—"
                for k in (*cols, "selected_bias", "peak_minus_held")
            ],
        )
    print(
        "\n## 固定类别与去配对\n\n发现池均值最高的固定请求为 "
        + str(ref["constant_request"])
        + "。下表对所有帧固定同一请求。\n",
        file=f,
    )
    line("请求", *cols)
    line(*(["---"] * (1 + len(cols))))
    for k, v in ref["always"].items():
        line(k, *[f"{v[j][0]:.2f}" for j in cols])
    print("\n保持请求比例，独立于具体帧分配时的期望 PDMS 如下。\n", file=f)
    line("方法", "全局比例", "日志内比例", "原配对")
    line(*(["---"] * 4))
    for k, v in ref["matched_frequencies_S"].items():
        line(
            k,
            *[
                f"{v[j][0]:.2f}"
                for j in ("global_independent", "log_independent", "routed")
            ],
        )
    print(
        "\nmean32 与旧 V 的差异分解，单位为 PDMS 分。每次重抽日志重新计算边际比例。\n",
        file=f,
    )
    line("分量", "估计", "95% 下界", "上界")
    line(*(["---"] * 4))
    for k, v in ref["mean32_minus_Dense_parts"].items():
        line(k, *[f"{x:.2f}" for x in v])
