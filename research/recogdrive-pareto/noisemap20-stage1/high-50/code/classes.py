"""Request-level counts and estimates on the frozen validation witness. Reads aggregate JSON only."""
import json
import sys
from pathlib import Path

names = ["停车低速", "巡航", "加速", "减速", "左变道", "左转", "右变道", "右转"]


def render(folder):
    t = json.loads((folder / "exposure.json").read_text())
    r = json.loads((folder / "retention.json").read_text())
    rows = [
        "# 分意图的监督和控制",
        "",
        f"第 {t['epoch']} 轮。训练段按实际监督表累计计数，复测段先固定原全量见证中的所有可请求类，再分别读两个模型在同一控制噪声上的结果。",
        "",
        "## 训练表到当前轮的构成",
        "",
        "| 意图 | 全量有该类的帧 | 高分有该类的帧 | 全量监督条数 | 高分监督条数 | 全量目标 PDMS | 高分目标 PDMS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(names):
        a, b = [t[k]["by_class"][str(i)] for k in ["original", "high"]]
        rows.append(
            f"| {name} | {t['full_counts'][i]:,} | {t['high_counts'][i]:,} | {a['slots']:,} | {b['slots']:,} | {100*a['PDMS']:.2f} | {100*b['PDMS']:.2f} |"
        )
    rows += ["", "同一帧可以有多个意图。每轮每个训练槽只取一条监督。这里剔除分布式补齐，保留高分组的均衡补位。", ""]

    def fmt(z, k):
        x, y = [z[g][k]["estimate"] * 100 for g in ("full", "high")]
        d = z["high_minus_full"][k]
        assert abs(y - x - 100 * d["estimate"]) < 1e-6
        return f"{x:.2f} → {y:.2f} | {y-x:+.2f} [{100*d['low']:+.2f}, {100*d['high']:+.2f}]"

    for key, title in [("natural", "自然复测"), ("turn", "转弯富集复测")]:
        rows += [
            "## " + title,
            "",
            "| 请求 | 帧数 | 日志数 | 命中且过 F，% | 差与区间 | 再要求 PDMS ≥80，% | 差与区间 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for i, name in enumerate(names):
            x = r[key]["all_" + str(i)]
            assert x["frames"] == x["requests"] > 0
            rows.append(
                f"| {name} | {x['frames']} | {x['logs']} | {fmt(x,'correct_F')} | {fmt(x,'correct_F_80')} |"
            )
        rows.append("")
    rows += [
        "列中箭头从全量指向高分。差为高分减全量的百分点，方括号为来源日志配对重抽的 95% 区间。一个请求使用两把控制噪声键，帧内先平均。命中指跟踪后执行类等于请求。不同类别可以来自同一帧，且有效日志数不同，不能直接平均得到全请求主指标。小样本结果仅供诊断，未校正多重比较。",
        "",
    ]
    (folder / "CLASSES.md").write_text("\n".join(rows))


if __name__ == "__main__":
    render(Path(sys.argv[1]))
