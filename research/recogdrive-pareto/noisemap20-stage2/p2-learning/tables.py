"""Build the joint evidence table including contrasts against the initial policy."""

import csv
import json
from pathlib import Path
from itertools import product

ROOT = Path(__file__).parent
METHODS = {"fixed": "固定基线", "relative": "组标准化", "bounded": "标准差下限 0.20"}


def read(p):
    return json.loads((ROOT / p).read_bytes())


def cell(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"


def main():
    rows = []
    primary = []
    deploy = []
    learn = []
    stats = []
    for obj, name in METHODS.items():
        rec = read(obj + "/updates.json")
        assert rec["draws"] == 9830400
        for model in ["D0", "neg"]:
            vals = rec["mean"][model]
            for i, arm in enumerate(["独立", "分层", "半均匀", "均分"]):
                items = [f"{vals[k][i] * 100:.2f}" for k in ("F", "R", "best")]
                items.extend([f"{vals[k][i]:.3f}" for k in ("covered", "ess", "KL")])
                stats.append(
                    f"| {name} | {model} | {arm} | " + " | ".join(items) + " |"
                )
        for panel, path in [
            ("256", obj + "/held.json"),
            ("620", "extension/" + obj + ".json"),
            ("128", obj + "/dev.json"),
        ]:
            d = read(path)
            assert d["n"] == int(panel)
            for i, j, k, arm_ix in product(
                range(len(d["steps"])), range(2), range(2), range(4)
            ):
                item = [
                    obj,
                    panel,
                    d["steps"][i],
                    d["models"][j],
                    d["readouts"][k],
                    d["arms"][arm_ix],
                ]
                rows.append(item + d["mean"][i][j][k][arm_ix])
            if panel == "128":
                continue
            for what, how in (("end", "末步"), ("area", "曲线面积")):
                c = d["contrasts"][what]["sample"]["balanced"]
                primary.append(
                    f"| [{name}]({path}) | {panel} | {how} | "
                    + " | ".join(
                        cell(c[key]["R"])
                        for key in ("D0_vs_iid", "neg_vs_iid", "interaction")
                    )
                    + " |"
                )
            for ix, rule in enumerate(("sample", "top1")):
                vals = [
                    f"{d['mean'][i][0][ix][arm_ix][0]:.3f}"
                    for i, arm_ix in [(0, 0), (-1, 0), (-1, 1), (-1, 2), (-1, 3)]
                ]
                c = d["contrasts"]["end"][rule]["balanced"]
                deploy.append(
                    f"| {name} | {panel} | {rule} | "
                    + " | ".join(vals)
                    + f" | {cell(c['D0_vs_start']['R'])} |"
                )
            for j in (0, 3):
                y = [f"{d['mean'][i][0][0][j][0]:.3f}" for i in range(len(d["steps"]))]
                learn.append(
                    f"| {name} | {panel} | {d['arms'][j]} | " + " | ".join(y) + " |"
                )
    with (ROOT / "curves.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["objective", "panel", "step", "generator", "policy", "allocation"]
            + d["metrics"]
        )
        w.writerows(rows)
    out = [
        "# 采样分配、组标准化与单轨期望",
        "",
        "主比较为八类均分减去独立采样。再对 D0 和打乱配对的 neg 做差中差。R 为 F×原始 PDMS，乘 100。曲线面积按更新步数积分，再除以 1,600。区间按训练种子和来源日志配对重抽。每行用三个选择器种子，底层 SFT 只有种子 19。620 帧与 256 帧来自不同来源日志，两个面板均在既有验证折内。",
        "",
        "| 目标 | 帧 | 端点 | D0 | neg | 差中差 |",
        "|---|---|---|---|---|---|",
    ] + primary
    out += [
        "",
        "## 单轨末步与初始路由",
        "",
        "sample 表示按策略概率只抽一个请求，top1 取概率最大请求。两者的类内回报均按独立噪声取平均。列出的均分训练组在部署时也只做一次选择。",
        "",
        "| 目标 | 帧 | 规则 | 初始 | 独立 | 分层 | 半均匀 | 均分 | 均分减初始 |",
        "|---|---|---|---|---|---|---|---|---|",
    ] + deploy
    out += [
        "",
        "## D0 单轨学习曲线",
        "",
        "| 目标 | 帧 | 分配 | 0 | 50 | 200 | 400 | 800 | 1600 |",
        "|---|---|---|---|---|---|---|---|---|",
    ] + learn
    out += [
        "",
        "## 查询期间的代价与收益",
        "",
        "下表描述训练查询本身。覆盖记录每个 16 槽组内命中意图、通过 F 且 PDMS 至少 90 的不同类数。ESS 为重要性权重的有效样本数除以 16，KL 为当前路由对初始路由的平均相对熵。三种训练目标合计生成并打分 29,491,200 条。干预复用初始随机数，各自按实时策略生成。不能把这一数目当作独立场景或独立随机种子。",
        "",
        "| 目标 | 模型 | 方案 | F | R | 最高 R | 覆盖 | ESS | KL |",
        "|---|---|---|---|---|---|---|---|---|",
    ] + stats
    out += [
        "",
        "[四臂全部六个检查点](curves.csv)含开发、复测、补充面板，分别报告原始 PDMS、M、NC 和其他分项。",
    ]
    (ROOT / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
