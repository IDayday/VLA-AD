"""Generate review tables directly from published paired evaluation summaries."""

from pathlib import Path
import json

ROOT = Path(__file__).parent


def point(v):
    return f"{v[0]:.2f}"


def delta(v):
    return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"


def render():
    out = [
        "# 选类时同时考虑进度和意图兑现",
        "",
        "在给定场景中，一个请求经常得到高分，也可能经常执行成另一类。MatchFloor 先预测五项联合通过率 F、通过且执行正确的比例 M，以及按次计算再求期望的 M×进度。在预测 F 和 M 都不低于原首选的类中，取预测 M×进度最高者。相同估计值按原路由概率决胜。MatchOnly 去掉两项约束。预测有误时，实际通过率仍会下降。完整目标见[事前设定](code/design.md)。",
        "",
        "## 同一冻结模型的单次部署",
        "",
        "每行均是每帧每个随机键生成一条。线上选类不看未来标签、可行解掩码、评分或候选集。PDMS 为原始 V1 百分制，比例乘 100。F 要求无责任碰撞、可行驶区域、TTC、舒适性和行驶方向五项均通过。M×进度对未通过或执行错类记零。改选比例以原首选为基准，B 无显式请求。",
        "",
        "| 轮次 | 帧 | 首选 | PDMS | F | M | M×进度 | 进度 | 改选 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    paired = [
        "| 轮次 | 帧 | MatchFloor 减去 | PDMS | F | M |",
        "|---|---|---|---|---|---|",
    ]
    for src in sorted(
        ROOT.glob("[0-9]*/contrasts.json"), key=lambda t: int(t.parent.name)
    ):
        ep = src.parent.name
        for s in json.loads(src.read_bytes()):
            n = s["rows"]
            for name in ("D0", "VR", "FullFP", "MatchOnly", "MatchFloor", "B"):
                stats = s["policies"][name]
                fields = [
                    point(stats[m]) if m in stats else "—"
                    for m in ("PDMS", "F", "M", "MP", "progress", "change")
                ]
                out.append(
                    f"| [{ep}]({ep}/contrasts.json) | {n} | {name} | "
                    + " | ".join(fields)
                    + " |"
                )
            for alt in ("D0", "FullFP", "B"):
                stats = s["paired"]["MatchFloor_vs_" + alt]
                vals = [
                    delta(stats[m]) if m in stats else "—" for m in ("PDMS", "F", "M")
                ]
                paired.append(f"| {ep} | {n} | {alt} | " + " | ".join(vals) + " |")
    out += [
        "",
        "## 配对变化",
        "",
        "先在帧内对噪声取平均，再对来源日志等权汇总。256 帧来自 13 条日志，992 帧另取 31 条日志。方括号为按日志配对重抽得到的 95% 区间。两个面板、各轮共用既有验证折，均参与过模型诊断。",
        "",
    ] + paired
    out += [
        "",
        "## 解释",
        "",
        (ROOT / "interpretation.md").read_text().strip(),
        "",
        "## 复核与重做",
        "",
        "运行 `python -IB verify.py` 核对脚本、参数、帧数、评分分解和逐项差值。`python -IB tables.py` 从汇总表重建本页。逐帧重做需要同一受控数据环境。使用阶段一冻结 D0 的观测读出输入和训练评分，每轮 8,192 帧、每类三次，共复用 196,608 次。拟合折 6,546 帧、训练日志留出 1,646 帧，三个初始化的预测取均值。它们共享一个种子 19 规划器。完整验证重用同轮的 D0、B、VR 与 FullFP 记录。",
        "",
        "将仓库根、noisemap19-sft-results/code、任务书位置、本阶段的条件生成与观测读出代码、场景评分代码加入 PYTHONPATH。按各轮分别运行以下步骤。生成时将 RANK 取遍 0 至 7，所有生成结束后再执行评分与配对。",
        "",
        "```bash",
        'MD="$P1/matched-value/$EPOCH"',
        'CUDA_VISIBLE_DEVICES="" python -B code/matched.py "$P1/route-value/$EPOCH/full" "$MD"',
        'python -B code/evaluate_matched.py generate "$MD" "$EPOCH" --rank "$RANK" --world 8',
        'CUDA_VISIBLE_DEVICES="" python -B code/evaluate_matched.py score "$MD" "$EPOCH" --world 8 --workers 24',
        'python -B code/contrasts.py "$MD"',
        "```",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "README.md").write_text(render())
