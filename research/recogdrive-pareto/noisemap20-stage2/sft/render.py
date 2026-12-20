"""Regenerate the dated Markdown tables from the archived scalar results."""
from pathlib import Path
import csv, json, sys

root = Path(__file__).resolve().parent


def load(f):
    return json.loads((root / f).read_bytes())


def pct(v):
    return "—" if v == "" else f"{float(v)*100:.2f}"


def pair(v, s=100):
    return f"{v['estimate']*s:+.2f} [{v['low']*s:.2f}, {v['high']*s:.2f}]"


def render():
    meta = load("retained.json")
    with (root / "scores.csv").open() as f:
        grid = {
            (r["model"], int(r["epoch"])): r
            for r in csv.DictReader(f)
            if r["panel"] == "natural"
        }
    tl = load("../runtime/timeline.json")
    out = [
        "# 训练终点与逐轮配对",
        "",
        "固定官方验证折中的 256 帧，13 条来源日志等权。比例和分数乘 100，差值用原始精度计算。稳定双命中仅在有至少两类见证的 201 帧上统计。以下是训练预算终点，正式验证损失选出的权重另列。",
        "",
        "| 组别 | 轮次 | 稳定双命中 % | 64 条可行类数 | 候选通过 % | 单轨 PDMS | 单轨通过 % | 进度 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rec in meta.items():
        e = max(rec["status"]["scored"])
        v = grid[name, e]
        out.append(
            f"| {name} | {e} | {pct(v['stable_pair'])} | {float(v['K64_classes']):.2f} | "
            + " | ".join(pct(v[k]) for k in ["K64_F", "PDMS", "F", "progress"])
            + " |"
        )
    out += [
        "",
        "## 全量和高分子集的同轮变化",
        "",
        "每行均为高分组减全量 D0，括号为日志配对 95% 区间。各轮使用同一批数据。",
        "",
        "| 轮次 | 全量 PDMS | 高分 PDMS | PDMS 变化 | 进度变化 | 通过率变化 | 稳定双命中变化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for e in tl:
        d = e["panels"]["natural"]
        out.append(
            f"| {e['epoch']} | {pct(d['full']['PDMS']['estimate'])} | {pct(d['high']['PDMS']['estimate'])} | "
            + " | ".join(
                pair(d["high_minus_full"][k])
                for k in ["PDMS", "progress", "F", "stable_pair"]
            )
            + " |"
        )
    out += [
        "",
        "## 第 200 轮配对差",
        "",
        "| 对照 | 单轨 PDMS | 通过率 | 进度 | 64 条可行类数 | 稳定双命中 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, v in load("paired-200.json")["natural"].items():
        out.append(
            "| "
            + label.replace(" minus ", " 减 ")
            + " | "
            + " | ".join(
                pair(v[k], 1 if k == "0-64-classes" else 100) if k in v else "—"
                for k in ["PDMS", "F", "progress", "0-64-classes", "stable_pair"]
            )
            + " |"
        )
    out += [
        "",
        "## 权重保留",
        "",
        "下表均为选中轮次。正式权重根据原生验证损失决定，右侧四列只从开发组额外保留。每个版本都有独立[文件名、步数和 SHA-256](retained.json)。",
        "",
        "| 组别 | 验证损失最低 | 开发 PDMS | 开发通过率 | 开发双命中 | 开发 K64 类数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rec in meta.items():
        b = rec["status"]["best"]
        out.append(
            "| "
            + name
            + " | "
            + " | ".join(
                str(b[k]["epoch"]) if k in b else "—"
                for k in [
                    "val_loss",
                    "dev_solo_PDMS",
                    "dev_solo_F",
                    "dev_pair_both",
                    "dev_coverage_K64",
                ]
            )
            + " |"
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    dst = root / "RESULTS.md"
    if "--check" in sys.argv:
        assert dst.read_text() == render()
    else:
        dst.write_text(render())
