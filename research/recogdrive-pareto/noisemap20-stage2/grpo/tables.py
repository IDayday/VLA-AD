"""Recompute stage tables directly from the paired GRPO summaries."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent


def read(name):
    f = ROOT / (name + ".json")
    if f.exists():
        return json.loads(f.read_bytes())
    return [json.loads((ROOT / f"{name}-{j}.json").read_bytes()) for j in (0, 1)]


def interval(a):
    return f"{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]"


def row(cols):
    return "| " + " | ".join(str(x) for x in cols) + " |"


def build():
    tables = read("results")
    cases = read("controls")[0]
    large = read("repeat")
    outputs = []
    paired = []
    items = []
    custom = (
        "PDMS",
        "F",
        "M",
        "R",
        "progress",
        "NC",
        "DAC",
        "TTC",
        "DDC",
        "comfort",
        "F90",
        "Flow",
    )
    out = [
        "# 第 50 轮固定请求 GRPO 的逐步结果",
        "",
        "各次都只生成一条。每帧先对固定随机键取均值，再对来源日志等权。256 帧来自 13 条日志，992 帧来自另外 31 条日志。独立读出与 SFT 同分折。百分制，比例的差为百分点。A 和 B 无请求，M 不适用。HR 只借用同轮高分路由，不把高分组额外 SFT 开销算作免费，主比较不含 HR。",
        "",
        "## 单轨部署",
        "",
        "| 帧 | 策略与更新步 | PDMS | F | M | 进度 | NC | DAC | TTC | R |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    selected = [
        "D0-128_vs_D0-0",
        "B-128_vs_A-128",
        "D0-128_vs_A-128",
        "D0-128_vs_B-128",
        "VR-128_vs_D0-128",
        "VR-128_vs_B-160",
        "refresh-128_vs_VR-128",
        "refresh-128_vs_B-192",
        "refresh-128_vs_A-192",
        "refresh-128_vs_D0-192",
        "HR-128_vs_D0-128",
        "replay-128_vs_D0-128",
        "extra-128_vs_D0-128",
        "replay-128_vs_extra-128",
        "replay-128_vs_B-128",
        "replay-128_vs_A-128",
    ]
    for t in tables:
        n = t["frames"]
        for label, rec in t["policies"].items():
            x = rec["stats"]
            stats = {k: (x[k][0] if k in x else None) for k in custom}
            outputs.append(dict(frames=n, policy=label, **stats))
            if label.split("-")[1] in ("0", "128", "160", "192"):
                out.append(
                    row(
                        [n, label]
                        + [
                            f"{x[k][0]:.2f}" if k in x else "—"
                            for k in (
                                "PDMS",
                                "F",
                                "M",
                                "progress",
                                "NC",
                                "DAC",
                                "TTC",
                                "R",
                            )
                        ]
                    )
                )
        for key in selected:
            x = t["pairs"][key]
            paired.append(
                row(
                    [n, key.replace("_vs_", " 减 ")]
                    + [
                        interval(x[k]) if k in x else "—"
                        for k in ("PDMS", "F", "M", "progress")
                    ]
                )
            )
    with (ROOT / "single.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(outputs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(outputs)
    out += [
        "",
        "[含第 32、64 步的完整单轨表](single.csv)",
        "",
        "## 主比较和追加对照",
        "",
        "所有差值均从未舍入的逐日志结果配对计算。95% 区间没有校正多重比较。",
        "",
        "| 帧 | 对照 | PDMS | F | M | 进度 |",
        "|---|---|---|---|---|---|",
    ] + paired
    for n, a in [(256, cases["estimate"]), (992, large["estimands"])]:
        for label in [
            "A-128",
            "B-0",
            "B-128",
            "D0-0",
            "D0-128",
            "VR-128",
            "extra-128",
            "replay-128",
        ]:
            s = a[label]["stats"]
            items.append(
                row(
                    [n, label]
                    + [
                        f"{s[k][0]:.3f}" if k in s else "—"
                        for k in (
                            "pair",
                            "stable",
                            "stable90",
                            "fixed_classes90",
                            "rotation_classes90",
                            "fixed_best_R",
                            "fixed_F",
                        )
                    ]
                )
            )
    out += [
        "",
        "## 可指定行为与 64 候选",
        "",
        "双命中在同一帧两个已见证请求上计算，稳定双命中要求两把噪声同时命中且通过 F。稳定高分再要求 V1 至少 90。候选池统计实际覆盖的高分类别数、池内最高合格分和通过比例。常规池使用冻结的请求分配或无条件采样，轮转池各类八次。VR 的常规池保留 D0 分配。",
        "",
        "| 帧 | 策略 | 双命中 | 稳定 | 稳定高分 | 常规高分类 | 轮转高分类 | 最高 R | 常规 F |",
        "|---|---|---|---|---|---|---|---|---|",
    ] + items
    out += [
        "",
        "## 各训练臂的成本",
        "",
        "教师链另计，未加入环境打分预算。VR 两次选类各用 32,768 次评分，表内为首次成本。加入刷新后其总开销等于 192 步基线。elapsed 不包含前置缓存、审计、读出拟合和验证。",
        "",
        "| 策略 | 更新 | RL 评分 | 先验评分 | 教师轨迹 | 额外示范 | elapsed 秒 | 正优势中未过 F | 无信号组 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ("A", "B", "D0", "VR", "extra", "replay"):
        r = read("training/" + name)
        k = r["finish"]["step"]
        t = r["aggregate"][str(k)]
        out.append(
            row(
                [
                    name,
                    k,
                    t["rl_calls"],
                    t["selector_calls"],
                    t["teacher_draws"],
                    t["extra_labels"],
                    round(t["wall_seconds"], 1),
                    f"{t['mean']['positive_bad_share'] * 100:.2f}%",
                    f"{t['mean']['no_signal'] * 100:.2f}%",
                ]
            )
        )
    (ROOT / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    build()
