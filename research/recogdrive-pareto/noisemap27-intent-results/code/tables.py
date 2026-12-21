"""Regenerate public tables using only aggregate JSON."""

import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
names = ("停慢", "巡航", "加速", "减速", "左变道", "左转", "右变道", "右转")


def read(k):
    return json.loads((base / "data" / (k + ".json")).read_bytes())


def write(*words):
    print(*words, file=dest)


def row(*values):
    write(
        "| "
        + " | ".join(f"{v:.2f}" if type(v) == float else str(v) for v in values)
        + " |"
    )


def header(*items):
    row(*items)
    row(*(["---"] * len(items)))


def interval(v):
    return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"


def coverage():
    write("# 强制请求与高分保留\n")
    write(
        "每帧八类各八个键。前两键为 91、137，另六键为 270101 至 270106。按原见证集合等权比较每帧可用类别对，要求两类在指定全部键上都兑现。覆盖按见证类别中至少被可行轨迹实际执行一次的比例计。最高分用到真值，仅反映候选机会。表中所有得分和比例乘 100，数量保留原始计数。\n"
    )
    write(
        "off 为关闭适配器的 D0。neg 使用同样的请求索引和预算，生成器训练时打乱配对。good 用同一请求下的高分轨迹，control 从通过 W 的轨迹中等概率抽取。\n"
    )
    for group, title in (("forced", "开发组"), ("extra", "补充组")):
        d = read("coverage-" + group)
        write(f"## {title}，{d['frames']} 帧，{d['logs']} 条日志\n")
        write(
            f"双命中分母为有至少两类见证的 {d['multi_frames']} 帧，来自 {d['multi_logs']} 条日志。\n"
        )
        header(
            "执行",
            "S",
            "F",
            "W",
            "WS",
            "W90",
            "最高 S",
            "最高可行 S",
            "见证覆盖",
            "双命中 2 键",
            "双命中 8 键",
        )
        for k, v in d["actors"].items():
            row(
                k,
                *[
                    v["levels"][m][0]
                    for m in ("S", "F", "W", "WS", "W90", "maxS", "maxR", "witness")
                ],
                v["paired"]["stable2"][0],
                v["paired"]["stable8"][0],
            )
        write("\n差值及配对 95% 区间\n")
        metrics = ("S", "W", "WS", "stable2", "stable8")
        header("变化", *metrics)
        for k, v in d["changes"].items():
            row(k, *[interval(v[m]) for m in metrics])
        for ref, label in (
            ("vs_d0_eight", "D0 八键"),
            ("vs_d0_two", "D0 原两键"),
            ("vs_g0_two", "历史 G0 原两键"),
        ):
            write(f"\n### 固定分母为{label}\n")
            write(
                "原有、保留、失去和新增按同帧同请求同键的 W90 计数。换键恢复仅在失去项内，要求同帧同请求还有其他键达到 W90。稀有指原分母中同帧同请求仅有一次 W90。两键分母另报仅看六个新键的恢复量。\n"
            )
            header(
                "执行",
                "类别",
                "原有",
                "保留",
                "失去",
                "新增",
                "换键恢复",
                "六新键恢复",
                "稀有原有",
                "稀有保留",
                "稀有换键恢复",
            )
            for k, v in d["actors"].items():
                u = v[ref]
                for n, t in zip(("合计", *names), [u["total"], *u["by_request"]]):
                    a, b = t["all"], t["rare"]
                    row(
                        k,
                        n,
                        *[
                            a[z]
                            for z in (
                                "old",
                                "kept",
                                "lost",
                                "added",
                                "recovered_other_key",
                            )
                        ],
                        a.get("recovered_six", "—"),
                        b["old"],
                        b["kept"],
                        b["recovered_other_key"],
                    )
        write("\n### 分类别表现\n")
        keys = ("S", "F", "W", "WS", "W90", "NC", "DAC", "TTC", "P")
        header("执行", "请求", *keys)
        for k, v in d["actors"].items():
            for n, t in zip(names, v["by_request"]):
                row(k, n, *[t[m][0] for m in keys])
        write()


def route():
    write("# 意图路由训练和独立换键回放\n")
    runs = {k: read(k) for k in ("value", "winner", "regret")}
    header("内验证步骤", *runs.keys())
    for r in zip(*[d["history"] for d in runs.values()]):
        row(r[0]["step"], *[b["S"] for b in r])
    for group, title in (("inner", "内验证"), ("panel", "旧开发组")):
        d = read(group)
        write(
            f"\n## {title}，{d['frames']} 帧，{d['logs']} 条日志，每类 {d['keys_per_request']} 键\n"
        )
        keys = (
            "S",
            "F",
            "W",
            "WS",
            "W90",
            "NC",
            "DAC",
            "TTC",
            "P",
            "zero",
            "low60",
            "severe",
        )
        header("路由", *keys)
        for k, v in d["levels"].items():
            row(k, *[v[m][0] for m in keys])
        write("\n选择比例，单位为 %\n")
        header("路由", *names)
        for k, v in d["share"].items():
            row(k, *[v[str(i)][0] for i in range(8)])
        write("\n每帧先取重采样期望，再拆正负收益，取日志等权。\n")
        header(
            "差值",
            "ΔS 与 95% 区间",
            "改选 %",
            "所得",
            "交还",
            "ΔF",
            "ΔW",
            "ΔWS",
            "Δ严重错选",
        )
        for k, v in (
            d["vs_Dense4096"]
            | {m: d[m] for m in ("regret_vs_value", "regret_vs_winner")}
        ).items():
            row(
                k + " − Dense4096" if k in runs else k,
                interval(v["S"]),
                *[
                    v[m][0]
                    for m in (
                        "changed",
                        "gained",
                        "given_back",
                        "F",
                        "W",
                        "WS",
                        "severe",
                    )
                ],
            )


def delivery():
    d = read("delivery")
    write("# 单次解码结果\n")
    write(
        "每行独立调用一次选类与五步 DDIM。重复键仅用于估计单次输出表现。severe 的参照是相同生成器在同一键的八类强制输出，离线评分后计算。P 为进度。全部指标乘 100。\n"
    )
    for k, title in (
        ("new", "六个新键"),
        ("old", "原两键"),
        ("91", "键 91"),
        ("137", "键 137"),
        ("all", "全部八键"),
    ):
        v = d["splits"][k]
        write(f"## {title}\n")
        keys = (
            "S",
            "F",
            "W",
            "WS",
            "W90",
            "low60",
            "zero",
            "severe",
            "NC",
            "DAC",
            "TTC",
            "P",
        )
        header("路由 / 执行", *keys)
        for name, z in v["levels"].items():
            row(name, *[z[m][0] for m in keys])
        write()
        if k in ("91", "137"):
            continue
        write("差值与按日志配对的 95% 区间\n")
        keys = ("S", "F", "W", "WS", "severe")
        header("比较", *keys)
        for name, z in v["deltas"].items():
            row(name, *[interval(z[m]) for m in keys])
        write()
    write("## 请求与执行分布\n")
    for sub in ("request", "executed"):
        header(sub, *names)
        for name, v in d["distribution"].items():
            row(name, *[v[sub][str(i)][0] for i in range(8)])
        write()


for name, func in (("coverage", coverage), ("route", route), ("delivery", delivery)):
    if (
        name != "coverage"
        and not (
            base / "data" / ("panel.json" if name == "route" else "delivery.json")
        ).exists()
    ):
        continue
    with (base / (name + ".md")).open("w") as dest:
        func()


def latency():
    write("# 单轨运行成本\n")
    write(
        "每项为平均 / 中位 / P95 毫秒。批量 1，预热 8 帧后取 256 帧。各行在独立进程计量，包含五步采样，公共 VLM 末层特征已缓存。新路由重读前视并运行视觉塔，旧 V 无此支路。峰值为运行期张量显存 MiB。\n"
    )
    header(
        "路由 / 执行",
        "读图与预处理",
        "视觉塔与网格传输",
        "选类",
        "五步去噪",
        "总计",
        "峰值",
    )
    for mode in ("parent", "off", "good"):
        d = read("profile-" + mode)
        row(
            d["route"] + "/" + ("off" if mode == "parent" else mode),
            *[
                " / ".join(f"{v:.2f}" for v in d["stages_ms"][k])
                for k in ("read_preprocess", "vision", "route", "DDIM", "total")
            ],
            d["peak_MiB"],
        )


if (base / "data/profile-good.json").exists():
    with (base / "cost.md").open("w") as dest:
        latency()


def budgets():
    write("# 固定反馈预算的路由更新\n")
    write(
        "每组固定末步。ΔS、面积增量均相对共用初始请求，面积按反馈次数做梯形积分后除以总预算。保留率是旧 S 至少 90 的同帧同键输出中更新后仍达到 90 的比例。新键列是另外六次强制表回放。\n"
    )
    redraw = read("p2/redraw")
    for key, red in redraw.items():
        d = read("p2/" + key)
        write(f"## {key}\n")
        write(
            "旧键起点 %.2f，新键起点 %.2f。\n"
            % (d["start"]["S"][0], red["levels"]["start"]["S"][0])
        )
        header(
            "分配",
            "S",
            "ΔS 与 95% 区间",
            "面积增量",
            "F",
            "W",
            "NC",
            "DAC",
            "旧高分保留 %",
            "新键 S",
        )
        for name, arm in d["arms"].items():
            level = arm["levels"]
            row(
                name,
                level["S"][0],
                interval(level["gain"]),
                *[level[t][0] for t in ("area_gain", "F", "W", "NC", "DAC")],
                100 * arm["retained90"],
                red["levels"][name]["S"][0],
            )
        write(
            "\n训练折采集与估计。方差一列是经验噪声分布下单帧八对梯度的协方差迹，括号内为冻结该步策略改用均匀挑战者的值。余弦按批次平均。\n"
        )
        header(
            "分配",
            "访问类别数",
            "未访问损失",
            "辨认损失",
            "梯度余弦",
            "方差（同策略均匀）",
            "权重 P99",
            "权重最大值",
        )
        for name, arm in d["arms"].items():
            dg = arm["diagnostics"]
            paired = "paired_estimator_trace" in dg
            row(
                name,
                *[
                    dg[k]
                    for k in (
                        "distinct",
                        "unvisited_loss",
                        "identification_loss",
                        "batch_cosine_mean",
                    )
                ],
                f"{dg['paired_estimator_trace']:.5f} ({dg['uniform_same_policy_trace']:.5f})"
                if paired
                else "—",
                *(dg["weight_p99_max"] if paired else ["—", "—"]),
            )
        write("\n按每组累计读取的评分次数列出的单次 S 曲线\n")
        header("分配", *d["arms"]["iid"]["curve"].keys())
        for name, arm in d["arms"].items():
            row(name, *[v[0] for v in arm["curve"].values()])
        write()
    write("## 筛选和确认噪声交叉，仅反馈诊断\n")
    header("模型", "筛选与确认", "S", "相对全独立 95% 区间", "F", "改选 %")
    for model, d in read("p2/screen").items():
        for name, v in d["levels"].items():
            row(
                model,
                name,
                v["S"][0],
                interval(d["vs_independent"][name]["S"]),
                v["F"][0],
                v["switched"][0],
            )


with (base / "budget-tables.md").open("w") as dest:
    budgets()

for name in ("coverage", "delivery"):
    path = base / (name + ".md")
    if path.exists():
        path.write_text(path.read_text().rstrip() + "\n")
