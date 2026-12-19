"""Public paired differences with source-log intervals, using history.json only."""
import json, math, sys
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement as el, ElementTree


def render(folder):
    history = json.loads((folder / "history.json").read_text())
    epochs = sorted(history, key=int)
    metrics = [
        ("PDMS", "自主单轨 PDMS"),
        ("progress", "单轨进度"),
        ("F", "单轨通过 F"),
        ("F_and_PDMS_atleast80", "单轨通过 F 且 ≥80"),
        ("both_correct", "双命中"),
        ("stable_pair", "稳定双命中"),
        ("correct_F_80", "同请求命中且 F、≥80"),
    ]

    def data(k, e):
        return history[e]["natural"]["high_minus_full"][k]

    bound = max(
        20,
        5
        * math.ceil(
            max(
                abs(100 * data(k, e)[a])
                for k, _ in metrics
                for e in epochs
                for a in ["low", "high"]
            )
            / 5
        ),
    )
    span = 32 + 29 * len(epochs)
    h = 143 + span * len(metrics) + 75
    svg = Element(
        "svg",
        dict(
            xmlns="http://www.w3.org/2000/svg",
            width="1120",
            height=str(h),
            viewBox=f"0 0 1120 {h}",
            role="img",
        ),
    )
    el(svg, "title").text = "高分库减全量库的配对变化"
    el(svg, "desc").text = "自然复测，负值在左，正值在右。每行显示第几轮、估计值和配对区间。"

    def add(tag, **options):
        return el(svg, tag, {k.replace("_", "-"): str(v) for k, v in options.items()})

    def text(x, y, t, size=17, color="#30465e", bold=400, anchor="start"):
        add(
            "text",
            x=x,
            y=y,
            fill=color,
            font_family="system-ui, sans-serif",
            font_size=size,
            font_weight=bold,
            text_anchor=anchor,
        ).text = str(t)

    def X(v):
        return round(552 + v * 274 / bound, 2)

    def line(x, y, a, b, c, w=1):
        add(
            "line",
            x1=x,
            x2=a,
            y1=y,
            y2=b,
            stroke=c,
            stroke_width=w,
            stroke_linecap="round",
        )

    add("rect", width=1120, height=h, fill="#ffffff")
    text(26, 43, "高分子集对 D0 的影响", 29, "#0b2946", 680)
    text(26, 77, "同样的训练步数和复测场景  ·  高分组减全量组  ·  点为均值，横线为配对 95% 区间", 18)
    for i, (k, title) in enumerate(metrics):
        y = 131 + i * span
        if i % 2 == 0:
            add("rect", x=11, y=y, width=1098, height=span, rx=7, fill="#f3f7fa")
    text(27, 116, "自然复测", 16)
    text(212, 116, "轮次", 16, anchor="middle")
    text(853, 116, "变化及区间", 16)
    for tick in range(-bound, bound + 1, 5):
        if tick % 10:
            continue
        text(X(tick), 116, f"{tick:+}" if tick else "0", 16, anchor="middle")
        line(
            X(tick),
            130,
            X(tick),
            h - 88,
            "#8496a8" if tick == 0 else "#d2dde5",
            2 if tick == 0 else 1,
        )
    for i, (k, title) in enumerate(metrics):
        y = 131 + i * span
        text(25, y + span / 2 + 6, title, 16, "#112f4d", 600)
        for j, e in enumerate(epochs):
            py = y + 29 + j * 29
            row = data(k, e)
            est, lo, hi = [row[a] * 100 for a in ["estimate", "low", "high"]]
            c = "#075882" if e == epochs[-1] else "#637c90"
            weight = 660 if e == epochs[-1] else 400
            text(213, py + 6, e, 16, c, weight, "middle")
            line(X(lo), py, X(hi), py, c, 2.6)
            for xx in [X(lo), X(hi)]:
                line(xx, py - 5, xx, py + 5, c, 1.8)
            add(
                "circle",
                cx=X(est),
                cy=py,
                r=6,
                fill=c,
                stroke="#ffffff",
                stroke_width=1,
            )
            text(850, py + 6, f"{est:+.2f}   [{lo:+.2f}, {hi:+.2f}]", 16, c, weight)
    text(26, h - 45, "各指标越高越好。PDMS 和进度按百分制计，其余为百分点。深色为最新轮次。", 16)
    text(26, h - 18, "自然组共 256 帧，按来源日志等权。每项采用相应有效日志配对重抽 10,000 次。仅种子 19。", 16)
    ElementTree(svg).write(
        folder / "paired.svg", encoding="utf-8", xml_declaration=True
    )


if __name__ == "__main__":
    render(Path(sys.argv[1]))
