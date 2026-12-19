"""Render P1's descriptive panels from anonymous counts with the standard library."""

from pathlib import Path
from xml.sax.saxutils import escape
import csv

here = Path(__file__).resolve().parent
with (here / "value.csv").open(encoding="utf-8") as file:
    data = list(csv.DictReader(file))


def row(**filters):
    (selected,) = (r for r in data if all(r[k] == str(v) for k, v in filters.items()))
    return {
        k: float(v)
        for k, v in selected.items()
        if k
        in (
            "n",
            "two_F",
            "two_known",
            "yes",
            "visible",
            "state",
            "replan",
            "delta",
            "cost",
            "luck",
        )
        and v
    }


def trial(domain, k, gap):
    return row(domain=domain, observation="reveal", K=k, gap=gap, prior=0.5)


ink, gray, teal, blue, red = "#162f49", "#465f74", "#007c73", "#4169af", "#b64524"
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 792" width="1100" height="792">',
    "<title>P1 事件可判率、信息差和模拟分支的收益</title>",
    '<g font-family="system-ui, Microsoft YaHei, sans-serif">',
]


def rect(x, y, w, h, fill, radius=0):
    svg.append(
        f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h:.3f}" rx="{radius}" fill="{fill}"/>'
    )


def label(x, y, s, color=ink, size=18, bold=False, anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{600 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
    )


rect(0, 0, 1100, 792, "#f1f5f8")
label(32, 47, "P1    哪些备选能在行动前产生收益？", size=28, bold=True)
label(
    32,
    80,
    "左上为四秒日志回放。其余均为受控模拟，等先验，线索可靠性 0.9，重规划需要一拍。",
    gray,
)
for x, y in [(28, 105), (560, 105), (28, 420), (560, 420)]:
    rect(x, y, 512, 295, "#ffffff", 12)
label(50, 144, "自然组  /  车隙判断的样本流失", size=22, bold=True)
f = row(domain="navsim_natural", bank="union", label="event")
for i, (name, key) in enumerate(
    zip(
        ("入组", "两条以上通过", "两条以上可判", "检出不同车隙"),
        ("n", "two_F", "two_known", "yes"),
    )
):
    y = 188 + i * 43
    label(50, y, name)
    rect(198, y - 16, 245, 16, "#eaf0f3")
    rect(198, y - 16, 245 * f[key] / f["n"], 16, teal)
    label(513, y, f"{f[key]:,.0f}", anchor="end", bold=True)
label(50, 368, "仅 6 帧可判，无法估计全部真实分岔的频率。", gray, 17)

label(582, 144, "两类差距  /  恰好截止时，8 条候选", size=22, bold=True)
for x, name in [(582, "模拟任务"), (850, "事后 − 知情"), (1038, "知情 − 可见")]:
    label(x, 188, name, gray, anchor="start" if x == 582 else "end")
domains = [("crossing", "路口"), ("slider", "滑块")]
for i, (domain, name) in enumerate(domains):
    a = trial(domain, 8, 0)
    y = 234 + 44 * i
    label(582, y, name)
    label(850, y, f"{a['luck'] - a['state']:+.5f}", blue, 20, True, "end")
    label(1038, y, f"{a['state'] - a['visible']:+.5f}", teal, 20, True, "end")
label(582, 329, "事后取最高分，知情组按隐藏状态选取后留出估值。", gray, 17)
label(582, 366, "可见组只获得有误差的线索。表内未扣候选成本。", gray, 17)

label(50, 460, "线索时机  /  2 条候选的净增益", size=22, bold=True)
for i, (domain, name) in enumerate(domains):
    label(230 + 150 * i, 500, name, [teal, blue][i], bold=True)
for j, (gap, when) in enumerate([(1, "早一拍"), (0, "恰好截止"), (-1, "晚一拍")]):
    y = 546 + 43 * j
    label(50, y, when)
    for i, (domain, _) in enumerate(domains):
        val = trial(domain, 2, gap)["delta"]
        label(
            230 + 150 * i,
            y,
            f"{val:+.4f}",
            red if val < 0 else [teal, blue][i],
            20,
            True,
        )
label(50, 685, "只有线索恰好赶上分支切换时，两种策略可见信息不同。", gray, 16)

label(582, 460, "扣除成本  /  路口，恰好截止", size=22, bold=True)
for x, name in [
    (582, "候选数"),
    (795, "可见 − 重规划"),
    (903, "成本"),
    (1042, "净增益"),
]:
    label(x, 507, name, gray, 17, anchor="start" if x == 582 else "end")
for i, k in enumerate((1, 2, 4, 8)):
    a = trial("crossing", k, 0)
    y = 550 + 41 * i
    label(585, y, k)
    label(795, y, f"{a['visible'] - a['replan']:+.4f}", anchor="end")
    label(903, y, f"{a['cost']:.3f}", anchor="end")
    label(
        1042, y, f"{a['delta']:+.4f}", teal if a["delta"] >= 0 else red, 19, True, "end"
    )
label(
    32,
    759,
    "每域一个几何初态，128 组扰动。净增益 = 可见组收益 − 延迟重规划收益 − 0.005 × 额外候选数。",
    gray,
    18,
)
svg.append("</g></svg>")
print("\n".join(svg))
