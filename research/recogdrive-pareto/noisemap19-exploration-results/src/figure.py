"""Build both axes from the released all-frame table, using three equally weighted seeds."""
from pathlib import Path
import csv
from statistics import mean

root = Path(__file__).resolve().parents[1]
with (root / "learning.csv").open() as f:
    data = [
        r for r in csv.DictReader(f) if r["fold"] == "hold" and r["population"] == "all"
    ]
lines = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="392" viewBox="0 0 960 392" role="img" aria-label="复测单轨 PDMS 和五项通过率随训练轮次的变化">',
    '<rect width="960" height="392" fill="#f8fafc"/>',
    '<g font-family="sans-serif" fill="#172e43">',
]


def label(x, y, t, size=14, style="middle"):
    lines.append(
        f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{style}">{t}</text>'
    )


def draw(x, y, u, v, colour, w=1, dash=""):
    lines.append(
        f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{colour}" stroke-width="{w}" {dash}/>'
    )


def get(arm, t, k):
    a = [float(r[k]) for r in data if int(r["step"]) == t and r["arm"] == arm]
    assert len(a) == 3
    return mean(a) * 100


arms = [
    ("native", "原生池", "#286da1"),
    ("within", "已有时机", "#b55300"),
    ("union", "并集", "#007862"),
    ("shuffle", "置换", "#8865ac"),
    ("frozen", "冻结", "#364456"),
]
label(38, 34, "标准输入单轨复测", 21, "start")
label(922, 33, "64 个日志 · 256 帧 · 3 个种子均值", 15, "end")
for j, (arm, title, c) in enumerate(arms):
    x = 70 + 175 * j
    draw(x, 68, x + 28, 68, c, 3, 'stroke-dasharray="5 4"' if j == 4 else "")
    label(x + 38, 73, title, 15, "start")
for x0, k, title, lo, hi, step in [
    (66, "PDMS", "PDMS（百分制）", 89, 95, 1),
    (537, "F", "五项通过率（%）", 86, 98, 2),
]:
    label(x0, 111, title, 16, "start")
    X = lambda x: x0 + 23 * x
    Y = lambda y: 321 - (y - lo) * 189 / (hi - lo)
    for y in range(lo, hi + 1, step):
        draw(x0, Y(y), X(16), Y(y), "#cbd7e3")
        label(x0 - 12, Y(y) + 5, y, 13, "end")
    for x in [0, 1, 2, 4, 8, 12, 16]:
        label(X(x), 344, x)
    label(X(8), 374, "训练轮次")
    for a, _, c in arms:
        if a == "frozen":
            y = Y(get("native", 0, k))
            draw(x0, y, X(16), y, c, 2, 'stroke-dasharray="5 4"')
            continue
        pts = [(X(t), Y(get(a, t, k))) for t in [0, 1, 2, 4, 8, 12, 16]]
        assert all(127 <= y <= 325 for x, y in pts)
        for (x, y), (u, v) in zip(pts, pts[1:]):
            draw(x, y, u, v, c, 2.4)
        for x, y in pts:
            lines.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{c}"/>')
lines.append("</g></svg>")
(root / "learning.svg").write_text("\n".join(lines) + "\n")
