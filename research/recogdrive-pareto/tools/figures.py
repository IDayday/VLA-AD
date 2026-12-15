"""Vector figures generated from the reviewed tables. No remote fonts or scripts."""

from pathlib import Path
from html import escape
import csv
import json
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parents[1]


def read(file):
    with (BASE / "results" / file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


ink = "#112e42"
muted = "#506677"
teal = "#007d73"
blue = "#2855b1"
ochre = "#af5712"
grid = "#dfe8ed"


def begin(h, title, note):
    global pieces
    pieces = [
        f'<svg width="980" height="{h}" viewBox="0 0 980 {h}" xmlns="http://www.w3.org/2000/svg" role="img"><title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>'
    ]
    text(34, 40, title, 24, ink, "start", 700)
    text(34, 70, note, 15, muted)


def text(x, y, s, size=16, color=ink, anchor="start", bold=400):
    pieces.append(
        f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{bold}">{escape(str(s))}</text>'
    )


def line(x, y, x1, y1, color=grid, weight=1):
    pieces.append(
        f'<line x1="{x1}" y1="{y1}" x2="{x}" y2="{y}" stroke="{color}" stroke-width="{weight}"/>'
    )


def dot(x, y, c, r=4):
    pieces.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')


def end(name):
    s = "\n".join(pieces + ["</svg>"])
    ET.fromstring(s)
    (BASE / "figures" / (name + ".svg")).write_text(s + "\n")


begin(
    480,
    "Navtest V1  /  Joint training",
    "Each dot is a full evaluation on the same 12,146 scenarios. The horizontal axis excludes prior RL.",
)
x = lambda t: 85 + 820 * t / 11500
y = lambda v: 398 - 53 * (v - 87)
for i in range(87, 93):
    line(85, y(i), 920, y(i))
    text(68, y(i) + 5, i, 14, muted, "end")
for t in range(0, 11001, 2000):
    text(x(t), 423, f"{t:,}", 14, muted, "middle")
for r, c, l, start in [
    ("C2", teal, "C2  /  15,000 prior RL steps", 100),
    ("E170", blue, "E170  /  direct from imitation learning", 479),
]:
    points = [
        (float(d["joint"]), float(d["PDMS"]))
        for d in read("joint.csv")
        if d["route"] == r
    ]
    line(start, 100, start + 35, 100, c, 3)
    text(start + 44, 105, l, 15, c)
    for (a, b), (p, q) in zip(points, points[1:]):
        line(x(a), y(b), x(p), y(q), c, 2.3)
    for t, v in points:
        dot(x(t), y(v), c)
    a, b = max(points, key=lambda z: z[1])
    dot(x(a), y(b), c, 6)
    text(x(a), y(b) - 14, f"{b:.4f}", 15, c, "middle", 700)
text(495, 460, "Joint updates", 15, muted, "middle")
text(42, 107, "PDMS", 13, muted)
end("joint")
begin(
    423,
    "Independent effects of two local learning signals",
    "C2 at 15,000 prior RL steps. Mean paired difference over three head seeds. Intervals resample 44 driving logs.",
)
x = lambda t: 530 + 1490 * t
for i in [-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15]:
    line(x(i), 99, x(i), 345, ink if i == 0 else grid, 1.3)
    text(x(i), 373, f"{i:+.2f}" if i else "0", 14, muted, "middle")
a = {z["contrast"]: z for z in read("effects.csv") if z["group"] == "mean_of_3"}
for j, n in enumerate([8192, 32768]):
    for i, (m, label) in enumerate(
        [("reserve", "Safety margin"), ("boundary", "One pair"), ("joint", "Both")]
    ):
        r = a[f"{n}/{m}"]
        c = [blue, teal][j]
        yy = 121 + 128 * j + 37 * i
        text(30, yy + 6, f"{n:,}  /  {label}", 16, c)
        v, l, u = [float(r[k]) for k in ("PDMS", "lo_PDMS", "hi_PDMS")]
        line(x(l), yy, x(u), yy, c, 3)
        for k in [l, u]:
            line(x(k), yy - 6, x(k), yy + 6, c, 2)
        dot(x(v), yy, c, 6)
        text(924, yy + 5, f"{v:+.4f}", 16, c, "end", 600)
text(516, 405, "PDMS change vs. same-seed control head", 15, muted, "middle")
end("effects")
begin(
    393,
    "What does a matched pair teach the planner?",
    "512 training scenes, 2,048 comparisons. All three samplers use the same relative preference rule.",
)
v = json.loads((BASE / "results/probe.json").read_text())["out"]
for i, (key, label) in enumerate(
    [("draw", "Redraw"), ("reflect", "Reflection"), ("near_all", "Time split")]
):
    r = v["relative " + key]["counts"]
    y = 147 + 74 * i
    text(37, y + 6, label, 17, ink, "start", 600)
    for x0, l, c in [(216, "progress", teal), (597, "flip", blue)]:
        z = r[l]
        if not i:
            text(
                x0,
                111,
                {"progress": "Progress pairs", "flip": "Constraint contrasts"}[l],
                16,
                c,
                "start",
                600,
            )
        line(x0, y, x0 + z * 0.53, y, c, 21)
        text(x0 + z * 0.53 + 11, y + 5, z, 15, ink)
text(
    37,
    351,
    "Progress pairs compare two admissible actions. Constraint contrasts compare one admissible action",
    15,
    muted,
)
text(
    37,
    374,
    "with one failed action. The counts describe training signals, not changes in test performance.",
    15,
    muted,
)
end("exploration")
begin(
    361,
    "Opportunity and risk can coexist within one scene",
    "C2 at 15,000 prior RL steps. Positive offsets along the original heading, measured by simulation.",
)
for j, (label, k, c) in enumerate(
    [
        ("Held out from fitting the local head", "scenes", ink),
        ("Original plan passes all checks", "admissible", blue),
        ("At least one useful advance", "progress_opportunity", teal),
        ("Larger advance also fails a check", "opportunity_then_violation", ochre),
    ]
):
    row = next(
        a
        for a in read("motivation.csv")
        if a["model"] == "C2_15000" and float(a["EP_threshold"]) == 0.02
    )
    z = int(row[k])
    y = 123 + 56 * j
    text(34, y + 6, label, 17, c)
    line(415, y, 415 + z * 0.21, y, c, 26)
    text(434 + z * 0.21, y + 5, f"{z:,}", 16, c, "start", 600)
text(
    34,
    344,
    "Nested sets. A useful advance improves EP by at least 0.02 and PDMS by more than 0.003 on the unit scale.",
    14,
    muted,
)
end("opportunity")
