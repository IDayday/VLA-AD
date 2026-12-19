from pathlib import Path
import json
from jinja2 import Environment, StrictUndefined

D = Path(__file__).resolve().parent


def load(x):
    return json.loads((D / (x + ".json")).read_bytes())


e = Environment(undefined=StrictUndefined, autoescape=True)
e.filters["pct"] = lambda x: f"{100 * x:.2f}%"
e.filters["f"] = lambda x: f"{x:.2f}"
e.filters["ci"] = lambda x: f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"
e.filters["pp"] = lambda x: f"{100 * x[0]:+.2f} [{100 * x[1]:+.2f}, {100 * x[2]:+.2f}]"
rows = [
    ("无控制", "ctrl1", "base"),
    ("只改初噪", "ctrl1", "A"),
    ("只改第 4 步", "ctrl2", "A"),
    ("五步共享偏移", "ctrl2", "B"),
    ("每步显式输入", "ctrl1", "B"),
]
arms = [(name, load(c)[s], load(c).get(s + "-base")) for name, c, s in rows]
html = e.from_string((D / "report.in").read_text()).render(
    e=load("e1"), i=load("inversion"), sweep=load("threshold"), arms=arms
)
(D / "index.html").write_text(html)
