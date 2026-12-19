"""Collect all available strict and DriveSTA candidates before V1 reassessment."""

from split_ic import *
import time

start = time.monotonic()
sets = get(X / "samples.json")
draw = sets["natural"] + sets["turn"]
order = list(dict.fromkeys(r["idx"] for r in draw))
code = Path(os.environ["K"]).parent / "code/noisemap19/cohort.py"
s = code.read_text()
s = (
    s[: s.index("rng = np.random")]
    + s[s.index("wanted = set") : s.index("sta = combine")]
)
s = s.replace("D = Path(__file__).resolve().parent\nR = D.parent", "R=bank")
s = s.replace(">= 2", ">= 1")
ctx = dict(bank=bank, order=order)
exec(compile(s, str(code), "exec"), ctx)
sta = ctx["combine"](ctx["bank"], sorted(set(i // 128 * 128 for i in order)))
nav = ctx["combine"](ctx["full"], sorted(set(ctx["seg"][i] for i in order)))
data = {}
for i in order:
    z = []
    for q in (nav, sta):
        z.append(q[i][0] if i in q else np.zeros((0, 8, 3), "f"))
    data[str(i)] = np.concatenate(z)
    data["n" + str(i)] = np.array([len(v) for v in z])
np.savez(X / "library.npz", **data)
print(
    len(order),
    len(nav),
    len(sta),
    sum(len(data[str(i)]) for i in order),
    time.monotonic() - start,
)
