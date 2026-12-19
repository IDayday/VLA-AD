"""A finite-grid miss is censored. Count overlap with early/late and midpoint repairs."""

from analyze_grid import *
from compare_ic import power


def extra(tag):
    r, a, z, c, e = collect(tag)
    n = len(r)
    stash = np.load(X / f"field_{tag}.npz")
    A0, F0, M = [stash[k] for k in ("A", "F", "eligible")]
    base = (A0 & F0).any(-1)
    raw = A0.any(-1)
    t = fields(a["t"])

    def layout(a):
        return a.transpose(0, 4, 3, 1, 2)

    def check(p, s):
        meet = (abs(fields(p) - t[:, None, None, None]) <= [0.75, 1.5, 0.75]).all(-1)
        return layout(d.ok(s) & meet).any(-1)

    mid = check(z["p"][2], z["score"][2])
    schedule = load(X / "schedule" / tag, r, ("score", "p"))
    joint = check(
        schedule["p"].reshape(n, 4, 16, 3, 4, 8, 3),
        schedule["score"].reshape(n, 4, 16, 3, 4, 7),
    )
    count = lambda v: int(v[M].sum())
    result = {}
    for label, mask in [("conflict", ~base & raw), ("miss", ~raw), ("success", base)]:
        result[label] = dict(
            n=count(mask),
            midpoint=count(mask & mid),
            schedule=count(mask & joint),
            both=count(mask & joint & mid),
            schedule_only=count(mask & joint & ~mid),
        )
    if tag == "test":
        stream = get(X / "grid_cal.json")["log_sums"]
        chosen = np.array([n for n, g in stream if n])
        diff = np.array([g / n for n, g in stream if n])
        result["calibration_power"] = power(diff, chosen, 0.02)
    dump(X / f"refine_{tag}.json", result)
    print(tag, result)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        extra(tag)
