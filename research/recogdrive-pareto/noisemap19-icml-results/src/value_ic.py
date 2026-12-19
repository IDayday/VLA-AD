"""Finite observation benchmark, paired state continuations and library audit."""

from split_ic import *
from data19 import bootstrap, logs
import itertools, time


def frequency():
    e = {e["idx"]: e for f in (X / "events").glob("*.json") for e in get(f)}
    assert len(e) == 1250
    res = []
    for cohort in ("natural", "turn"):
        rr = get(X / "samples.json")[cohort]
        g = logs(rr)[1]
        n = len(rr)
        for source in ("nav", "sta", "union"):
            for event in ("corridor", "event", "order"):
                a = []
                for r in rr:
                    z = e[r["idx"]]
                    cut = int(z["n"][0])
                    sl = {
                        "nav": slice(None, cut),
                        "sta": slice(cut, None),
                        "union": slice(None),
                    }[source]
                    ok = np.array(z.get("F", []), bool)[sl]
                    lab = np.array(z.get(event, []))[sl][ok]
                    lane = np.array(z.get("corridor", []))[sl][ok]
                    valid = lab >= 0
                    distinct = len(set(lab[valid])) >= 2
                    if event == "order":
                        distinct = any(
                            len(set(lab[(lane == l) & valid])) >= 2
                            for l in set(lane[valid])
                        )
                    a.append(
                        (
                            len(ok),
                            sum(ok),
                            sum(ok) >= 2,
                            sum(valid) >= 2,
                            distinct,
                            len(lab) > 1 and valid.all(),
                        )
                    )
                m = np.array(a)
                c = m.sum(0)
                res.append(
                    dict(
                        domain="navsim_" + cohort,
                        bank=source,
                        label=event,
                        window=4,
                        n=n,
                        groups=len(set(g)),
                        K=int(c[0]),
                        F=int(c[1]),
                        two_F=int(c[2]),
                        two_known=int(c[3]),
                        yes=int(c[4]),
                        fully_labeled=int(c[5]),
                        unknown_upper=int(n - c[5] + sum(m[:, 4] * m[:, 5])),
                        worlds=1,
                        replays=1,
                        observation="log replay",
                        estimator="library screen",
                    )
                )
    return res


def analytical():
    rows = []
    for k, q, gap in itertools.product(
        [1, 2, 4, 8], [0.5, 0.65, 0.75, 0.9, 1.0], [-1, 0, 1]
    ):
        obs = q if gap >= 0 and k > 1 else 0.5
        # Repeated left/right actions give no further information.
        rows.append(
            dict(
                domain="binary",
                n=2,
                K=k,
                q=q,
                gap=gap,
                worlds=2,
                replays=1,
                luck=1 if k > 1 else 0.5,
                state=1 if k > 1 else 0.5,
                visible=obs,
                robust=0.75,
                delta=obs - 0.75,
                observation="precommit",
                estimator="exact",
            )
        )
    return rows


def simulate(domain, w, u, eps):
    # Occluded crossing. Identical early approach. Two hidden response modes.
    if domain == "crossing":
        x = 18.0
        y = 15.0
        v = 7.0
        other = 6.0
        hit = False
        for step in range(35):
            dv = 0 if step < 5 else (u * 2.6 if step < 19 else 0.9)
            do = (
                0
                if step < 5
                else (
                    2.1 * w
                    - 0.25 * (other - 6.0)
                    - (1.8 if w < 0 and x < 10 and x > -3 else 0)
                )
            )
            v = np.clip(v + 0.1 * (dv + 0.3 * eps[step]), 0.3, 12.0)
            other = np.clip(other + 0.1 * (do + 0.25 * eps[step + 35]), 0.3, 12.0)
            x -= 0.1 * v
            y -= 0.1 * other
            hit = hit or (abs(x) < 2.6 and abs(y) < 2.6)
        return float(not hit) * min(1, (18 - x) / 24)
    # Force-limited slider with two surfaces. Friction is hidden until contact.
    x = v = 0.0
    for step in range(35):
        force = 1.5 + 0.95 * u if 5 <= step < 20 else 0.0
        v = max(0.0, v + 0.1 * (force - (0.85 + 0.45 * w) + 0.05 * eps[step]))
        x += v * 0.1
    return max(0.0, 1 - abs(x - 1.4) / 1.4)


def controlled():
    rng = np.random.default_rng(56913)
    rows = []
    for domain in ("crossing", "slider"):
        # 128 initial exogenous noise tapes. First five steps identical across worlds.
        # Continuation disturbances start only after the shared prefix.
        arms = np.array([-1, 1, -0.5, 0.5, -0.75, 0.75, -0.25, 0.25])
        eps = rng.normal(size=(128, 2, 16, 70))
        eps[..., :5] = 0
        eps[..., 35:40] = 0

        def batch(w, u):
            noise = eps[:, (w + 1) // 2]
            if domain == "crossing":
                x = 18.0
                y = 15.0
                v = 7.0
                o = 6.0
                hit = False
                for t in range(35):
                    dv = 0 if t < 5 else (u * 2.6 if t < 19 else 0.9)
                    do = (
                        0
                        if t < 5
                        else 2.1 * w
                        - 0.25 * (o - 6.0)
                        - 1.8 * ((w < 0) & (x < 10) & (x > -3))
                    )
                    v = np.clip(v + 0.1 * (dv + 0.3 * noise[..., t]), 0.3, 12.0)
                    o = np.clip(o + 0.1 * (do + 0.25 * noise[..., t + 35]), 0.3, 12.0)
                    x = x - 0.1 * v
                    y = y - 0.1 * o
                    hit = hit | ((abs(x) < 2.6) & (abs(y) < 2.6))
                ret = (~hit) * np.minimum(1, (18 - x) / 24)
            else:
                x = v = 0.0
                for t in range(35):
                    force = 1.5 + 0.95 * u if 5 <= t < 20 else 0.0
                    v = np.maximum(
                        0, v + 0.1 * (force - (0.85 + 0.45 * w) + 0.05 * noise[..., t])
                    )
                    x = x + v * 0.1
                ret = np.maximum(0, 1 - abs(x - 1.4) / 1.4)
            assert abs(simulate(domain, w, u, noise[0, 0]) - ret[0, 0]) < 1e-12
            return ret

        y = np.stack([np.stack([batch(w, u) for u in arms], -1) for w in [-1, 1]], 1)
        # Two separate eight-repeat pools. Same disturbance tape across candidates.
        for k, edit, gap, prior in itertools.product(
            [1, 2, 4, 8], ["none", "sham", "reveal"], [-1, 0, 1], [0.25, 0.5, 0.75]
        ):
            pm = np.array([1 - prior, prior])
            train = y[:, :, :8, :k].mean(2)
            test = y[:, :, 8:, :k].mean(2)
            val = lambda rule: np.take_along_axis(test, rule[..., None], 2)[..., 0]
            priv = (val(train.argmax(-1)) @ pm).mean()
            single = (val(y[:, :, 0, :k].argmax(-1)) @ pm).mean()
            luck = (y[:, :, 8:, :k].max(-1).mean(2) @ pm).mean()

            # At the deadline, branches are ready. Direct replanning takes one tick.
            def evaluate(q):
                matrix = np.array([[q, 1 - q], [1 - q, q]]) * pm[:, None]
                value = np.zeros(len(y))
                for weight in matrix.T:
                    a = (train * weight[None, :, None]).sum(1).argmax(1)
                    value += val(np.repeat(a[:, None], 2, 1)) @ weight
                return value

            q = 0.9 if edit == "reveal" else 0.5
            branch = evaluate(q if gap >= 0 else 0.5)
            repl = evaluate(q if gap >= 1 else 0.5)
            cost = 0.005 * (k - 1)
            diff = branch - cost - repl
            rows.append(
                dict(
                    domain=domain,
                    n=128,
                    K=k,
                    worlds=2,
                    replays=16,
                    observation=edit,
                    gap=gap,
                    q=q,
                    prior=prior,
                    luck=luck,
                    single=single,
                    state=priv,
                    visible=branch.mean(),
                    replan=repl.mean(),
                    cost=cost,
                    delta=diff.mean(),
                    lo=np.quantile(diff, 0.025),
                    hi=np.quantile(diff, 0.975),
                    estimator="eight fit eight score, tape dispersion",
                )
            )
    return rows


if __name__ == "__main__":
    start = time.monotonic()
    z = frequency() + analytical() + controlled()
    dump(X / "value.json", z)
    print(len(z), time.monotonic() - start)
    for a in z:
        if (
            a.get("gap") == 0
            and a.get("prior") == 0.5
            and a["K"] == 2
            and a.get("observation") == "reveal"
        ):
            print(a)
