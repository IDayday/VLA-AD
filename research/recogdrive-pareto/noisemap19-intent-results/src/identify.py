"""Finite feedback. The selected arm is evaluated on independent paired actions."""

from common19 import *
from antithetic import basis, positions, draws, spec, couples
from retime import dist

levels = (64, 256, 1024)
D = basis()
suffix = ""
if "--unique" in sys.argv:
    # Audit correction. Two signed coordinate slots occurred twice in the 64-slot table.
    # Replace the second occurrence with independent directions, without touching the feedback.
    duplicates = np.where(np.tril(D @ D.T > 0.999999, -1))[0]
    assert duplicates.tolist() == [28, 51]
    r = np.random.default_rng(59076 + 1).normal(size=(2, 24))
    D[duplicates] = r / np.linalg.norm(r, axis=1, keepdims=True)
    assert len(np.unique(D, axis=0)) == 64
    suffix = "_unique"


def inputs(robot, tag):
    if robot:
        with np.load(W / (tag + "_robot.npz")) as b:
            ids = b["ids"]
            raw = np.stack([draws(i, tag)[:, 0, :, 0, 0] for i in ids])
            z = b["a"]
            rr = [dict(log=f"{i}_0_0") for i in ids]
            yield 0, rr, raw, z[..., 0], z[..., 1], z[..., 1]
    else:
        cohort = dict(
            pilotpairs="pilot", dictionary="fit", reference="cal", assessment="eval"
        )[tag]
        rr = samples[cohort]
        a = load(W / tag, rr, "raw", "score", "xy", "v")
        _, s, n = spec[tag]
        sh = (len(rr), s, 2, n, 5)
        f = ok(a["score"]).reshape(sh)
        y = dist(a["xy"]).reshape(sh)
        err = np.abs(y - a["v"][:, None, None, None, None] * 4)
        event = (err <= 0.8) & f
        score = f * np.exp(-err / 3)
        for i, j in enumerate(positions):
            raw = a["raw"][:, :, i, :, j]
            yield j, rr, raw, event[:, :, i].astype(float), score[:, :, i], y[:, :, i]


def records(t):
    return {j: (r, x, e, y, a) for j, r, x, e, y, a in t}


def matrix(unit, seed, negative, count):
    rr, z, b, y, x = unit
    n = z.shape[2]
    # Use whole scenes. Budget multiples of two in the training pool.
    if count is None:
        count = len(rr) * n
    assert count % n == 0 and count <= len(rr) * n
    rng = np.random.default_rng(53910 + seed)
    ix = (
        rng.permutation(len(rr))[: count // n]
        if len(rr) * n != count
        else np.arange(len(rr))
    )
    proj = z[ix, seed].reshape(count, -1) @ D.T
    sign = np.sign(proj)
    assert (sign != 0).all()

    def delta(a):
        return (a[ix, seed, :, 0] - a[ix, seed, :, negative]).reshape(-1, 1)

    return delta(b), delta(y), delta(x), sign, proj


def summarize(domain, j, train, val, test, pilot):
    rows = []
    diag = []
    summary = {}
    rr = test[0]
    ref = matrix(val, 0, 1, None)
    refscore = (0.25 * ref[0] * ref[3]).mean(0)
    # Rao-Blackwell estimate integrates the sign coin, independent of the selected arm.
    b, r, _, sig, _ = matrix(test, 0, 1, None)
    roll = 0.25 * b * sig
    perf = 0.25 * r * sig
    # Execute sign matching by choosing one side before reading either return.
    coin = np.random.default_rng(98042).random((len(b), 1))
    sampled = b * (np.where(coin < 0.75, sig, -sig) - 1) * 0.5

    def extend(a):
        return np.column_stack([np.zeros(len(a)), a])

    def byscene(a):
        return extend(a).reshape(len(rr), -1, 65).mean(1)

    result, cont, single = map(byscene, [roll, perf, sampled])

    def winner(y):
        return int(1 + np.argmax(y)) if y.max() > 0 else 0

    def fit(s, i, n, d):
        db, dr, dx, q, t = matrix(train, s, i + 1, n)
        m = 0.25 * db * q
        gain = m.mean(0)
        # Cluster pairs sharing a frame when estimating uncertainty.
        group = m.reshape(-1, 2, 64).mean(1)
        err = group.std(0, ddof=1) / np.sqrt(len(group))
        votes = gain - err
        keep = slice(0, d)
        rng = np.random.default_rng(3045 + s)
        money = rng.random((n, 1)) < 0.75
        # Estimate an arm by sampling its sign, compared with the first side.
        short = (db * (np.where(money, q, -q) - 1) * 0.5).mean(0)
        energy = np.abs(t)
        sensitivity = (abs(dx) * energy).mean(0)
        variance = ((dr**2) * energy).mean(0)
        order = lambda v: int(1 + v[keep].argmax()) if v[keep].max() > 0 else 0
        choices = dict(
            direct=order(gain),
            aware=order(votes),
            short=order(short),
            ridge=order((db * t).mean(0)),
            sensitivity=order(sensitivity),
            variance=order(variance),
            uniform=int(rng.integers(d + 1)),
            zero=0,
            reference=order(refscore),
        )
        if n == 1024 and d == 64:
            # Divide by source log to avoid duplicate scenes in split products.
            gs = (
                np.unique(list(map(groupkey, train[0])), return_inverse=True)[1].ravel()
                % 2
            )
            for obj, v in [("event", db), ("continuous", dr)]:
                u = v * q
                sq = u.reshape(-1, 2, 64).mean(1)
                proxy = sq[gs == 0].mean(0) * sq[gs == 1].mean(0)
                for k in range(64):
                    diag.append(
                        dict(
                            domain=domain,
                            location=j,
                            seed=s,
                            coupling=couples[i],
                            direction=k + 1,
                            objective=obj,
                            mean=u[:, k].mean(),
                            second=(u[:, k] ** 2).mean(),
                            cross_product=proxy[k],
                            heldout=(result if obj == "event" else cont)[
                                :, k + 1
                            ].mean(),
                        )
                    )
        return choices, (db**2).mean(), gain[keep].max()

    summary["prior"] = test[2][..., 0].mean()
    summary["directions"] = result.mean(0)
    summary["reference_scores"] = refscore
    summary["pilot_omega"] = [
        (matrix(pilot, 0, i, None)[0] ** 2).mean() for i in range(1, 5)
    ]
    for d in (8, 64):
        for n in levels:
            for i, name in enumerate(couples):
                selections = [fit(s, i, n, d) for s in range(3)]
                y = {}
                for method in selections[0][0]:
                    choice = [v[0][method] for v in selections]
                    y[method] = result[:, choice]
                    rows.append(
                        dict(
                            domain=domain,
                            position=j,
                            dimension=d,
                            pairs=n,
                            coupling=name,
                            method=method,
                            omega=np.mean([v[1] for v in selections]),
                            directions=choice,
                            base=summary["prior"],
                            gain=y[method].mean(),
                            seed_gains=y[method].mean(0),
                            sampled_gain=single[:, choice].mean(),
                            continuous_gain=cont[:, choice].mean(),
                            abstain=choice.count(0),
                            reference_hit=sum(
                                a == v[0]["reference"]
                                for a, v in zip(choice, selections)
                            ),
                        )
                    )
                if d == 64 and n == 256:
                    summary[name] = dict(
                        contrast=pool(rr, y["aware"] - y["direct"]),
                        direct=pool(rr, y["direct"]),
                        aware=pool(rr, y["aware"]),
                        reference=pool(rr, y["reference"]),
                        short=pool(rr, y["short"]),
                    )
                    if i == 0:
                        shared = y
                    if i == 1:
                        summary["shared_minus_independent"] = pool(
                            rr, shared["direct"] - y["direct"]
                        )
    return rows, diag, summary


def groupkey(r):
    return group(r)


def work():
    curves = []
    vectors = []
    output = {}
    for robot in [False, True]:
        a, b, c, d = [
            records(inputs(robot, tag))
            for tag in ("dictionary", "reference", "assessment", "pilotpairs")
        ]
        name = "push" if robot else "C2"
        for j in a:
            r, v, summary = summarize(name, j, a[j], b[j], c[j], d[j])
            curves += r
            vectors += v
            output[name + str(j)] = summary
            print(
                name,
                j,
                summary["prior"],
                summary["pilot_omega"],
                [(m, summary["shared"][m]["mean"]) for m in summary["shared"]],
                flush=True,
            )
    csvwrite(W / f"curves{suffix}.csv", curves)
    csvwrite(W / f"moments{suffix}.csv", vectors)
    put(W / f"identification{suffix}.json", output)


if __name__ == "__main__":
    work()
