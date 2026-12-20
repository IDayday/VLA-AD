"""Frozen P1 models. F decomposition, disjoint-key request selection and one extra query."""
from pathlib import Path
import argparse, os, json
import numpy as np
from compare import root, group, intervals


def estimate(x, logs, valid=None):
    if valid is None:
        valid = np.ones_like(logs, dtype=bool)
    if not valid.any():
        return {}
    keys = np.unique(logs[valid])
    return intervals(
        {
            k: {g: float(v[(logs == g) & valid].mean()) for g in keys}
            for k, v in x.items()
        }
    )


def metrics(d, use):
    y = d["y"][use]
    score = d["score"][use]
    ok = d["F"][use].astype(bool)
    assert np.array_equal(ok, (score[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    np.testing.assert_allclose(
        score[..., 0],
        score[..., 1]
        * score[..., 2]
        * (5 * score[..., 3] + 5 * score[..., 4] + 2 * score[..., 5])
        / 12,
        atol=1.0e-6,
    )
    return dict(
        PDMS=score[..., 0],
        F=ok.astype(float),
        R=ok * score[..., 0],
        NC=score[..., 1],
        DAC=score[..., 2],
        progress=score[..., 3],
        good80=ok * (score[..., 0] >= 0.8),
        slow=y == 0,
    )


def pick(values, pi):
    # Highest utility, then highest observation probability, then first identifier.
    key = np.where(values == values.max(-1, keepdims=True), pi, -1.0)
    return key.argmax(-1)


def collect(model, ref, turn):
    for k in ["row", "fold", "turn"]:
        np.testing.assert_array_equal(model[k], ref[k])
    use = (model["fold"] == 2) & (model["turn"] == turn)
    r = model["row"][use]
    n = len(r)
    assert n == (256, 64)[turn] and len(np.unique(r)) == n
    logs = group[r]
    idx = np.arange(n)[:, None]
    pi = model["pi"][use]
    np.testing.assert_allclose(pi.sum(-1), 1.0, atol=2.0e-6)
    top = np.argsort(-pi, axis=-1, kind="stable")
    km = np.arange(2)
    a, b = metrics(model, use), metrics(ref, use)
    assert a["R"].shape == (n, 145) and b["R"].shape == (n, 81)

    def split(x):
        return x[:, :16].reshape(n, 2, 8)

    for k in b:
        q = split(b[k])
        np.testing.assert_allclose(q, np.repeat(q[:, :, :1], 8, axis=2), atol=1.0e-7)
    score = split(a["R"])
    feedback = a["R"][:, 81:].reshape(n, 8, 8).mean(1)
    predictions = dict(
        observed=top[:, 0:1],
        feedback=pick(feedback, pi)[:, None],
        oracle=pick(score, pi[:, None, :]),
    )
    policies = {"B": {k: split(v)[:, :, 0] for k, v in b.items()}}
    for method, z in predictions.items():
        policies[method] = {k: split(v)[idx, km, z] for k, v in a.items()}
        assert policies[method]["R"].shape == (n, 2)
    np.testing.assert_array_equal(policies["oracle"]["R"], score.max(-1))
    np.testing.assert_array_equal(policies["oracle"]["F"], split(a["F"]).max(-1))
    prior = policies["observed"]
    F = prior["F"].astype(bool)
    alternate = policies["feedback"]["F"].astype(bool)
    any_f = policies["oracle"]["F"].astype(bool)
    assert not np.any(F & ~any_f)
    gates = dict(
        selected_fail=~F,
        other_available=~F & any_f,
        none=~any_f,
        rescued=~F & alternate,
        new_failure=F & ~alternate,
        available_missed=~F & any_f & ~alternate,
    )
    counts = {k: int(v.sum()) for k, v in gates.items()}
    counts["switch_frames"] = int(
        np.sum(predictions["observed"] != predictions["feedback"])
    )
    assert counts["other_available"] + counts["none"] == counts["selected_fail"]
    assert counts["other_available"] == counts["rescued"] + counts["available_missed"]
    rows = {
        m: estimate({k: v.mean(1) for k, v in terms.items()}, logs)
        for m, terms in policies.items()
    }
    for l, h in [
        ("observed", "B"),
        ("feedback", "observed"),
        ("feedback", "B"),
        ("oracle", "observed"),
        ("oracle", "feedback"),
        ("oracle", "B"),
    ]:
        rows[l + "_minus_" + h] = estimate(
            {
                k: (v.astype(float) - policies[h][k]).mean(1)
                for k, v in policies[l].items()
            },
            logs,
        )
    frac = estimate({k: v.mean(1) for k, v in gates.items()}, logs)
    np.testing.assert_allclose(
        rows["feedback_minus_observed"]["F"]["estimate"],
        frac["rescued"]["estimate"] - frac["new_failure"]["estimate"],
    )
    official = {
        name: estimate({k: v[:, 16] for k, v in table.items()}, logs)
        for name, table in [("B", b), ("model", a)]
    }
    # Conditional on the first observation alone. Report the second draw, aligned by common key.
    eligible = ~F
    m = eligible.sum(1)
    both_alt = {}
    for k, values in a.items():
        same = prior[k][:, ::-1].astype(float)
        other = split(values)[idx, km, top[:, 1:2]][:, ::-1].astype(float)
        for label, v in [
            ("same", same),
            ("second", other),
            ("second_minus_same", other - same),
        ]:
            both_alt.setdefault(label, {})[k] = (v * eligible).sum(1) / np.maximum(m, 1)
    counts["retry_frames"] = int((m > 0).sum())
    counts["retry_logs"] = int(len(np.unique(logs[m > 0])))
    counts["retry_both_keys"] = int((m == 2).sum())
    assert counts["retry_frames"] + counts["retry_both_keys"] == counts["selected_fail"]
    for label, v in [
        ("same", F[:, ::-1]),
        ("second", split(a["F"])[idx, km, top[:, 1:2]][:, ::-1]),
    ]:
        counts["retry_success_" + label] = int((v * eligible).sum())
    return dict(
        frames=n,
        logs=int(len(np.unique(logs))),
        counts=counts,
        official=official,
        control=rows,
        failures=frac,
        second_draw={k: estimate(v, logs, m > 0) for k, v in both_alt.items()},
    )


def analyze(epoch, out, arms=("D0-19", "high-D0-19", "D10-19")):
    out.mkdir(parents=True, exist_ok=True)

    def load(name):
        prefix = Path(os.environ["QROOT"]) if name.startswith("high-") else root
        field = prefix / f"curves/{epoch}" / name.removeprefix("high-")
        with np.load(field / "private.npz") as z:
            return {k: z[k] for k in z.files}

    ref = load("B-19")
    for arm in arms:
        m = load(arm)
        data = {key: collect(m, ref, i) for i, key in enumerate(["natural", "turn"])}
        (out / (arm + ".json")).write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
        )
        x = data["natural"]
        print(epoch, arm, x["counts"], flush=True)
        print(
            "R,PDMS,F,progress",
            [
                (
                    k,
                    *[
                        round(100 * x["control"][k][metric]["estimate"], 2)
                        for metric in ["R", "PDMS", "F", "progress"]
                    ],
                )
                for k in ["B", "observed", "feedback", "oracle"]
            ],
            flush=True,
        )
        for k in ["F", "R"]:
            d = x["second_draw"]["second_minus_same"][k]
            print(
                "retry second minus same",
                k,
                *[round(100 * d[l], 3) for l in ["estimate", "low", "high"]],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("epoch", type=int)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    analyze(args.epoch, args.out)
