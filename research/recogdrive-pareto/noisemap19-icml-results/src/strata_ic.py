"""Exploratory archive checks by fixed labels, geometry and exogenous noise."""

from split_ic import *
import data19 as d

d.root = old
from readfactor import pull, arms
from private_pairs import load_shards


def report():
    expected = get(Path(os.environ["K"]).parent / "noisemap19-icml/derived.json")
    for name, part in [("redraw", "full"), ("redraw-extra", "extra")]:
        z = get(X / (name + ".json"))["redraw"][part]
        for k in ["D0", "N0", "NS"]:
            lo, hi = expected["redraw_all_S"][part][k]["discordance_percent"]
            assert lo - 1e-5 <= 100 * z[k][-1] <= hi + 1e-5
    rr = d.rows()
    a = d.cache()
    survey = np.load(X / "junction.npz")
    assert np.array_equal(survey["idx"], [r["idx"] for r in rr])
    turn = survey["connector"]
    prev = d.archive("base1", "B", rr)
    labels = d.mode(prev["xy"][:, :64], prev["v"][:, None], prev["lane"][:, :64])
    easy = (
        (labels[:, None] == a["m"][:, :, None]) & d.ok(prev["score"][:, :64])[:, None]
    ).sum(-1)
    p = old / "P2/P2.1/full"
    trials = load_shards(d, p, rr, ["p", "xy", "lane", "score", "delta"])
    raw = np.stack(
        [
            np.random.default_rng(19135 * 1000000 + r["idx"]).standard_normal(
                (4, 16, 8, 3), dtype="f"
            )
            for r in rr
        ]
    )
    mag = np.linalg.norm(raw.reshape(len(rr), 4, 16, -1), axis=-1)
    valid = a["known"]
    output = []
    for key in ("D0", "N0", "NS"):
        t, xy, l, s = [
            pull(trials[q], 3, arms.index(key)) for q in ("p", "xy", "lane", "score")
        ]
        match = d.mode(xy, a["v"][:, None, None], l) == a["m"][:, :, None]
        hits = (match & d.ok(s)).sum(-1)
        mask = dict(
            all=valid,
            nav=np.arange(4) < 2,
            sta=np.arange(4) >= 2,
            no_prior_hit=easy == 0,
            rare=(easy > 0) & (easy <= 8),
            frequent=easy > 8,
            connector=turn.any(2),
            no_connector=~turn.any(2),
            entry_first2=turn[:, :, :21].any(2),
            entry_after2=turn.any(2) & ~turn[:, :, :21].any(2),
        )
        mask.update({f"label_{i}": a["m"] % 9 == i for i in range(9)})
        for name, q in mask.items():
            ix = q & valid
            v = hits[ix]
            output.append(
                dict(
                    name=name,
                    arm=key,
                    n=len(v),
                    single=v.sum(),
                    once=(v > 0).sum(),
                    stable=(v >= 12).sum(),
                    discordant=(v * (16 - v)).sum(),
                    steps=5,
                )
            )
        for side, q in [
            ("norm_below_4.9", mag < 4.9),
            ("norm_atleast_4.9", mag >= 4.9),
        ]:
            ix = valid[:, :, None] & q
            output.append(
                dict(
                    name=side,
                    arm=key,
                    draws=ix.sum(),
                    single=(match & d.ok(s))[ix].sum(),
                    steps=5,
                )
            )
        assert (
            int(hits[valid].sum()) == expected["redraw_all_S"]["full"][key]["counts"][0]
        )
    for tag, part in [("controls", "test"), ("controls-extra", "extra")]:
        from checkgrid import subset

        _, rows, ref = subset(part)
        # archived nine point grid with exact labels, including the nonuniform earlier gains
        source = old / "P3/P3.1/study" / part
        data = load_shards(d, source, rows, ["feat", "xy", "lane", "score"])
        valid2 = ref["known"].reshape(-1, 2, 2).all(-1) & (
            ref["m"][:, ::2] != ref["m"][:, 1::2]
        )
        valid2 &= (
            np.linalg.norm(
                data["feat"][:, ::2, 20:] - data["feat"][:, 1::2, 20:], axis=-1
            )
            > 0
        )
        masks = valid2.repeat(2, axis=1)
        seq = []
        for ix, (lab, g) in enumerate(get(source / "settings.json")):
            if lab not in ["base", "explicit_valid"]:
                continue

            def sl(k):
                x = data[k]
                v = x.reshape(len(rows), 4, -1, 4, *x.shape[2:])
                return (
                    v[:, :, 1 + 3 * (ix - 1) : 1 + 3 * ix]
                    if ix
                    else v[:, :, :1].repeat(3, axis=2)
                )

            l = d.mode(sl("xy"), ref["v"][:, None, None, None], sl("lane"))
            hit = l == ref["m"][:, None, None]
            seq.append((hit, l >= 0, d.ok(sl("score"))))
        hit, known, passed = [
            np.stack(v, -1).transpose(0, 3, 2, 1, 4)[masks] for v in zip(*seq)
        ]
        prior = get(X / (tag + ".json"))["controls"][part]
        assert int((hit & passed).any(-1).sum()) == prior["oracle_unknown_as_miss"]
        dump(
            X / (tag + "_upper.json"),
            dict(
                n=prior["n"],
                known_oracle=prior["oracle_unknown_as_miss"],
                unknown_any=prior["any_unknown"],
                possible=int(((hit | ~known) & passed).any(-1).sum()),
                unknown_unrestricted=int(((hit & passed) | ~known).any(-1).sum()),
            ),
        )
    dump(X / "strata.json", output)


if __name__ == "__main__":
    report()
