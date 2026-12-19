"""Set up a private stratified review queue. No synthetic reviewer labels."""

from data19 import *


def main():
    rr = rows()
    ref = cache()
    p = root / "P1/P1.1"
    ci = bootstrap(rr)
    v = ref["valid"]
    m = ref["m"]
    ev = join([dict(np.load(f)) for f in (p / "events").glob("*.npz")], rr)
    pred = []
    candidates = []
    for arm in "AB":
        z = archive("base1", arm, rr)
        label = mode(z["xy"][:, :64], z["v"][:, None], z["lane"][:, :64])
        pred.append((label, ok(z["score"][:, :64])))
        candidates.append(
            dict(
                arm=arm,
                pass64=float(pred[-1][1].mean()),
                EP64=z["score"][:, :64, 3].mean(),
                unknown64=(label < 0).mean(),
                unknown_corridor64=(
                    ev["corridor"][
                        :, 4 + 64 * len(candidates) : 68 + 64 * len(candidates)
                    ]
                    < 0
                ).mean(),
                progress_m=ev["progress"][
                    :, 4 + 64 * len(candidates) : 68 + 64 * len(candidates)
                ].mean(),
            )
        )
    valid = ref["known"].reshape(-1, 2, 2).all(2)
    different = valid & (m[:, ::2] != m[:, 1::2])
    summary = {}
    for k in [4, 64]:
        for div in [1, 3, 9]:
            same = valid & (m[:, ::2] // div != m[:, 1::2] // div)
            for factor in sorted({1, div}):
                win = []
                for labels, f in pred:
                    y = (labels[:, None, :k] // factor == m[:, :, None] // factor) & f[
                        :, None, :k
                    ]
                    win.append(y.any(-1).reshape(-1, 2, 2).all(-1) & same)
                if k == 64 and div == 1:
                    old = win
                for j, bank in enumerate(["nav", "sta"]):
                    summary[f"{k}/{bank}/den{div}/label{factor}"] = dict(
                        den=same[:, j].sum(),
                        A=win[0][:, j].sum(),
                        B=win[1][:, j].sum(),
                        pp=ci(100 * (win[1][:, j] * 1.0 - win[0][:, j]), same[:, j]),
                    )
    rng = np.random.default_rng(19300)
    failed = np.argwhere(different & ~old[1])
    change = old[1].astype(int) - old[0].astype(int)
    opposite = np.argwhere((change[:, 0] * change[:, 1] < 0)[:, None] & different)
    samples = []
    sizes = {}
    for name, q in [
        ("miss", failed),
        ("opposite", opposite),
        ("uniform", np.argwhere(v.reshape(-1, 2, 2).all(2))),
    ]:
        sizes[name] = [len(q), min(len(q), 30)]
        for i, j in q[rng.permutation(len(q))[:30]]:
            samples.append(
                dict(
                    stratum=name,
                    frame=int(i),
                    slot=int(j * 2),
                    probability=min(len(q), 30) / len(q),
                )
            )
    rng.shuffle(samples)
    put(p / "review_key.json", samples)
    put(
        p / "blinded.json",
        [
            dict(
                row=idx,
                token=rr[s["frame"]]["token"],
                log=rr[s["frame"]]["log"],
                targets=rr[s["frame"]]["target"][s["slot"] : s["slot"] + 2],
            )
            for idx, s in enumerate(samples)
        ],
    )
    put(
        p / "sensitivity.json",
        dict(
            fixed_pairs=summary,
            candidates=candidates,
            review_strata=sizes,
            judgments=0,
            known_order=(ev["order"][:, :4] >= 0).sum(),
            known_gap=(ev["event"][:, :4] >= 0).sum(),
            unique_lanes_total=ref["known"].sum(),
            route_valid=(ev["corridor"][:, :4] >= 0).sum(),
            vehicle_tracks_per_scene=ev["actors"].mean(),
            waiting_unknown_no_progress=(ev["progress"][:, :4] < 1.0).sum(),
        ),
    )
    print(sizes, summary["4/nav/den3/label1"], summary["4/nav/den3/label3"])


if __name__ == "__main__":
    main()
