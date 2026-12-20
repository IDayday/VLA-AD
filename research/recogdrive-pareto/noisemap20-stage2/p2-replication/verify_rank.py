"""Check the four rank/mass cells against the original trial summaries."""

from pathlib import Path
import math
import json

root = Path(__file__).resolve().parent


def eq(a, b):
    assert math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10), (a, b)


def verify():
    for e in (50, 100):
        source = root if e == 100 else root.parent / "p2-learning"
        for n in (256, 620):
            d = json.loads((root / f"rank/rank-{e}-{n}.json").read_bytes())
            assert (d["epoch"], d["frames"], d["logs"]) == (e, n, {620: 31, 256: 13}[n])
            assert d["trained_seeds"] == [19, 37, 71] and d["steps"] == 1600
            for m in ("fixed", "relative", "bounded"):
                h = json.loads(
                    (
                        source
                        / (m + "/held.json" if n == 256 else "extension/" + m + ".json")
                    ).read_bytes()
                )
                assert d["keys"] == h["keys"] and d["logs"] == h["logs"]
                for i, model in enumerate(("D0", "neg")):
                    z = d[model][m]
                    assert (
                        z["initial_tail_ties"] <= 8
                        and z["tie_order_max_change_points"] < 0.0025
                    )
                    for metric in z["iid"]["trained"]:
                        k = h["metrics"].index(metric)
                        a = h["mean"]
                        for j, arm in ((0, "iid"), (3, "balanced")):
                            p = z[arm]

                            def v(key):
                                b, lo, hi = p[key][metric]
                                assert (
                                    all(math.isfinite(t) for t in (b, lo, hi))
                                    and lo <= hi
                                )
                                return b

                            eq(v("original"), a[0][i][0][j][k])
                            eq(v("trained"), a[-1][i][0][j][k])
                            eq(v("top1_change"), a[-1][i][1][j][k] - a[0][i][1][j][k])
                            eq(v("mass_first"), v("old_rank_new_mass") - v("original"))
                            eq(v("rank_last"), v("trained") - v("old_rank_new_mass"))
                            eq(v("mass_last"), v("trained") - v("new_rank_old_mass"))
                            eq(v("rank_first"), v("new_rank_old_mass") - v("original"))
                            for q in ("rank", "mass"):
                                eq(v(q), (v(q + "_first") + v(q + "_last")) / 2)
                                eq(v("interaction"), v(q + "_last") - v(q + "_first"))
                            eq(v("mass") + v("rank"), v("net"))
                            eq(v("net"), v("trained") - v("original"))
                        for key, value in z["balanced_minus_iid"].items():
                            eq(
                                value[metric][0],
                                z["balanced"][key][metric][0]
                                - z["iid"][key][metric][0],
                            )
                        for key, metric_table in (
                            ("sample", "net"),
                            ("top1", "top1_change"),
                        ):
                            for src, label in (
                                ("balanced", "vs_start"),
                                ("balanced_minus_iid", "vs_iid"),
                            ):
                                x = z[src][metric_table][metric]
                                y = h["contrasts"]["end"][key]["balanced"][
                                    model + "_" + label
                                ][metric]
                                for v, w in zip(x, y):
                                    eq(v, w)


if __name__ == "__main__":
    verify()
    print("rank split checked on 4 panels")
