"""Recompute development diagnostics from the adjacent public archives. No GPU."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "noisemap19-intent-results"
OLD = ROOT / "noisemap19-icml-results"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as inp:
        yield from csv.DictReader(inp)


def contrast(a, b, wa=1., wb=-1.):
    # Ordered [frame counts, sum over frames] by sorted source log, common19.pool.
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and np.array_equal(a[:, 0], b[:, 0])
    n, s = a[:, 0], wa*a[:, 1] + wb*b[:, 1]
    w = np.random.default_rng(190024).multinomial(len(n), np.ones(len(n))/len(n), 5000)
    v = (w @ s) / (w @ n)
    return dict(frames=int(n.sum()), logs=len(n), mean=float(s.sum()/n.sum()),
                ci95=np.percentile(v, [2.5, 97.5]).tolist(),
                positive_negative_zero=[int(np.sum(s > 1e-12)), int(np.sum(s < -1e-12)),
                                        int(np.sum(np.abs(s) <= 1e-12))])


def first():
    data = read(NEW / "P1/main_a.json")["eval"]

    def diff(x, y):
        return contrast(data[x]["sums"], data[y]["sums"])

    gap = {r["method"]: float(r["search_best"])-float(r["actual"])
           for r in rows(NEW / "P1/feedback.csv")
           if r["fold"] == "eval" and r["budget"] == "16"}
    return dict(A3_given_minus_predicted_hit_fraction=diff("joint", "given"),
                dense_minus_project_utility=diff("project", "dense"),
                solver_minus_project_utility=diff("project", "solver"),
                search_minus_fresh_utility=gap)


def retest():
    # compare_ic.py uses fractional PDMS sums for three fits, returns19.py points.
    old = [[r["n"], 100*np.mean(r["cross"])] for r in read(OLD / "P2/comparison.json")["by_log"]]
    new = read(NEW / "P2/b1.json")["methods"]["TT"]["delta"]["sums"]
    assert np.isclose(contrast(old, new, 1, 0)["mean"], -0.03179, atol=5e-6)
    assert np.isclose(contrast(old, new, 0, 1)["mean"], 0.02672, atol=5e-6)
    return dict(pooled_4_and_12_PDMS=contrast(old, new, .25, .75),
                fresh_minus_old_PDMS=contrast(new, old))


def directions():
    root = NEW / "P2"
    scores = read(root / "identification_unique.json")
    scores["partial0"] = read(root / "partial/identification.json")
    moments, cells = defaultdict(list), defaultdict(dict)
    for folder, suffix in [(root, "_unique"), (root/"partial", "")]:
        for r in rows(folder / ("moments"+suffix+".csv")):
            key = (r["domain"]+r["location"], r["seed"], r["coupling"], r["objective"])
            moments[key].append(float(r["second"]))
        for r in rows(folder / ("curves"+suffix+".csv")):
            if r["method"] in ("direct", "aware"):
                key = (r["domain"]+r["position"], r["dimension"], r["pairs"], r["coupling"])
                assert r["method"] not in cells[key]
                cells[key][r["method"]] = r
    assert len(moments) == 96 and all(len(v) == 64 for v in moments.values())
    out = {"moment_blocks": len(moments), "max_within_block_range": max(float(np.ptp(v)) for v in moments.values())}
    for key, s in scores.items():
        ref, test = np.array(s["reference_scores"]), np.array(s["directions"])[1:]
        assert ref.shape == test.shape == (64,)
        main, choices = {}, []
        for (name, d, n, c), pair in cells.items():
            if name != key:
                continue
            direct, aware = pair["direct"], pair["aware"]
            a, b = [json.loads(t["directions"]) for t in (direct, aware)]
            assert len(a) == len(b) == 3
            choices.extend(zip(a, b))
            if (d, n) == ("64", "256"):
                count = float(direct["omega"])*3*256
                assert np.isclose(count, round(count))
                main[c] = dict(discordant_of_768=round(count), direct=a, aware=b,
                               direct_gain_pp=100*float(direct["gain"]))
        assert len(choices) == 72
        out[key] = dict(ref_eval_pearson=float(np.corrcoef(ref, test)[0, 1]),
                        selected_on_ref_gain_pp=100*float(test[ref.argmax()]) if ref.max() > 0 else 0.,
                        posthoc_eval_max_pp=100*float(test.max()), main=main,
                        comparisons_reusing_data=len(choices),
                        changed=sum(a != b for a, b in choices),
                        changed_to_zero=sum(a != 0 and b == 0 for a, b in choices))
    return out


def lane():
    root = ROOT / "behavior19"
    matched = read(root / "matched.json")
    full = read(root / "results.json")["hold3"]
    lite = read(root / "budget.json")
    ncoarse = matched["details"]["oldcoarse_proposals"]
    dual = matched["metrics"]["coarse"]["keep_switch"]
    assert full["n"] == lite["n"] == 275
    assert full["grades"]["strict"] == full["modes"]["stay"]
    assert dual + lite["discordant"]["positive"] - lite["discordant"]["negative"] == lite["standalone"]["keep_switch"]
    return dict(coarse_and_lite_union_lower_count=dual+lite["discordant"]["positive"],
                coarse_and_full_union_count=matched["details"]["coarse_plus_new_pair"],
                lite_over_coarse_candidates=lite["candidates"]/ncoarse,
                coarse_plus_lite_candidates=ncoarse+lite["candidates"],
                coarse_plus_lite_over_full_candidates=(ncoarse+lite["candidates"])/full["candidates"],
                conditional_fraction=full["grades"]["conditional"]/full["labels"])


def compute():
    bounds = read(NEW / "P2/bounds.json")["coverage"]
    zero = [r for r in bounds if r["stratum"] == "unseen"]
    assert len(zero) == 14
    return dict(lane=lane(), P1=first(), B1=retest(), B2_max_upper_at_rho_005=max(r["q0.05"] for r in zero),
                B3=directions())


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, allow_nan=False))
