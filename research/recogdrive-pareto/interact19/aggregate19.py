"""Anonymous frame counts, paired changes, and log-group resampling for the fixed evaluation."""

import json, gzip, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")


def read(name):
    a = [json.loads(gzip.decompress(q.read_bytes())) for q in sorted((root / name).glob("*.json.gz"))]
    assert len(a) == len({r["row"] for r in a})
    return a


def counts(rows, methods):
    return {key: {k: sum(int(r[key][k]) for r in rows) for k in rows[0][key]} for key in methods}


def pair(rows, metric, k="all"):
    logs = defaultdict(lambda: [0, 0])
    for r in rows:
        logs[r["log"]][0] += int(r[k][metric]) - int(r["old"][metric])
        logs[r["log"]][1] += 1
    z = np.array([logs[t] for t in sorted(logs)])
    rng = np.random.default_rng(191220)
    sel = rng.integers(0, len(z), (5000, len(z)))
    a = z[sel].sum(axis=1)
    return dict(
        gained=sum(int(r[k][metric] and not r["old"][metric]) for r in rows),
        lost=sum(int(not r[k][metric] and r["old"][metric]) for r in rows),
        logs_with_gain=int((z[:, 0] > 0).sum()),
        delta_pp=round(100 * z[:, 0].sum() / len(rows), 3),
        log_resampling_pp=np.quantile(100 * a[:, 0] / a[:, 1], [0.025, 0.975]).round(3).tolist(),
    )


def pilot(name):
    rows = read(name)
    a = [r for r in rows if r["active"]]
    return dict(
        frames=len(rows),
        active=len(a),
        attempts=sum(r["candidates"] for r in a),
        retained=sum(len(r["labels"]) for r in a),
        counts=counts(a, ["old", "new", "union"]),
    )


def summary(name, selection):
    rows = read(name)
    assert {r["row"] for r in rows} == {r["row"] for r in selection if r["lead"]}
    a = [r for r in rows if r["active"]]
    if name != "replication":
        assert all(r["prior_reproduced"] for r in a)
    lab = [l for r in a for l in r["labels"]]
    for r in a:
        for k in ("old", "time", "joint", "all"):
            f = r[k]
            assert f["paced"] <= f["nominal"] <= f["choice"] <= f["follow_or_shift"]
            assert f["blocked"] <= f["both"]
        for l in r["labels"]:
            assert l["lead"] == r["actor"]
            assert (
                all(l["raw"][j] == 1.0 for j in (0, 1, 2, 3, 5))
                and l["gap"] >= 0.1
                and l["error"] <= 1e-6
            )
            assert l["action"] in {"follow", "pass", "divert"}
            assert (l["grade"] == "strict") == (l["action"] == "follow")
            assert l["action"] != "divert" or l["counterfactual"]
        assert r["all"]["paced"] == (
            r["all"]["follow"] and any(l["evidence"] == "cruise_and_matched" for l in r["labels"])
        )
    methods = ["old", "time", "joint", "all"]
    result = dict(
        road_frames=len(selection),
        screened=len(rows),
        active=len(a),
        logs=len(set(r["log"] for r in a)),
        budget=np.asarray([r["budget"] for r in a]).sum(0).tolist(),
        retained=len(lab),
        source=Counter(l["source"] for l in lab),
        grades=Counter(l["grade"] for l in lab),
        action=Counter(l["action"] for l in lab),
        evidence=Counter(l["evidence"] for l in lab),
        max_error=max(l["error"] for l in lab),
        min_gap_m=min(l["gap"] for l in lab),
        counts=counts(a, methods),
        paired={
            key: pair(a, key)
            for key in (
                "choice",
                "paced",
                "nominal",
                "both",
                "traffic_choice",
                "paced_traffic",
                "gap_pair",
            )
        },
    )
    for key in ["cruise", "moving"]:
        sub = [r for r in a if r[key]]
        result[key] = dict(frames=len(sub), counts=counts(sub, methods))
    return result


def main():
    p = [json.loads(t) for t in open(root / "actors.jsonl")]
    assert len(p) == 3076 == len(set(r["row"] for r in p))
    survey = {}
    for key in ["mixed", "road"]:
        sub = [r for r in p if r["sample"] == key]
        survey[key] = dict(
            frames=len(sub), **{k: sum(bool(r[k]) for r in sub) for k in ["lead", "adj", "cross"]}
        )
    fixed = [r for r in p if r["sample"] == "road"][:640]
    sets = {k: [r for r in fixed if r["split"] == k] for k in ("dev", "hold")}
    assert not {r["log"] for r in sets["dev"]} & {r["log"] for r in sets["hold"]}
    data = dict(
        survey=survey,
        pilot1=pilot("pilot1"),
        pilot2=pilot("pilot2"),
        validation=pilot("validation"),
        dev=summary("testpaced", sets["dev"]),
        hold=summary("checkpaced", sets["hold"]),
    )
    seen = {r["log"] for r in fixed}
    fresh = []
    for r in [u for u in p if u["sample"] == "road"][640:]:
        if r["log"] in seen or not r["lead"]:
            continue
        fresh.append(r)
        seen.add(r["log"])
    assert len(fresh) == 41
    data["fresh"] = summary("replication", fresh)
    assert data["fresh"]["active"] == data["fresh"]["logs"]
    for split, exp in [("dev", "pilot2"), ("hold", "validation")]:
        for k, k0 in zip(("old", "time", "joint"), ("old", "new", "union")):
            for field, number in data[exp]["counts"][k0].items():
                assert data[split]["counts"][k][field] == number, (split, k, field)
    j = read("junction")
    w = [u for r in j for u in r["meetings"]]
    data["crossing"] = dict(
        frames=len(j),
        complete_windows=len(w),
        requests=sum((Counter(u["proposed"]) for u in w), Counter()),
        accepted=Counter(l["action"] for u in w for l in u["accepted"]),
        light=sum(u["stats"].get("light", 0) for u in w),
    )
    Path("benchmark.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
