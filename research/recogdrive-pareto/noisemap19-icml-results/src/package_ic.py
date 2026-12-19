"""Explicit allowlist of aggregate artifacts. No raw rows leave RUN_ROOT."""

from split_ic import *
import csv, sys, hashlib
from mechanisms import certified_upper

out = Path(__file__).resolve().parents[1]


def table(path, records):
    q = out / path
    q.parent.mkdir(exist_ok=True, parents=True)
    with q.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in records for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        for r in records:
            w.writerow(
                {
                    k: (
                        json.dumps(v, separators=(",", ":"))
                        if isinstance(v, (list, dict))
                        else v
                    )
                    for k, v in r.items()
                }
            )


def anonymize():
    for part, files in {
        "P2": [
            "pilot_checks",
            "comparison",
            "choice",
            "select_cal",
            "select_reference",
            "redraw",
            "redraw-extra",
            "car",
            "push",
        ],
        "P3": [
            "controls",
            "controls-extra",
            "controls_upper",
            "controls-extra_upper",
            "grid_cal",
            "grid_test",
            "grid_extra",
            "schedule_cal",
            "schedule_test",
            "schedule_extra",
            "refine_test",
            "refine_extra",
            "addition",
        ],
    }.items():
        for file in files:
            dump(out / part / (file + ".json"), get(X / (file + ".json")))
    table("P1/value.csv", get(X / "value.json"))
    table("P2/strata.csv", get(X / "strata.json"))
    diag = get(X / "diagnostics.json")
    for domain in ["car", "push"]:
        s = get(X / (domain + ".json"))
        for i in range(9):
            z = np.array(s["effects"])[:, i]
            diag.append(
                dict(
                    domain=domain,
                    method=["static", "prefix", "shuffle"][i % 3],
                    position=i // 3,
                    n=96,
                    groups=96,
                    fit_frames=64,
                    fit_per_seed=3072,
                    repeat=4,
                    baseline=s["base"],
                    value=s["base"] + z.mean(),
                    seed=z.tolist(),
                    delta=[z.mean(), s["ci"][0][i], s["ci"][1][i]],
                    **{
                        key: np.mean([t[key][i // 3] for t in s["mom"]])
                        for key in "TDCB"
                    },
                )
            )
    table("P2/diagnostics.csv", diag)
    rows = []
    for tag in ["cal", "test", "extra"]:
        a = get(X / ("grid_" + tag + ".json"))
        for k, v in [*a["streams"].items(), ("legacy", a["legacy"])]:
            for j, g in enumerate(v["gains"]):
                rows.append(
                    dict(
                        split=tag,
                        label="old" if k == "legacy" else "requested",
                        family="explicit",
                        stream=k,
                        gain=g,
                        n=v["n"],
                        A=v["raw"][j],
                        F=v.get("F", [None] * 17)[j],
                        J=v["joint"][j],
                        unknown_grid=v["any_unknown"],
                        known_grid=v["known_grid"],
                        transition_075_to_1=v["transitions_075_rows_to_1_cols"],
                        witness="original plan, fixed replay",
                        certified=0,
                    )
                )
        q = get(X / ("schedule_" + tag + ".json"))
        for j, g in enumerate(q["gains"]):
            rows.append(
                dict(
                    split=tag,
                    label="requested",
                    family="early_late",
                    stream="common",
                    gain=g,
                    n=q["n"],
                    A=q["A"][j],
                    F=q["F"][j],
                    J=q["counts"][j],
                    unknown_grid=0,
                    witness="original plan, fixed replay",
                    certified=0,
                )
            )
    g = np.arange(17) / 16
    margins = np.minimum(g - 0.8, 0.4 - g)
    u = float(certified_upper(g, margins, 1))
    assert u < 0 and min(0.9 - 0.8, 0.4 - 0.3) > 0
    rows.append(
        dict(
            split="analytic",
            family="(g,g)",
            n=1,
            J=0,
            certified=1,
            upper_bound=u,
            witness="(0.9,0.3)",
        )
    )
    table("P3/grid.csv", rows)


def costs():
    costs = []
    rechecks = {}
    for d in sorted({p.parent for p in X.rglob("cost??.json")}):
        a = [get(f) for f in sorted(d.glob("cost??.json"))]
        label = str(d.relative_to(X))
        assert len(a) == (1 if label.endswith("/tiny") else 16)
        times = []
        for f in d.glob("??.npz"):
            with np.load(f) as b:
                if "latency" in b:
                    # per-rank two-frame batch runtimes. Padding occurs only at end.
                    times += b["latency"][::2].flatten().tolist()
        n = sum(q["plans"] for q in a)
        row = dict(
            phase=label,
            workers=len(a),
            plans=n,
            nominal_5step=n * 5,
            frames=sum(q["frames"] for q in a),
            max_seconds=max(q["seconds"] for q in a),
            mean_wait_seconds=np.mean([q["wait"] for q in a]),
            peak_alloc_mib=max(q["mib"] for q in a),
            max_scalar_error=max(q["max_error"] for q in a),
            checked_frames=sum(q["checked"] for q in a),
            slow_frames=sum(q["slow"] for q in a),
        )
        if times:
            row.update(zip(["p50_ms", "p95_ms"], np.percentile(times, [50, 95]) * 1000))
        costs.append(row)
        z = [get(p) for p in d.glob("confirm*.json")]
        if not label.endswith(("/tiny", "/check")):
            assert len(z) == 16 and sum(t["plans"] for t in z) == n, label
            high = np.max([t["max"] for t in z], 0)
            assert (high < [1e-6, 1e-5, 1, 1]).all()
            rechecks[label] = dict(plans=n, error=high)
    calls = []
    for f in sorted(X.glob("invoke-*.json"), key=lambda f: f.name[-15:-5]):
        r = get(f)
        calls.append(
            dict(
                slot=f.name.split("-")[1],
                task=f.name[9:-16],
                seconds=r["DurationMs"] / 1000,
                code=r["Code"],
                state=r["ExecutionState"],
                exit=r["RemoteExitCode"],
            )
        )
    table("resources.csv", costs)
    table("calls.csv", calls)
    dump(out / "recheck.json", rechecks)
    n = sum(q["plans"] for q in costs)
    c = sum(q["plans"] for q in rechecks.values())
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    meta = dict(
        source=get(X / "split.json")["base"],
        plan="d96d1e7c31e94df810041dbb40e2de916bbc7e1f",
        base="2764f87c5a0456c00b0ab02ba33f372ddb79d16f",
        model="frozen C2 15000 / V1 / nuplan-maps-v1.0",
        weights=(out.parent / "code/noisemap19/weights.sha256")
        .read_text()
        .splitlines()[0]
        .split()[0],
        split=get(X / "split.json"),
        hashes={
            str(p.relative_to(out)): digest(p)
            for p in [
                out / "PLAN.md",
                out / "split.json",
                *sorted((out / "src").glob("*.py")),
                *sorted((out / "src").glob("*.sh")),
            ]
        },
        method_seeds=dict(
            cross=[31110, 31111, 31112],
            plain=[31120, 31121, 31122],
            pilot=31100,
            cal=35100,
            reference=35500,
            eval=35300,
            controllers=[191, 192, 193],
            positive=[51, 52, 53, 54],
            noise_independent=[33100, 33200],
            resample=20261219,
        ),
        score_driver_plans=n,
        score_driver_five_step_equivalents=n * 5,
        primary_rescores=c,
        P1_10Hz_scored=17145,
        old_tag_extra_replays=8192,
        backprop=0,
        fit="per direction 512 x 96 training paths per seed, 256 x 96 screening budget, no gradients through C2",
        platform_calls=len(calls),
        nonzero_exits=sum(r["exit"] != 0 for r in calls),
        platform_s=sum(r["seconds"] for r in calls),
        vehicle_label="NC DAC TTC Comfort DDC >= .999999, EP separate",
        request_tolerance=[0.75, 1.5, 0.75],
        phase0="9 passed, exact derived.json, old hashes verified",
    )
    dump(out / "manifest.json", meta)
    print(n, c, len(calls), meta["nonzero_exits"], meta["platform_s"])


if __name__ == "__main__":
    anonymize()
    costs()
