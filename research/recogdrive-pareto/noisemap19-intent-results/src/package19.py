"""Controlled export. Only aggregate tables and digests cross the private boundary."""

from common19 import *
from statistics import NormalDist
import shutil


def digest_file(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def call_table():
    calls = []
    for f in sorted(W.glob("invoke-*.json"), key=lambda p: p.name[-15:]):
        a = get(f)
        assert a["ExecutionState"] == "completed" and a["Code"] in (
            "Success",
            "REMOTE_EXIT",
        )
        calls.append(
            dict(
                node=f.name[7],
                operation=f.name[9:-16],
                seconds=a["DurationMs"] / 1000,
                exit=a["RemoteExitCode"],
            )
        )
    if calls:
        csvwrite(here / "calls.csv", calls)
    return calls


def costs():
    resources = []
    for folder in sorted({p.parent for p in W.glob("*/cost??.json")}):
        sums = [get(f) for f in folder.glob("cost??.json")]
        verify = [get(f) for f in folder.glob("confirm??.json")]
        n = sum(s["plans"] for s in sums)
        assert len(sums) == (1 if folder.name in ("fresh", "tiny") else 16)
        if folder.name != "tiny":
            assert len(verify) == len(sums) and sum(r["plans"] for r in verify) == n
        errors = np.max([s["max"] for s in verify], 0) if verify else np.zeros(4)
        assert np.all(errors < [1e-6, 1e-5, 1, 1])
        times = np.concatenate(
            [np.load(f)["latency"][::2].ravel() for f in folder.glob("??.npz")]
        )
        resources.append(
            dict(
                stage=folder.name,
                ranks=len(sums),
                frames=sum(s["frames"] for s in sums),
                plans=n,
                confirmed=sum(v["plans"] for v in verify),
                shards=len(verify),
                score_error=errors[0],
                xy_error=errors[1],
                lane_changes=errors[2],
                F_changes=errors[3],
                peak_MiB=max(s["mib"] for s in sums),
                max_rank_s=max(s["seconds"] for s in sums),
                mean_wait_s=np.mean([s["wait"] for s in sums]),
                batch_p50_ms=np.median(times) * 1000,
                batch_p95_ms=np.percentile(times, 95) * 1000,
            )
        )
    csvwrite(here / "resources.csv", resources)
    return resources


def robotstats(root):
    out = []
    for name in ["pilotpairs", "dictionary", "reference", "assessment"]:
        with np.load(root / (name + "_robot.npz")) as q:
            a = q["a"]
            out.append(
                dict(
                    stage=name,
                    reset_states=len(a),
                    episodes=a[..., 0].size,
                    successes=a[..., 0].sum(),
                    steps=a[..., 2].sum(),
                    initial_max=a[..., 3].max(),
                    elapsed=float(q["elapsed"]),
                )
            )
    return out


def power():
    a = get(W / "main_a.json")["pilot"]
    return {
        k: dict(s=a[k]["s"], delta=d, logs=np.ceil((2.8 * a[k]["s"] / d) ** 2))
        for k, d in [("joint", 0.02), ("main", 0.01)]
    }


def publish():
    for dst, raw, files in [
        ("", W, "anchors.json returns.json synthetic.json cohort_digest.json"),
        ("P1", W, "controls.csv feedback.csv main_a.json flow.json"),
        (
            "P2",
            W,
            "curves.csv moments.csv identification.json curves_unique.csv moments_unique.csv identification_unique.json bounds.json b1.json margins.json robot_setup.json",
        ),
        ("P2/partial", W / "weak", "curves.csv moments.csv identification.json"),
    ]:
        for fn in files.split():
            target = here / dst / fn
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert digest_file(target) == digest_file(raw / fn)
            else:
                shutil.copyfile(raw / fn, target)
    calls = call_table()
    resources = costs()
    u = get(W / "b1.json")
    # Additional robot prior check, conditional on this fixed evaluation set.
    from returns19 import klbound, transform

    a = np.load(W / "assessment_robot.npz")["a"][..., 0, 0]
    h = klbound(a.mean(), a.size, 0.05)
    co = get(W / "acohort.json")
    orig = np.load(W / "fresh/00.npz")
    fresh = load(
        W / "fresh16", co["pilot"] + co["cal"] + co["eval"], "p", "score", "xy"
    )
    parity = {k: abs(fresh[k] - orig[k]).max() for k in ("p", "score", "xy")}
    assert parity["p"] < 0.001 and parity["score"] < 1e-6
    meta = dict(
        source=get(W / "cohort_digest.json")["source"],
        previous="82eba6d34f13f8acc4f9e49ed56cbab98ab1f522",
        plan=digest_file(here / "PLAN.md"),
        code={
            p.name: digest_file(p)
            for p in sorted((here / "src").glob("*"))
            if p.suffix in (".py", ".sh")
        },
        model="C2 frozen DDIM native / V1 offline",
        checkpoint=get(here.parent / "noisemap19-icml-results/manifest.json")[
            "weights"
        ],
        data="NavTrain full19 + DriveSTA, nuplan-maps-v1.0",
        metrics=["PDMS", "NC", "DAC", "EP", "TTC", "comfort", "DDC"],
        F_min=0.999999,
        feedback=[1, 4, 16, 64],
        pair_budget=[64, 256, 1024],
        parity=parity,
        blind_external_driving_logs=0,
        power=power(),
        train_seeds=[88150, 88151, 88152],
        flow=42300,
        paired_seeds=[45100, 45200, 45300, 45400],
        bootstrap=[190024, 5000],
        driver_plans=sum(s["plans"] for s in resources),
        independent_v1=sum(s["confirmed"] for s in resources),
        P1_library=17145 + 1250,
        P1_solver=256 * 81,
        P1_eval=144 * 3 * (14 * 4 * 9 + 8 * 64 + 2 * 8 * 4),
        flip_replay=9 * 2 * 4,
        backbone_backward=0,
        hashes={
            p.name: digest_file(p)
            for p in [
                W / "vweights.npz",
                W / "adapters.npz",
                W / "robot_policy.npz",
                X / "weights.npz",
                X / "others.npz",
            ]
        },
        calls=len(calls),
        failures=sum(r["exit"] != 0 for r in calls),
        node_s=sum(r["seconds"] for r in calls),
        robot={k: robotstats(d) for k, d in [("main", W), ("partial", W / "weak")]},
        robot_reachability=dict(
            n=a.size,
            p=a.mean(),
            one_sided=h,
            upper=[transform(h, r) for r in [0.01, 0.05, 0.2]],
        ),
    )
    put(here / "manifest.json", meta)
    print(
        {
            k: meta[k]
            for k in [
                "driver_plans",
                "independent_v1",
                "P1_eval",
                "calls",
                "node_s",
                "power",
            ]
        }
    )


if __name__ == "__main__":
    publish()
