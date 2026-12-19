"""One-device P2.1 smoke test, held-out suffix draws on the original NavTrain pilot.

This deliberately evaluates the archived anchors. It does not re-fit a policy,
generate a new holdout split, or compute confirmatory confidence intervals.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from audit import KIT, OLD, EXPECTED, check, read
from sampler_factorial import ARMS, generate

SEEDS = dict(suffix=19032, fixed=19033, matched=19034, redraw=19035)
SOURCES = ("inverse", "fixed", "matched", "redraw")
SCHEDULE = [80, 60, 40, 20, 0]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def preflight(slot):
    if not __debug__:
        raise RuntimeError("Remove -O and PYTHONOPTIMIZE")
    env = ["NOISE_INPUT", "TRAIN_FEATURES", "METRIC_ROOT", "IL_CKPT"]
    if slot == "B":
        env.append("C2_CKPT")
    errors = []
    for key in env:
        value = os.getenv(key)
        if not value or not Path(value).is_absolute() or not Path(value).exists():
            errors.append(key + " must be an existing absolute path")
    for module in ("numpy", "torch", "nuplan", "navsim", "shapely"):
        if importlib.util.find_spec(module) is None:
            errors.append("missing module: " + module)
    if os.getenv("METRIC_ROOT") and not (Path(os.environ["METRIC_ROOT"]) / "metric_cache_train").is_dir():
        errors.append("METRIC_ROOT must contain metric_cache_train/")
    if os.getenv("NOISE_INPUT"):
        private = Path(os.environ["NOISE_INPUT"])
        for name in ("base1", "inv2"):
            folder = private / name / slot
            if not (folder / "OK").is_file() or not all(
                    (folder / f"{i:02d}.npz").is_file() for i in range(16)):
                errors.append(f"missing {name}/{slot} 16 shards or OK")
        paired = private / "paired.json"
        if not paired.is_file() or sha(paired) != read("cohort")["paired_sha256"]:
            errors.append("missing or mismatched paired.json")
    if errors:
        for message in errors:
            print("BLOCKED", message, file=sys.stderr)
        raise SystemExit(2)
    refs = {name: digest for digest, name in
            (line.split() for line in (OLD / "weights.sha256").read_text().splitlines())}
    for key, name in [("IL_CKPT", "ReCogDrive_Diffusion_Planner_2B_IL.ckpt"),
                      ("C2_CKPT", "C2-15000-actor.ckpt")]:
        if key in env:
            check(sha(Path(os.environ[key])) == refs[name], key + " hash mismatch")
    return Path(os.environ["NOISE_INPUT"])


def records(private, slot, rows, phase, np):
    # Read only the required columns. npz members are compressed arrays by rank.
    want = {r["idx"]: r for r in rows}
    keys = (("p", "score", "xy", "lane", "v") if phase == "base1"
            else ("z", "target", "p", "score"))
    by_id = {}
    for rank in range(16):
        with np.load(private / phase / slot / f"{rank:02d}.npz", allow_pickle=False) as data:
            selection = [(j, int(idx)) for j, idx in enumerate(data["idx"]) if int(idx) in want]
            if not selection:
                continue
            tokens = data["token"].tolist()
            indices = [j for j, idx in selection]
            sub = {k: data[k][indices] for k in keys}
            for j, (i, idx) in enumerate(selection):
                check(tokens[i] == want[idx]["token"] and idx not in by_id, "shard identity")
                by_id[idx] = {k: a[j] for k, a in sub.items()}
    check(set(by_id) == set(want), "incomplete shards")
    return {k: np.stack([by_id[r["idx"]][k] for r in rows]) for k in keys}


def ok(v):
    return (v[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)


def mode(t, v, l):
    # Exact legacy labels, without reading private data at import time.
    import numpy as np
    d = np.linalg.norm(
        np.diff(t, axis=-2, prepend=np.zeros((*t.shape[:-2], 1, 2))), axis=-1
    ).cumsum(-1)
    a = d[..., -1] - 4 * v
    b = d[..., 3] - v - d[..., -1] * 0.25
    return np.where(
        l >= 0, l * 9 + (1 + (a > 2) - (a < -2)) * 3 + (1 + (b > 0.5) - (b < -0.5)), -1
    )


def score_arrays(t, mode, p, valid, labels, np):
    # t=(4,8,3), mode=(4,), output axes [4 targets, R repeats].
    dist = np.linalg.norm(p[..., :2] - t[:, None, :, :2], axis=-1).mean(-1)
    return {"geom": (dist <= 0.5) & valid,
            "semantic": valid & (labels == mode[:, None]) & (mode[:, None] >= 0),
            "pass": valid, "ade": dist}


def accumulate(result, arm, fields, valid, known, direct, recovered, np):
    strata = {"all": valid, "saved": valid & recovered & ~direct,
              "old_hit": valid & recovered & direct,
              "inv_miss": valid & ~recovered}
    for name, mask in strata.items():
        m = mask & known
        out = result.setdefault(arm, {}).setdefault(name, {})
        def add(k, v):
            out[k] = out.get(k, 0) + v
        add("targets", int(mask.sum()))
        add("known", int(m.sum()))
        add("trials", int(mask.sum() * fields["geom"].shape[1]))
        add("known_trials", int(m.sum() * fields["geom"].shape[1]))
        add("tracked_ade_sum_m", float(fields["tracked"][mask].sum(dtype=np.float64)))
        add("ade_sum_m", float(fields["ade"][mask].sum(dtype=np.float64)))
        add("joint_hits", int((fields["geom"][m] & fields["semantic"][m]).sum()))
        add("passes", int(fields["pass"][mask].sum()))
        add("pdms_sum", float(fields["pdms"][mask].sum(dtype=np.float64)))
        for key, use in (("geom", mask), ("semantic", m)):
            a = fields[key][use]
            add(key + "_hits", int(a.sum()))
            add(key + "_any", int(a.any(-1).sum()))
            add(key + "_75", int((a.mean(-1) >= .75).sum()))


def inputs(run, pair, anchor, r, dev):
    torch = run.torch
    draw = lambda key, dims: run.random(pair, SEEDS[key], dims, dev)
    z = torch.as_tensor(anchor, device=dev)
    fixed = draw("fixed", (4, 8, 3))
    unit = draw("matched", (4, 8, 3))
    length = lambda a: a.flatten(-2).norm(dim=-1)[..., None, None]
    matched = unit * (length(z) / length(unit).clamp_min(1e-12))
    suffix = draw("suffix", (r, 5, 8, 3))[:, None].expand(-1, 4, -1, -1, -1, -1)
    expand = lambda a: a[:, :, None].expand(-1, -1, r, -1, -1).flatten(1, 2)
    seeds = {"inverse": expand(z), "fixed": expand(fixed), "matched": expand(matched),
             "redraw": draw("redraw", (4, r, 8, 3)).flatten(1, 2)}
    return seeds, suffix.flatten(1, 2)


def report_metrics(counts, repeats):
    table = {}
    for source in SOURCES:
        for label in ("all", "saved", "old_hit", "inv_miss"):
            cells = [counts[source + "/" + arm][label] for arm in ARMS]
            check(len({(c["targets"], c["known"]) for c in cells}) == 1, "changed denominators")
            stats = {}
            for key, den, factor in [
                ("geom_hits", "trials", 100), ("semantic_hits", "known_trials", 100),
                ("joint_hits", "known_trials", 100), ("passes", "trials", 100),
                ("pdms_sum", "trials", 1), ("ade_sum_m", "trials", 1),
                ("tracked_ade_sum_m", "trials", 1),
                ("geom_any", "targets", 100), ("semantic_any", "known", 100),
                ("geom_75", "targets", 100), ("semantic_75", "known", 100)]:
                vals = [factor * c[key] / c[den] if c[den] else None for c in cells]
                m = dict(zip(ARMS, vals))
                if all(x is not None for x in vals):
                    d0, ds, n0, ns = vals
                    m.update(mean_only=n0-d0, noise_only=ds-d0, native_noise=ns-n0,
                             mean_with_noise=ns-ds, interaction=ns-n0-ds+d0)
                stats[key] = m
            table[source + "/" + label] = stats
    for tag, groups in counts.items():
        for name, c in groups.items():
            check(c["trials"] == repeats * c["targets"], "repeat count")
            check(c["known_trials"] == repeats * c["known"], "semantic denominator")
            check(c["joint_hits"] <= min(c["geom_hits"], c["semantic_hits"]), "overlap")
        for col in ("targets", "known", "geom_hits", "semantic_hits", "passes"):
            check(sum(g[col] for name, g in groups.items() if name != "all")
                  == groups["all"][col], tag + ": partition " + col)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check private inputs and imports only")
    parser.add_argument("--slot", choices=("A", "B"), default="B")
    parser.add_argument("--frames", type=int, default=32, choices=(2, 32))
    parser.add_argument("--out", type=Path, help="fresh private directory outside checkout")
    args = parser.parse_args()
    code = OLD.parent
    repo = KIT.parents[2]
    sys.path[:0] = [str(x) for x in (OLD, code / "src", code / "b14", code, repo)]
    private = preflight(args.slot)
    # Resolve everything before whole15/model.py changes the working directory.
    dest = args.out.resolve() if args.out is not None else None
    if not args.check:
        if dest is None or dest == repo or repo in dest.parents or dest.exists():
            parser.error("--out must be a fresh directory outside the repository")
    rows = json.loads((private / "paired.json").read_bytes())[:args.frames]
    check(len(rows) == args.frames, "frame count")
    for row in rows:
        token = row["token"]
        check((Path(os.environ["TRAIN_FEATURES"]) / token[:2] / (token + ".pt")).is_file(),
              "missing training feature")
        check((Path(os.environ["METRIC_ROOT"]) / "metric_cache_train" / row["log"]
               / "unknown" / token / "metric_cache.pkl").is_file(), "missing metric cache")
    import run
    import numpy as np
    check(Path(run.__file__).resolve() == OLD / "run.py", "wrong legacy run module")
    k, torch = run.k, run.torch
    base = records(private, args.slot, rows, "base1", np)
    inv = records(private, args.slot, rows, "inv2", np)
    targets = np.asarray([r["target"] for r in rows], dtype="f")
    check(np.array_equal(targets, inv["target"][:, :4]), "target drift")
    if args.check:
        print("READY: hashes, imports, features, metric paths and shards match. No model loaded.")
        return
    check(torch.cuda.is_available(), "no visible assigned device")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda:0"
    torch.cuda.set_device(0)
    model = (k.create("public", dev) if args.slot == "B"
             else k.c.make_model([], dev)).eval().requires_grad_(False)
    check(model.config.sampling_method == "ddim" and model.ddim_t.tolist() == SCHEDULE,
          "unexpected sampler")
    r = 16
    result = {"scope": "smoke_only", "pilot_base": EXPECTED, "slot": args.slot,
              "frames": len(rows), "seeds": SEEDS, "repeats": r, "schedule": SCHEDULE,
              "floor": float(getattr(model, "eval_min_sampling_denoising_std", .0001)),
              "clip": float(getattr(model, "eval_randn_clip_value", 1.0)),
              "max_reference_error": 0., "max_anchor_error": 0., "counts": {}}
    run.replay.init()
    with torch.no_grad(), k.simple(model):
        for i in range(0, len(rows), 2):
            pair = rows[i:i+2]
            h, obs, tok = k.batch(pair, dev)
            check(tok == [row["token"] for row in pair], "feature order")
            # Match the archived actor input. Never feed cached future actions.
            state = k.BatchFeature(data=dict(his_traj=obs.his_traj, status_feature=obs.status_feature))
            ctx = k.context(model, h, state)
            zs, e = inputs(run, pair, inv["z"][i:i+2, :4], r, dev)
            with k.share(model):
                for source in SOURCES:
                    z = zs[source]
                    for arm in ARMS:
                        # Reuse a single deterministic decode for an identical fixed z.
                        copies = 1 if arm[1] == "0" and source != "redraw" else r
                        zi = z.reshape(2, 4, r, 8, 3)[:, :, :copies].flatten(1, 2)
                        pred = generate(model, ctx, zi, e if copies == r else None, arm, k.call)
                        if i == 0 and source == "inverse" and arm in ("D0", "NS"):
                            ref = run.gen(model, ctx, zi, None if arm == "D0" else e)
                            delta = float((ref - pred).abs().max())
                            check(delta < 1e-6, "legacy parity " + arm)
                            result["max_reference_error"] = max(result["max_reference_error"], delta)
                        plans = pred.cpu().numpy().reshape(2, 4, copies, 8, 3)
                        check(np.isfinite(plans).all(), "non-finite plan")
                        for b, row in enumerate(pair):
                            j = i + b
                            t = targets[j]
                            eligible = ok(base["score"][j, 112:116])
                            lanes = mode(base["xy"][j, 112:116], base["v"][j],
                                         base["lane"][j, 112:116])
                            def near(a, target):
                                return np.linalg.norm(a[..., :2] - target[..., :2], axis=-1).mean(-1) <= .5
                            direct = (near(base["p"][j, None, :64], t[:, None]) &
                                      ok(base["score"][j, :64])[None]).any(-1)
                            recovered = near(inv["p"][j, :4], t) & ok(inv["score"][j, :4])
                            a = run.replay.run(row, plans[b].reshape(-1, 8, 3))
                            labels = mode(a["xy"], a["v"], a["lane"]).reshape(4, copies)
                            fields = score_arrays(t, lanes, plans[b], ok(a["score"]).reshape(4, copies),
                                                  labels, np)
                            ref_xy = base["xy"][j, 112:116, None]
                            fields["tracked"] = np.linalg.norm(
                                a["xy"].reshape(4, copies, 8, 2) - ref_xy, axis=-1).mean(-1)
                            fields["pdms"] = a["score"][:, 0].reshape(4, copies) * 100
                            if source == "inverse" and arm == "D0":
                                err = float(abs(plans[b] - inv["p"][j, :4, None]).max())
                                result["max_anchor_error"] = max(result["max_anchor_error"], err)
                                check(err < .001, "anchor reconstruction")
                                check((fields["geom"] == recovered[:, None]).all(), "D0 hit drift")
                            if copies == 1:
                                # All suffixes share the same counterfactual outcome.
                                fields = {key: np.repeat(v, r, axis=1) for key, v in fields.items()}
                            accumulate(result["counts"], source + "/" + arm, fields, eligible,
                                       lanes >= 0, direct, recovered, np)
            print("checked frames", i + 2, flush=True)
    check(len(result["counts"]) == 16, "incomplete comparisons")
    result["metrics"] = report_metrics(result["counts"], r)
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "pilot.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("PASS P2.1 smoke only. See pilot.json.")


if __name__ == "__main__":
    main()
