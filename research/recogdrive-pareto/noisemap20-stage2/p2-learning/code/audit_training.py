"""Replay each frozen-planner allocation update with the stored random tape and reward table."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
from route import batches
from train_pairs import inputs, randomize
from router_lab import context
from export_bridge import file_sha


def audit(root, model, seed, limit, epoch):
    src = root / model / str(seed)
    cfg = json.loads((src / "config.json").read_text())
    ids, pi = inputs(epoch)
    x, b = context({"pi": pi})
    assert cfg["code"] == file_sha(Path(__file__).with_name("train_pairs.py"))
    assert cfg["protocol"] == file_sha(Path(__file__).with_name("protocol.md"))
    assert (
        cfg["observations"]
        == hashlib.sha256(np.ascontiguousarray(pi).tobytes()).hexdigest()
    )
    assert cfg["ids"] == hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()
    seq = batches(seed, len(ids))
    w = np.zeros((4, 17, 8))
    maxgrad = 0.0
    replay = 0.0
    score_err = 0.0
    planerr = 0.0
    reports = []
    total = {}
    for step in range(25, limit + 1, 25):
        f = src / f"step-{step:04}.npz"
        rec = json.loads(f.with_suffix(".json").read_text())
        assert rec["sha"] == file_sha(f)
        reports.append(rec)
        with np.load(f) as a:
            k = step - 25
            np.testing.assert_array_equal(a["idx"], seq[k:step])
            np.testing.assert_array_equal(a["step"], np.arange(k + 1, step + 1))
            np.testing.assert_array_equal(a["before"][0], w)
            np.testing.assert_array_equal(a["before"][1:], a["after"][:-1])
            w = a["after"][-1]
            local = x[a["idx"]]
            pred = b[a["idx"]][:, None] + np.einsum(
                "tnf,tafk->tank", local, a["before"]
            )
            p = np.exp(pred - pred.max(-1, keepdims=True))
            p = p / p.sum(-1, keepdims=True)
            np.testing.assert_allclose(a["p"], p, atol=1.0e-13)
            r = {
                k: a[k]
                for k in [
                    "q",
                    "qslot",
                    "u",
                    "z",
                    "iw",
                    "eps",
                    "innov",
                    "log_target",
                    "log_behavior",
                    "log_marginal",
                ]
            }
            for j in range(25):
                idx = seq[k + j]
                d = randomize(a["before"][j], x[idx], b[idx], seed, k + j + 1)
                for name, value in r.items():
                    np.testing.assert_array_equal(value[j], d[name])
            np.testing.assert_allclose(
                np.exp(r["log_target"] - r["log_marginal"]), r["iw"], rtol=2.0e-12
            )
            replay = max(
                replay,
                float(
                    np.abs(np.log(r["iw"]) - r["log_target"] + r["log_marginal"]).max()
                ),
            )
            raw = a["preclip"]
            plan = (np.clip(raw, -1, 1) + 1) / 2 * np.array(
                [66.74, 42.0, 3.53], dtype="f"
            ) - np.array([1.57, 19.68, 1.67], dtype="f")
            planerr = max(planerr, float(np.max(np.abs(plan - a["plans"]))))
            assert planerr < 2.0e-5
            s = a["table"]
            assert s.shape == (25, 4, 16, 16, 9) and np.isfinite(s).all()
            v, nc, dac, ep, ttc, c, ddc, passed, y = np.moveaxis(s, -1, 0)
            np.testing.assert_array_equal(
                passed, (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
            )
            score_err = max(
                score_err,
                float(np.abs(v - nc * dac * (5 * ep + 5 * ttc + 2 * c) / 12).max()),
            )
            assert score_err < 1e-6
            reward = passed * v
            z = r["z"]
            psel = np.take_along_axis(p, z, axis=-1)
            qimp = psel / np.take_along_axis(r["q"], z, axis=-1)
            direction = np.eye(8)[z] - p[:, :, :, None, :]
            g = (
                np.einsum(
                    "tnf,tank,tankz->tafz", local, qimp * (reward - 0.7), direction
                )
                / 256.0
            )
            maxgrad = max(maxgrad, float(np.max(np.abs(g - a["grad"]))))
            np.testing.assert_allclose(a["after"], a["before"] + 0.1 * g, atol=1.0e-12)
            assert maxgrad < 1.0e-10
            hit = z == y
            useful = hit & (reward >= 0.9)
            coverage = ((np.eye(8, dtype=bool)[z] & useful[..., None]).any(-2)).sum(-1)
            p0 = np.exp(b[a["idx"]])[:, None, ...]
            div = np.sum(p * np.log(p / p0), axis=-1)
            metrics = dict(
                F=passed,
                M=passed * hit,
                R=reward,
                NC=nc,
                PDMS=v,
                score90=useful,
                covered=coverage,
                group_constant=np.ptp(reward, -1) <= 1.0e-12,
                best=reward.max(-1),
                weight2=qimp * qimp,
                ess=(np.square(qimp.sum(-1)) / np.sum(qimp * qimp, -1)) / 16.0,
                KL=div,
                final_clip=np.abs(raw.reshape(25, 16, 4, 16, 8, 3).swapaxes(1, 2)) > 1,
                innovation_clip=np.abs(r["innov"]) > 1,
                grad_norm=np.linalg.norm(g, axis=(-1, -2)),
            )
            for key, a0 in metrics.items():
                reduced = a0.reshape(25, 4, -1).mean((0, 2))
                total[key] = total.get(key, np.zeros(4)) + reduced
    assert len(reports) == limit // 25
    summary = {k: (v / len(reports)).tolist() for k, v in total.items()}
    r = dict(
        arm=model,
        seed=seed,
        steps=limit,
        order=cfg["schedule"],
        observations=cfg["observations"],
        generator=cfg["generator"],
        code=cfg["code"],
        draws=limit * 16 * 16 * 4,
        statistics=summary,
        max_weight_replay=replay,
        max_gradient=maxgrad,
        max_plan=planerr,
        max_score=score_err,
        score_speed_checks=sum(q["compared"] for q in reports),
        differed=sum(q["different_fast_check"] for q in reports),
        max_direct=max(v[1] for q in reports for v in q["checks"]),
        peak_gib=max(q["peak_gib"] for q in reports),
        seconds=sum(q["seconds"] for q in reports),
        history=hashlib.sha256("".join(q["sha"] for q in reports).encode()).hexdigest(),
    )
    target = src / f"verified-{limit}.json"
    target.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(model, seed, limit, maxgrad, r["max_direct"], r["differed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=["D0", "neg"])
    p.add_argument("seed", type=int)
    p.add_argument("limit", type=int)
    p.add_argument("--epoch", type=int, default=50)
    a = p.parse_args()
    audit(a.root, a.model, a.seed, a.limit, a.epoch)
