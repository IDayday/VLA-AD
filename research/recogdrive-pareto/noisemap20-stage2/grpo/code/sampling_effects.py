"""Apply group statistics to matched trajectories without fitting or selecting a policy."""
import json
from pathlib import Path
import os
import argparse
import numpy as np
from contrasts import intervals, digest


def compute(x, requested):
    v, nc, dac, prog, ttc, comfort, ddc, f, y = np.moveaxis(x, -1, 0)
    assert f.shape[1:] == (4, 16)
    f = f.astype(bool)
    np.testing.assert_array_equal(f, (x[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    np.testing.assert_allclose(
        v, nc * dac * (5 * prog + 5 * ttc + 2 * comfort) / 12, atol=1.0e-7
    )
    native = nc * dac * (10 * prog + 5 * ttc + 2 * comfort) / 17.0
    gate = (nc == 1) & (dac == 1)
    assert not (f & ~gate).any()
    shaped = np.where(gate, native + 0.05 * prog, -0.5 + 0.05 * native)
    st = shaped.std(axis=-1, ddof=1)
    delta = shaped - shaped.mean(axis=-1, keepdims=True)
    standardized = delta / np.maximum(st[..., None], 0.05)
    adv = np.where(
        gate,
        np.maximum(standardized, 0) + 0.2 * np.minimum(standardized, 0),
        -1 + np.minimum(standardized, 0),
    )
    weight = np.where(
        gate.all(-1) & (st <= 0.02), 0.2, np.where(~gate.any(-1), 0.25, 1.0)
    )
    pos = (adv * weight[..., None]) > 1e-6
    best = v.argmax(-1)
    by_reward = shaped.argmax(-1)

    def pick(x):
        return np.take_along_axis(x, by_reward[..., None], -1)[..., 0]

    regret = v.max(-1) - pick(v)
    data = dict(
        V1=v,
        stage3=native,
        F=f,
        gate=gate,
        gate_not_F=gate & ~f,
        NC=nc,
        DAC=dac,
        TTC=ttc,
        comfort=comfort,
        DDC=ddc,
        progress=prog,
        gate_fails_TTC=gate & (ttc < 0.999999),
        gate_fails_comfort=gate & (comfort < 0.999999),
        gate_fails_DDC=gate & (ddc < 0.999999),
        R=f * v,
        low_std=st < 0.02,
        zero_contrast=np.ptp(adv, axis=-1) <= 1.0e-6,
        positive=pos,
        positive_not_F=pos & ~f,
        best_utility_not_F=~pick(f),
        best_index_diff=best != by_reward,
        V1_regret=regret,
        nonzero_regret=regret > 1e-6,
        has_F90=(f & (v >= 0.9)).any(-1),
        best_R=(v * f).max(-1),
    )
    if requested.min() >= 0:
        hit = y == requested[:, None, None]
        data.update(
            hit=hit,
            M=f & hit,
            MP=f * hit * prog,
            positive_M=pos & hit & f,
            positive_mismatch=pos & ~hit,
            has_M90=(hit & f & (v >= 0.9)).any(-1),
        )
    return {k: a.astype(float) for k, a in data.items()}


def run(src):
    d = np.load(src / "score.npz")
    proof = json.loads((src / "inputs.json").read_text())
    assert proof["score"] == digest(src / "score.npz")
    names = d["names"].tolist()
    cells = d["cells"].tolist()
    assert cells == ["deploy", "floor", "clip", "both"]
    assert d["score"].shape == (384, len(names), 4, 16, 9)
    g = np.load(Path(os.environ["P1"]) / "design/group.npy")[d["ids"]]
    assert not set(g[:128]) & set(g[128:])
    report = dict(
        epoch=int(d["epoch"]), sha=proof, arms={}, score_calls=d["score"].size // 9
    )
    for j, name in enumerate(names):
        data = compute(d["score"][:, j], d["z"][:, j])
        summary = {}
        for stage, index in [("dev", slice(0, 128)), ("held", slice(128, None))]:
            ci, means = intervals(g[index])
            group = {"logs": len(set(g[index])), "n": len(g[index])}
            for k, cell in enumerate(cells):
                group[cell] = {
                    m: float(means(q[index, k]).mean()) for m, q in data.items()
                }
            for title, left, right in [
                ("both_vs_deploy", 3, 0),
                ("clip_vs_deploy", 2, 0),
                ("floor_vs_deploy", 1, 0),
            ]:
                group[title] = {
                    m: ci(q[index, left] - q[index, right])
                    for m, q in data.items()
                    if m
                    in [
                        "V1",
                        "F",
                        "M",
                        "MP",
                        "R",
                        "TTC",
                        "comfort",
                        "progress",
                        "DAC",
                        "NC",
                        "has_F90",
                        "has_M90",
                        "best_R",
                        "low_std",
                        "positive_not_F",
                    ]
                }
            group["cross"] = {
                m: ci(q[index, 3] - q[index, 1] - q[index, 2] + q[index, 0])
                for m, q in data.items()
                if m in ["V1", "F", "M"]
            }
            summary[stage] = group
        report["arms"][name] = summary
        a = summary["held"]
        print(
            name,
            "V1 F M gate",
            [
                [round(a[t].get(k, 0.0), 2) for k in ("V1", "F", "M", "gate")]
                for t in ("deploy", "both")
            ],
            "gate-F",
            round(a["both"]["gate_not_F"], 2),
            "positive-F",
            round(a["both"]["positive_not_F"], 2),
        )
        if name == "D0":
            print(
                {
                    t: {k: np.round(a[t][k], 2).tolist() for k in ("V1", "F", "M")}
                    for t in (
                        "both_vs_deploy",
                        "floor_vs_deploy",
                        "clip_vs_deploy",
                        "cross",
                    )
                }
            )
    (src / "effects.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    run(parser.parse_args().work)
