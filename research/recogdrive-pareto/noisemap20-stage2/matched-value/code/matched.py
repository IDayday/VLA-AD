"""Keep the existing architecture and sample budget. Change only training outcomes and selection."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from fit_value import SEEDS, fit, inputs, digest, Readout


def rules(pred, probs):
    assert pred.shape[:-1] == probs.shape and probs.shape[-1] == 8
    assert np.isfinite(pred).all() and np.isfinite(probs).all() and (probs >= 0).all()
    f = pred[..., 2]
    m = np.minimum(pred[..., 1], f)
    mp = np.minimum(pred[..., 0], m)
    base = probs.argmax(axis=-1)

    def anchor(v):
        return np.take_along_axis(v, base[..., None], axis=-1)

    def pick(v):
        return np.where(v == v.max(-1, keepdims=True), probs, -1).argmax(-1)

    ok = (m >= anchor(m)) & (f >= anchor(f))
    guarded = pick(np.where(ok, mp, -np.inf))
    assert np.all(np.take_along_axis(ok, guarded[..., None], -1))
    return np.stack((base, guarded, pick(mp)), axis=-1)


def train(src, out):
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "fit.json").exists()
    ids, x, _, held, _, keep, check, group, h = inputs(src)
    old = json.loads((src / "fit.json").read_text())
    assert old["generator"] == h and old["labels"] == digest(src / "labels.npz")
    with np.load(src / "labels.npz") as data:
        ix = np.argsort(data["row"])
        np.testing.assert_array_equal(data["row"][ix], ids)
        s = data["score"][ix, :24].reshape(-1, 3, 8, 9)
    m = (s[..., 8] == np.arange(8)) * s[..., 7]
    y = torch.from_numpy(
        np.stack((m * s[..., 3], m, s[..., 7]), axis=-1).mean(1).astype("f")
    )
    assert (y[:, :, 0] <= y[:, :, 1]).all() and (y[:, :, 1] <= y[:, :, 2]).all()
    assert len(check) == 1646 and len(keep) == 6546
    mu = x[keep].mean(0)
    sd = x[keep].std(0, unbiased=False).clamp_min(1.0e-5)
    u = ((x - mu) / sd).clamp(-6, 6)
    logs = []
    outpred = []
    for seed in SEEDS:
        ck = out / f"readout-{seed}.pt"
        rec = fit(seed, u, y, keep, check, ck, mu, sd, h)
        # Historical loss-column names in fit_value refer only to column order.
        rec["history"] = [
            dict(
                epoch=d["epoch"], train=d["train"], MP=d["R"], M=d["F"], F=d["progress"]
            )
            for d in rec["history"]
        ]
        logs.append(rec)
        w = torch.load(ck, map_location="cpu", weights_only=True)
        net = Readout()
        net.load_state_dict(w["model"], strict=True)
        net.eval()
        with torch.no_grad():
            outpred.append(net(u[check]).numpy())
        print(seed, rec["epoch"], rec["mse"], flush=True)
    yobs = y[check].numpy()
    q = rules(np.asarray(outpred).mean(0), x[check, -8:].numpy())
    diagnostic = {}
    for j, n in enumerate(["D0", "MatchFloor", "MatchOnly"]):
        pick = q[:, j]
        diag = np.arange(len(check)), pick
        diagnostic[n] = dict(
            changed=float((pick != q[:, 0]).mean()),
            MP_M_F=yobs[diag].mean(0).tolist(),
            PDMS=float(s[check, :, :, 0].mean(1)[diag].mean()),
        )
    doc = dict(
        seeds=logs,
        training_calls_reused=8192 * 24,
        additional_training_calls=0,
        generator=h,
        observations=x.shape[1],
        split=[len(keep), len(check), len(held)],
        logs=[len(np.unique(group[ids][idx])) for idx in (keep, check)],
        training_hash=old["training_hash"],
        validation_hash=old["validation_hash"],
        labels=old["labels"],
        targets=["MP", "M", "F"],
        early_stopping_split=diagnostic,
    )
    dest = out / "fit.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    tmp.replace(dest)
    print(diagnostic, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("src", type=Path)
    arg.add_argument("out", type=Path)
    args = arg.parse_args()
    train(args.src, args.out)
