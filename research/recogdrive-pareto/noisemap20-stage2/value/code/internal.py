"""Evaluate both rules on the small readout's internal split. No deployment folds used for fitting or comparisons here."""
from pathlib import Path
import argparse, json, torch, numpy as np
from fit_value import inputs, Readout, SEEDS, digest
from progress import choose


def run(folder, out):
    ids, x, y, _, _, train, val, groups, h = inputs(folder)
    assert len(val) == 1646 and len(train) == 6546
    with np.load(folder / "labels.npz") as f:
        d = f["score"][:, :24]
        residual = (12 * d[..., 0] - 7 - 5 * d[..., 3]) * d[..., 7]
        assert np.max(abs(residual)) < 1.0e-6
        sorted_idx = np.argsort(f["row"])[val]
        s = d[sorted_idx].reshape(len(val), 3, 8, 9)
    values = []
    with torch.inference_mode():
        for seed in SEEDS:
            c = torch.load(
                folder / f"readout-{seed}.pt", map_location="cpu", weights_only=True
            )
            assert c["generator"] == h
            m = Readout()
            m.load_state_dict(c["model"], strict=True)
            m.eval()
            values.append(m(((x[val] - c["mean"]) / c["sd"]).clip(-6.0, 6.0)).numpy())
    pred = np.mean(values, axis=0)
    pi = x[val, -8:].numpy()
    modes = dict(
        observed=pi.argmax(1), readout=pred[..., 0].argmax(1), progress=choose(pred, pi)
    )
    result = dict(
        max_identity_error=float(np.max(abs(residual))),
        total=int(residual.size),
        frames=len(val),
        logs=len(np.unique(groups[ids[val]])),
        choices={},
    )
    for name, q in modes.items():
        a = s[np.arange(len(q))[:, None], np.arange(3), q[:, None]]
        f = a[..., 7]
        score = a[..., 0]
        prog = a[..., 3]
        stats = dict(
            F=f,
            PDMS=score,
            R=score * f,
            progress=prog,
            good80=f * (score >= 0.8),
            FP=prog * f,
        )
        result["choices"][name] = dict(
            selected=np.bincount(q, minlength=8).tolist(),
            **{k: float(u.mean()) for k, u in stats.items()},
        )
    print(
        folder.name,
        {
            k: [round(r[j], 4) for j in ["F", "PDMS", "progress", "good80"]]
            for k, r in result["choices"].items()
        },
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    opt = ap.parse_args()
    run(**vars(opt))
