"""Paired, per-key and control checks. Never use scores to choose a deployment request."""
from pathlib import Path
import argparse, json, os
import numpy as np
import one
from merge import PRIMARY, EXTRA


def write(path, x):
    path.write_text(json.dumps(x, allow_nan=False, separators=(",", ":")) + "\n")


def compare(old, new):
    if isinstance(old, dict):
        assert old.keys() == new.keys()
        return max(compare(old[k], new[k]) for k in old)
    err = float(np.max(np.abs(np.array(old) - np.array(new))))
    assert err < 1.0e-6, err
    return err


def main(work, dest, extra):
    dest.mkdir(exist_ok=True, parents=True)
    group = np.load(Path(os.environ["P1"]) / "design/group.npy")
    src = work / ("extended" if extra else "fresh")
    with np.load(src / "replay.npz", allow_pickle=False) as d:
        names = d["names"].tolist()
        assert names == list(PRIMARY + (EXTRA if extra else ()))
        np.testing.assert_array_equal(d["keys"], one.KEYS)
        z = d["choices"]
        ids, fold, turn = d["parts"].T

        def unpack(k):
            v = d[k]
            return v.reshape(
                len(ids), len(names), len(one.KEYS), *v.shape[2:]
            ).swapaxes(0, 1)

        s, f, y = [unpack(k) for k in ("score", "F", "y")]
        assert s.shape == (len(names), 512, 4, 7)
        ck = dict(zip(names, d["sha"].tolist()))
    ref = json.loads((work / "fresh/one.json").read_text())
    assert all(ref["checkpoint"][k] == ck[k] for k in PRIMARY)
    if extra:
        write(dest / "additional-checkpoints.json", ck)
    else:
        write(dest / "one.json", ref)
    err = 0.0
    for a, b, n, tag in [
        (1, 0, 128, "dev"),
        (1, 1, 64, "dev_turn"),
        (2, 0, 256, "natural"),
        (2, 1, 64, "turn"),
    ]:
        mask = (fold == a) & (turn == b)
        assert int(mask.sum()) == n
        v, ok, label, choice = s[:, mask], f[:, mask], y[:, mask], z[:, mask]
        g = group[ids[mask]]
        res = one.aggregate(v, ok, label, choice, names, g)
        check = dict(res)
        check["models"] = {name: res["models"][name] for name in PRIMARY}
        err = max(err, compare(ref[tag], check))
        if extra:
            high = ["High", "HighR", "HighFP"]
            idx = [names.index(k) for k in high]
            paired = one.aggregate(v[idx], ok[idx], label[idx], choice[idx], high, g)
            q = dict(vs_D0={k: res["models"][k] for k in EXTRA}, vs_High=paired)
            write(dest / (tag + "-additional.json"), q)
        fold_metrics = {}
        for i, name in enumerate(names):
            if (name in EXTRA) != extra:
                continue
            hits = label[i] == choice[i, :, None]
            p = v[i, ..., 0]
            passed = ok[i].astype(bool)
            table = dict(
                PDMS=p,
                F=passed,
                R=p * passed,
                progress=v[i, ..., 3],
                FP=v[i, ..., 3] * passed,
                NC=v[i, ..., 1],
                DAC=v[i, ..., 2],
                TTC=v[i, ..., 4],
                comfort=v[i, ..., 5],
                direction=v[i, ..., 6],
                pass90=passed & (p >= 0.9),
                pass_below80=passed & (p < 0.8),
            )
            if name != "B":
                table.update(hit=hits, feasible_hit=hits & passed)
            vals = {
                k: np.stack([m[g == u].mean(0) for u in np.unique(g)]).mean(0).tolist()
                for k, m in table.items()
            }
            for k, t in vals.items():
                if k in res["models"][name]["level"]:
                    np.testing.assert_allclose(
                        np.mean(t), res["models"][name]["level"][k][0], atol=1e-7
                    )
            fold_metrics[name] = dict(
                requests=np.bincount(choice[i].astype(int), minlength=8).tolist()
                if name != "B"
                else None,
                changes=int((choice[i] != choice[0]).sum()) if name != "B" else None,
                values=vals,
                pass_transitions=np.bincount(
                    (2 * ok[0].astype(int) + passed.astype(int)).ravel(), minlength=4
                )
                .reshape(2, 2)
                .tolist(),
            )
        write(
            dest / (tag + ("-additional" if extra else "") + "-keys.json"), fold_metrics
        )
    print("matched one.json", err)
    write(
        dest / ("extended-parity.json" if extra else "main-parity.json"),
        dict(max_aggregate_deviation=err),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--extra", action="store_true")
    main(**vars(a.parse_args()))
