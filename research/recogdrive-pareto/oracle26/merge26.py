"""Resolve all per-plan single-frame metrics and all per-frame initial states."""

import io, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import base26 as b
from base26 import N, W, raw, read, save


def packed(f):
    with np.load(io.BytesIO(raw(f))) as a:
        return dict(a)


def merge():
    b.common()
    kind = read("kind")
    n = len(kind)
    I = np.full((N, 11), np.nan)
    M = np.full((n, 8), np.nan)
    ids = np.repeat(np.arange(N), np.diff(b.off))
    audit = dict(
        supplemental_rows=0,
        supplemental_plans=0,
        existing_rows=0,
        existing_plans=0,
        cache_rows=0,
        scalar_fallback=0,
        prefix_fallback=0,
        replay_error=0.0,
        overlap=0,
        init_delta=0.0,
    )

    def state(rows, z):
        assert np.isfinite(z).all()
        both = np.isfinite(I[rows, 0])
        if both.any():
            delta = float(np.max(abs(I[rows[both]] - z[both])))
            audit["overlap"] += int(both.sum())
            audit["init_delta"] = max(delta, audit["init_delta"])
            assert delta < 1e-7, (delta, rows[both][:3])
        I[rows] = z

    for name, count, step in [("new", 15319, 32), ("existing", 18072, 24), ("initial", 16196, 48)]:
        paths = [W / name / f"{k:05}.npz" for k in range(0, count, step)]
        while not paths[-1].exists():
            time.sleep(5)

        def wait(p):
            for _ in range(60):
                if p.exists():
                    return packed(p)
                time.sleep(3)
            raise FileNotFoundError(p)

        print(name, time.ctime(), flush=True)
        with ThreadPoolExecutor(6) as pool:
            for d in pool.map(wait, paths):
                if name == "initial":
                    audit["cache_rows"] += len(d["idx"])
                    audit["prefix_fallback"] += int(d["fallback"])
                    state(d["idx"], d["z"])
                    continue
                ix = d["ix"]
                assert len(ix) == len(np.unique(ix)) and np.isnan(M[ix]).all()
                assert ((kind[ix] >= 3) == (name == "new")).all()
                M[ix] = d["met"]
                if name == "new":
                    rows, first = np.unique(ids[ix], return_index=True)
                    assert np.array_equal(rows, d["rows"])
                    state(rows, d["z"][first, 0])
                    audit["supplemental_rows"] += len(rows)
                    audit["supplemental_plans"] += len(ix)
                    audit["scalar_fallback"] += int(d["scalar"].sum())
                    audit["replay_error"] = max(audit["replay_error"], float(d["gt_err"].max()))
                else:
                    take = np.isfinite(d["initial"][:, 0])
                    state(d["idx"][take], d["initial"][take])
                    audit["existing_rows"] += len(d["idx"])
                    audit["existing_plans"] += len(ix)
        print(audit, flush=True)
    assert np.isfinite(I).all() and np.isfinite(M).all()
    assert M.min() >= 0 and M.max() <= 1.0000001
    assert audit["existing_plans"] + audit["supplemental_plans"] == n == 6361295
    assert audit["existing_rows"] == N
    save(W / "inputs.npz", I=I, M=M)
    (W / "merge.json").write_text(json.dumps(audit, indent=2))
    print("done", time.ctime())


if __name__ == "__main__":
    merge()
