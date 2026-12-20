"""Fresh evaluation draws for 31 different logs, without any router training."""

import argparse
import json
import time
from pathlib import Path
import os
import numpy as np
import torch
from export_bridge import checkpoint, cohort, file_sha
from test_panel import design
from train_pairs import (
    oracle,
    create,
    encode,
    solve,
    reference,
    enable,
    job,
    get_x,
    curve,
    ROOT,
    rows,
    index,
)

KEYS = (383113, 383117)


def extra():
    prior, _ = design()
    group = np.load(ROOT / "design/group.npy")
    split = np.load(ROOT / "design/split.npy")
    fold = np.load(Path(os.environ["NAV8"]) / "split.npy")
    logs = np.unique(group[prior])
    assert len(logs) == 31 and not set(group[cohort()]) & set(logs)
    assert not set(group[split == 0]) & set(logs)
    rng = np.random.default_rng(171207)
    good = (split == 1) & (fold == 0) & ~np.isin(np.arange(len(fold)), prior)
    ids = np.concatenate(
        [
            rng.choice(np.flatnonzero(good & (group == lab)), 20, replace=False)
            for lab in logs
        ]
    )
    assert len(ids) == len(set(ids)) == 620 and not set(prior) & set(ids)
    return ids


def run(root, name, epoch, workers, probe):
    dest = root / ("probe" if probe else "extra") / name
    dest.mkdir(exist_ok=True, parents=True)
    f = dest / "scored.npz"
    assert not f.exists()
    tm = time.monotonic()
    ids = extra()
    if probe:
        ids = ids[:8]
    ck, digest = checkpoint(name, epoch)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pool = oracle(ids, workers)
    try:
        model = create(name, "stage2")
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(
            {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()},
            strict=True,
        )
        del obj
        a = model.cuda().eval()
        with torch.no_grad():
            c, _ = encode(a, ids, None)
            pi = np.stack(
                [curve.route(a, get_x(i)).softmax(1)[0].cpu().numpy() for i in ids]
            )
            np.testing.assert_allclose(pi.sum(1), 1.0, atol=1e-6)
            tests = []
            stats = []
            hashes = []
            counts = []
            traces = []
            for j in range(0, len(ids), 16):
                ix = np.arange(j, min(j + 16, len(ids)))
                n = len(ix)
                tape = np.stack(
                    [
                        [
                            curve.rng(
                                str(rows[ids[i]]["token"]), k, "extension"
                            ).standard_normal((8, 16, 6, 8, 3), dtype=np.float32)
                            for k in KEYS
                        ]
                        for i in ix
                    ]
                )
                hashes.append(index(tape))
                items = []
                check = []
                with enable(a.action_head):
                    for key in range(len(KEYS)):
                        for start in [0, 8]:
                            part = (
                                tape[:, key, :, start : start + 8]
                                .reshape(n, 4, 16, 6, 8, 3)
                                .swapaxes(0, 1)
                            )
                            z = np.broadcast_to(
                                np.repeat(np.arange(8), 8).reshape(4, 1, 16), (4, n, 16)
                            ).copy()
                            d = dict(z=z, eps=part[:, :, :, 0], innov=part[:, :, :, 1:])
                            p, _ = solve(
                                a.action_head, c, torch.as_tensor(ix, device="cuda"), d
                            )
                            items.append(p.reshape(n, 8, 8, 8, 3))
                            if j == 0 or j % 128 == 0 or j + n == len(ids):
                                check.append((d, p))
                for d, p in check:
                    tests.append(reference(a, ids, ix, d, p))
                points = np.stack(
                    [np.concatenate(items[q : q + 2], 2) for q in (0, 2)], 1
                )
                assert points.shape == (n, 2, 8, 16, 8, 3)
                assert np.isfinite(points).all()
                data, flags = zip(
                    *pool.map(job, zip(ix, points.reshape(n, 256, 8, 3)), chunksize=1)
                )
                stats.append(np.stack(data).reshape(n, 2, 8, 16, 9))
                traces.append(points)
                counts.extend(flags)
                if j % 128 == 0:
                    print(
                        name,
                        j + n,
                        round(time.monotonic() - tm, 2),
                        max(tests),
                        flush=True,
                    )
    finally:
        pool.close()
        pool.join()
    s = np.concatenate(stats)
    assert np.isfinite(s).all() and np.isin(s[..., 8], range(8)).all()
    np.testing.assert_array_equal(
        s[..., 7], (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
    )
    with f.with_suffix(".part").open("wb") as fp:
        np.savez(
            fp,
            idx=ids,
            keys=KEYS,
            pi=pi,
            score=s[..., :7],
            F=s[..., 7].astype(bool),
            y=s[..., 8].astype(np.int8),
            plans=np.concatenate(traces),
            fold=np.full(len(ids), 3),
            flags=counts,
        )
    f.with_suffix(".part").replace(f)
    result = dict(
        name=name,
        epoch=epoch,
        checkpoint=digest,
        hash=index(ids),
        tape=index(np.asarray(hashes)),
        code=file_sha(Path(__file__)),
        file=file_sha(f),
        keys=KEYS,
        frames=len(ids),
        tests=len(tests),
        max_abs=max(tests),
        full_original=int(s[..., 0].size),
        flags=np.sum(counts, axis=0).tolist(),
        seconds=time.monotonic() - tm,
    )
    (dest / "scored.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, "complete", result["full_original"], result["flags"], result["max_abs"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=("D0", "neg"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--probe", action="store_true")
    run(**vars(p.parse_args()))
