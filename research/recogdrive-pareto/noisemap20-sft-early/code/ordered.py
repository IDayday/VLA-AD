"""Paired same-request interventions. The pair index determines the shared innovations."""
import argparse, time, sys, os, json
from pathlib import Path
import numpy as np
import torch
from curve import read, run, create
from score_curve import replay, work, root, group

base = root / "ordered"
tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")


def summarize(data):
    gap = np.array([r["gap"] for r in data])
    lo = np.array([r["near_group"] for r in data])
    hi = np.array([r["far_group"] for r in data])
    out = dict(
        pairs=len(data), near_logs=len(np.unique(lo)), far_logs=len(np.unique(hi))
    )
    if not data:
        return out
    # Each pair contributes half to the near and half to the far log; reduce keys first.
    def measure(x):
        x = np.asarray(x).reshape(len(data), -1).mean(1)
        return float(
            np.mean(
                [
                    np.mean(np.tile(x, 2)[np.r_[lo, hi] == g])
                    for g in np.unique(np.r_[lo, hi])
                ]
            )
        )

    hit = np.asarray([r["hit"] for r in data])
    delta = np.asarray([r["delta"] for r in data])
    out.update(
        mean_gap_m=measure(gap),
        mean_abs_speed_delta_m_s=measure([r["dv"] for r in data]),
        both_F_match=measure(hit),
        correct_signed_and_matched=measure(hit & (delta > 0)),
        correct_margin_and_matched=measure(hit & (delta >= 0.5)),
        signed_m_all=measure(delta),
        signed_m_zero_failed=measure(hit * delta),
        counts=np.bincount([r["k"] for r in data], minlength=8).tolist(),
    )
    return out


@torch.inference_mode()
def evaluate(arm, epoch, seed):
    a = create(arm, "il" if epoch == 0 else "stage2")
    if epoch:
        ck = torch.load(
            root / f"formal/{arm}-{seed}/epoch{epoch}.ckpt",
            map_location="cpu",
            weights_only=False,
        )
        a.load_state_dict(
            {k.removeprefix("agent."): v for k, v in ck["state_dict"].items()},
            strict=True,
        )
        del ck
    a.cuda().eval()
    result = {}
    for fold, keys in [(1, [43]), (2, [91, 137])]:
        manifest = json.loads((base / f"fold{fold}.json").read_text())
        data = []
        for j, (a1, a2, z, dv, gap, sep) in enumerate(manifest["pairs"]):
            batch = []
            for i in (a1, a2):
                x = read(i, str(tokens[i]))
                p, _ = run(a, x, f"environment-{fold}-{j}", keys, 0, False)
                y = p[np.arange(len(keys)) * 8 + z]
                m, f, labels, _, dist = work((i, y))
                batch.append((f & (labels == z), dist))
            data.append(
                dict(
                    k=z,
                    gap=gap,
                    dv=dv,
                    near_group=group[a1],
                    far_group=group[a2],
                    hit=batch[0][0] & batch[1][0],
                    delta=batch[1][1] - batch[0][1],
                )
            )
        result[fold] = dict(
            eligible=manifest["eligible"],
            front=manifest["front"],
            all=summarize(data),
            by_class={k: summarize([r for r in data if r["k"] == k]) for k in range(4)},
        )
    return result


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    replay.init()
    for spec in sys.argv[1:]:
        st = time.time()
        arm, seed, epoch = spec.split("-")
        dest = base / f"{spec}.json"
        if dest.exists():
            continue
        result = evaluate(arm, int(epoch), int(seed))
        dest.write_text(json.dumps(result, allow_nan=False))
        print(spec, result[2]["all"], time.time() - st, flush=True)
