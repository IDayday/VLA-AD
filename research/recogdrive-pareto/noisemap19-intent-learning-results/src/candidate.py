"""Supplemental frozen P2 probes for seed 19. No truth labels are input to the planner."""
import os, sys, time
import numpy as np
import torch
from assemble import work, release, read, write, mf
from schedule import quota, empirical
import train8, cache8, bridge, dit


def restore_router(folder, model, ctx, rows):
    dev = model.ddim_t.device
    obj = torch.load(folder / "route.pt", map_location=dev, weights_only=True)
    head = torch.nn.Sequential(
        torch.nn.Linear(obj["mean"].numel(), 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 8),
    ).to(dev)
    head.load_state_dict(obj["head"])
    x = torch.as_tensor(train8.features(rows, ctx, 4), device=dev, dtype=torch.float32)
    with torch.no_grad():
        return (
            head(((x - obj["mean"]) / obj["std"]).clamp(-5, 5)).softmax(1).cpu().numpy()
        )


def run(i, tiny):
    t = time.monotonic()
    dest = work / ("dry" if tiny else f"candidate-{i}")
    dest.mkdir(exist_ok=False)
    base = work / "shards" / "pilot-19.43"
    calibration = read(release / "calibration.json")
    model, get = bridge.create()
    from roadset import init, raw, physical

    init()
    cache8._scorer()
    prior = dict(np.load(base / "balanced" / "prior.npz"))
    rows = cache8.load("cal" if tiny else "eval")
    prob = restore_router(base / "balanced", model, get, rows)
    if tiny:
        np.testing.assert_allclose(
            prob, np.load(base / "balanced" / "eval.npz")["prob"], rtol=0, atol=1e-6
        )
    indices = np.arange(2) if tiny else np.array_split(np.arange(len(rows)), 4)[i]
    nets = {}
    for a in ["balanced", "intent"]:
        net = dit.Adapter(model)
        net.load_state_dict(
            torch.load(
                base / a / a / "adapter-8.pt",
                map_location=model.ddim_t.device,
                weights_only=True,
            )
        )
        nets[a] = net.eval()
    result = []
    for j in indices:
        row = rows[j]["row"]
        pi = prob[j]
        buf = raw(row)

        def draw(ids, key, arm="balanced", control=False):
            keys = (
                key * 1000000
                + 32 * j
                + (np.ones(8, int) if control else np.arange(2, 18))
            )
            plans = []
            for k in range(0, len(ids), 4):
                plan = dit.sample(
                    model,
                    nets[arm],
                    get([row] * 4),
                    mf.encoding(ids[k : k + 4], arm, prior),
                    keys[k : k + 4].tolist(),
                )
                plans.append(plan.cpu().numpy())
            p = np.concatenate(plans)
            z, c = physical(buf, p)
            a = c.ego_state.rear_axle
            track = cache8._relative(z["x"][:, 5::5], [a.x, a.y, a.heading])
            lane = z["lane"]
            amb = (lane < 0).any(1)
            change = np.where(amb, -1, (lane != lane[:, :1]).any(1).astype(int))
            return np.column_stack(
                [
                    ids,
                    mf.classify(track),
                    mf.classify(p),
                    z["F"],
                    z["score"][:, 0],
                    z["score"][:, 1],
                    change,
                ]
            )

        # Frozen, separate measurement pool and privileged selector. Costs are additional.
        ref = draw(np.repeat(np.arange(8), 2), 239)
        chosen = (
            int(ref[np.argmax(np.where(ref[:, 3] > 0, ref[:, 4], -1)), 1])
            if ref[:, 3].any()
            else int(pi.argmax())
        )
        req, fallback = quota(pi, calibration["model"], calibration["threshold"])
        if not tiny:
            actual = empirical(
                pi, calibration["model"], read(release / "marginal.json")["table"]
            )
        row_out = {
            "ref": ref,
            "fallback": fallback,
            "selector_empty": not ref[:, 3].any(),
        }
        for key in (91, 137):
            if not tiny:
                row_out[f"empirical{key}"] = draw(actual, key)
            row_out[f"cover{key}"] = draw(req, key)
            row_out[f"privileged{key}"] = draw(np.full(16, chosen), key)
            for arm in nets:
                row_out[arm + str(key)] = draw(np.arange(8), key, arm, True)
        result.append(row_out)
    np.savez(
        dest / "out.npz",
        ix=indices,
        prob=prob[indices],
        **{k: np.stack([x[k] for x in result]) for k in result[0]},
    )
    write(
        dest / "run.json",
        dict(
            n=len(indices),
            requests=len(indices) * (112 if tiny else 144),
            seconds=time.monotonic() - t,
        ),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[-1] == "dry")
