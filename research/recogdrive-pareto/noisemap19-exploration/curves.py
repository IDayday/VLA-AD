"""Paired learning-curve comparison. One equally weighted value per log × seed × budget.
Require a complete rectangle and explicit budget zero. Missing runs are not dropped.
"""
import argparse
import csv
import json
import numpy as np


def compare(rows, treatment, control, horizon, seed=20261219, draws=4000):
    if treatment == control or horizon <= 0 or draws < 100:
        raise ValueError("two different arms, positive budget and >=100 resamples required")
    data = {}
    for r in rows:
        t = int(r['budget'])
        if t < 0:
            raise ValueError("negative budget")
        if r['arm'] not in (treatment, control) or t > horizon:
            continue
        key = (r['arm'], r['seed'], r['log'], t)
        if key in data or not np.isfinite(float(r['value'])):
            raise ValueError(f'duplicate or invalid row {key}')
        data[key] = float(r['value'])
    _, seeds, logs, budget = [sorted(set(k[i] for k in data)) for i in range(4)]
    if (len(seeds) < 2 or len(logs) < 2 or budget[0] != 0 or
            budget[-1] != horizon or len(budget) < 3):
        raise ValueError('need multiple seeds/logs and a curve from 0 to horizon')
    try:
        a, b = [np.array([[[data[arm, s, x, t] for t in budget]
                            for x in logs] for s in seeds]) for arm in (treatment, control)]
    except KeyError as e:
        raise ValueError("unpaired or incomplete curve grid") from e
    if not np.allclose(a[:, :, 0], b[:, :, 0], atol=1e-8, rtol=0):
        raise ValueError("require identical starting policy and evaluation keys")
    delta = a-b
    area = ((delta[:, :, :-1]+delta[:, :, 1:])*np.diff(budget)/2).sum(-1)/horizon
    rng = np.random.default_rng(seed)

    def weights(n):
        return rng.multinomial(n, np.ones(n)/n, size=draws)/n

    ws, wx = weights(len(seeds)), weights(len(logs))

    def stats(z):
        boot = ((ws @ z)*wx).sum(1)
        return dict(mean=float(z.mean()), by_seed=z.mean(1).tolist(),
                    crossed_percentile95=np.percentile(boot, [2.5, 97.5]).tolist())

    return dict(arm=treatment, control=control, budget=budget,
                seeds=seeds, n_logs=len(logs), delta=delta.mean((0, 1)).tolist(),
                mean_area_difference=stats(area), final_difference=stats(delta[:, :, -1]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('csv_path')
    cli.add_argument('treatment')
    cli.add_argument('control')
    cli.add_argument('horizon', type=int)
    args = cli.parse_args()
    with open(args.csv_path, newline='') as f:
        out = compare(csv.DictReader(f), args.treatment, args.control, args.horizon)
    print(json.dumps(out, indent=2, allow_nan=False))
