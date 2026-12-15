"""Decompose the paired corrected-heading transfer gap using native HUGSIM episodes."""

import numpy as np

from hug_pairs import OUT, T, read, sha, write


CONTROLLER = "corrected_heading_v1"
CANDIDATE = "local-same-epsilon-ungated"
BASELINES = ("expert", "compact-nominee", "local-nominee")
IDENTITY = ("first", "scenario", "seed", "session_seed", "controller", "reconstruction")


def load(arm):
    path = OUT / "episodes" / CONTROLLER / f"{arm}.json"
    item = read(path)
    if sha(T / item["source"]) != item["proof"] or len(item["episodes"]) != 436:
        raise ValueError(f"Unverified episode ledger for {arm}")
    rows = item["episodes"]
    ids = sorted(rows)
    design = [tuple(rows[i][k] for k in IDENTITY) for i in ids]
    metrics = np.array([[rows[i]["metrics"][k] for k in ("hdscore", "pdms", "rc")] for i in ids])
    if not np.allclose(metrics[:, 0], metrics[:, 1] * metrics[:, 2], atol=2e-7, rtol=0):
        raise ValueError("Native episode means did not satisfy HD = PDMS x route completion")
    return ids, design, metrics, sha(path)


def summarize(values, recording, rng):
    groups, index, counts = np.unique(recording, return_inverse=True, return_counts=True)
    sums = np.zeros((len(groups), values.shape[1]))
    np.add.at(sums, index, values)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    interval = np.quantile((draws @ sums) / (draws @ counts)[:, None], [.025, .975], axis=0)
    means = values.mean(0)
    return {"episodes": len(values), "reconstructions": len(groups),
            **{key: {"value": float(means[i]), "reconstruction_ci95": interval[:, i].tolist()}
               for i, key in enumerate(("observed", "quality", "route"))}}


def main():
    ids, identity, candidate, proof = load(CANDIDATE)
    recordings = np.array([x[-1] for x in identity])
    source = np.array([x.split("/", 1)[0] for x in recordings])
    groups = sorted(set(source))
    if len(groups) != 4 or len(set(recordings)) != 81:
        raise ValueError("Expected four capture domains and 81 reconstructions")
    measurements = {}
    proofs = {CANDIDATE: proof}
    for baseline in BASELINES:
        other_ids, other_identity, reference, proofs[baseline] = load(baseline)
        if other_ids != ids or other_identity != identity:
            raise ValueError("Non-identical starting conditions")
        quality = (candidate[:, 1] - reference[:, 1]) * (candidate[:, 2] + reference[:, 2]) / 2
        route = (candidate[:, 2] - reference[:, 2]) * (candidate[:, 1] + reference[:, 1]) / 2
        delta = candidate[:, 0] - reference[:, 0]
        if not np.allclose(quality + route, delta, atol=4e-7, rtol=0):
            raise ValueError("Per-episode decomposition failed")
        metrics = np.column_stack((delta, quality, route))
        rng = np.random.default_rng(271160)
        measurements[baseline] = {"all": summarize(metrics, recordings, rng)}
        for name in groups:
            selected = source == name
            measurements[baseline][name] = summarize(metrics[selected], recordings[selected], rng)
        if not np.isclose(sum(measurements[baseline][g]["observed"]["value"] *
                              measurements[baseline][g]["episodes"] for g in groups) / len(ids), delta.mean()):
            raise ValueError("Domain decomposition is inconsistent with the full score")
    write(OUT / "transfer-gap-components.json",
          {"candidate": CANDIDATE, "unit": "absolute HD (0--1)", "control": CONTROLLER,
           "quantity": "exact descriptive factorization of the observed score change",
           "native_ledgers": proofs, "candidate_minus_reference": measurements})
    for group, stats in measurements["expert"].items():
        print(group, stats["episodes"], *[round(stats[k]["value"], 5) for k in ("observed", "quality", "route")])


if __name__ == "__main__":
    main()
