"""Verify full streaming HUGSIM coverage and read the unchanged native scorer."""

import argparse
from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np

from hug_online_dec04 import ARMS, BETAS, RUNS
import spatial_vlm_hug_release as release
import zero_hug_protocol as protocol

PLAN = RUNS / "full-plan.json"
FULL = RUNS / "full"
SEED = 20261204


def roster():
    with patch.object(release, "PLAN", PLAN), patch.object(release, "POLICIES", ARMS):
        rows = release.sealed_coverage(FULL)
    scopes = {row[0] for row in rows}
    assert scopes == set(range(2180))
    return rows


def coverage(rows):
    by_domain = defaultdict(Counter)
    for _, case, _, support in rows:
        for arm in ARMS:
            stats = support[arm]
            assert stats["frames"] > 0
            assert stats["prior_used"] == (stats["frames"] - 1 if BETAS[arm] else 0)
            for field in ("frames", "prior_used", "changed"):
                by_domain[case["dataset"]][f"{arm}-{field}"] += stats[field]
    return {
        "status":"PASS_HUGSIM_STREAMING_COVERAGE", "pairs":len(rows), "episodes":3*len(rows),
        "configurations":len({case["scenario_id"] for _, case, _, _ in rows}),
        "reconstructions":len({case["reconstruction"] for _, case, _, _ in rows}),
        "plan_sha256":protocol.digest(PLAN), "scope":"full", "outcomes_used_for_acceptance":False,
        "per_domain_support":dict(by_domain),
    }


def summarize(rows):
    values = np.asarray([[score for score in modes] for _, modes in rows])
    assert np.isfinite(values).all()
    clusters = defaultdict(list)
    for index, (case, _) in enumerate(rows):
        clusters[case["reconstruction"]].append(index)
    difference = values[:, 1:, :] - values[:, :1, :]
    cluster_rows = [idx for _, idx in sorted(clusters.items())]
    sums = np.stack([difference[idx].sum(axis=0) for idx in cluster_rows])
    counts = np.asarray([len(idx) for idx in cluster_rows])
    samples = np.random.default_rng(SEED).integers(0, len(counts), size=(4096, len(counts)))
    draws = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)[:, None, None]
    bounds = np.quantile(draws, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    return {
        "sets":len(rows), "clusters":len(counts),
        "arm_means":{arm:dict(zip(protocol.METRICS, row.tolist())) for arm,row in zip(ARMS, values.mean(axis=0))},
        "paired_delta_vs_tracked":{arm:dict(zip(protocol.METRICS, row.tolist()))
                                  for arm,row in zip(ARMS[1:], difference.mean(axis=0))},
        "paired_95ci_vs_tracked":{arm:dict(zip(protocol.METRICS, row.tolist())) for arm,row in zip(ARMS[1:], bounds)},
    }


def main(action):
    rows = roster()
    covered = coverage(rows)
    path = FULL / "COVERAGE.json"
    if action == "verify":
        protocol.write(path, covered, immutable=True)
        return
    assert protocol.read(path) == covered
    scores = []
    for _, case, arms, _ in rows:
        outcomes = [protocol.read(arms[arm]) for arm in ARMS]
        scores.append((case, [[outcome[k] for k in protocol.METRICS] for outcome in outcomes]))
    domains = sorted({case["dataset"] for case, _ in scores})
    result = {
        "status":"PASS", "coverage":protocol.fingerprint(path), "primary":"hdscore",
        "primary_contrast":"online-001 vs tracked", "bootstrap_seed":SEED,
        "all":summarize(scores),
        "per_domain":{d:summarize([r for r in scores if r[0]["dataset"] == d]) for d in domains},
        "per_repeat":{str(n):summarize([r for r in scores if r[0]["noise"] == n]) for n in protocol.NOISES},
    }
    protocol.write(FULL / "RELEASE.json", result, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "release"))
    main(parser.parse_args().action)
