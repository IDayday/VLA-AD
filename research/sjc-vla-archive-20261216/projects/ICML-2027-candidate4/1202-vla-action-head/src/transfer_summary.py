"""Summarize completed episodes with scene-paired, reconstruction-clustered uncertainty."""
from collections import defaultdict

import numpy as np


METRICS = ("hdscore", "pdms", "nc", "dac", "ttc", "c", "rc")
BOOTSTRAP_SEED = 20261008


def summarize(episodes, models):
    by_scenario = defaultdict(list)
    for row in episodes:
        job = row["job"]
        by_scenario[job["controller"], job["arm"], job["scenario_id"]].append(row)
    per_controller = defaultdict(dict)
    for (controller, arm, scenario), rows in by_scenario.items():
        job = rows[0]["job"]
        value = {field: float(np.mean([row["official"][field] for row in rows])) for field in METRICS}
        per_controller[controller].setdefault(arm, {})[scenario] = {
            **value, "reconstruction": job["reconstruction"], "dataset": job["dataset"],
        }

    def means(rows):
        return {field: float(np.mean([row[field] for row in rows])) for field in METRICS}

    results = []
    for controller, policies in sorted(per_controller.items()):
        by_arm = {}
        for arm, scenarios in policies.items():
            domain_values = defaultdict(list)
            for case in scenarios.values():
                domain_values[case["dataset"]].append(case)
            domain_means = {dataset: means(rows) for dataset, rows in sorted(domain_values.items())}
            by_arm[arm] = {"overall": means(list(scenarios.values())),
                           "by_domain": domain_means, "macro_domains": means(list(domain_means.values()))}
        delta = None
        if set(models) == {"native-il", "learned"}:
            a, b = policies["native-il"], policies["learned"]
            if a.keys() != b.keys():
                raise ValueError("Paired methods must share scenarios within each controller")
            clusters = defaultdict(list)
            for token in sorted(a):
                clusters[a[token]["reconstruction"]].append(b[token]["hdscore"] - a[token]["hdscore"])
            sums = np.array([sum(values) for values in clusters.values()])
            sizes = np.array([len(values) for values in clusters.values()])
            draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(clusters), size=(10000, len(clusters)))
            estimate = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
            delta = {"mean": float(sums.sum() / sizes.sum()), "CI_95": np.quantile(estimate, [.025, .975]).tolist(),
                     "resampling_unit": "reconstruction", "clusters": len(clusters), "samples": 10000,
                     "bootstrap_seed": BOOTSTRAP_SEED}
        results.append({"controller": controller, "policies": by_arm, "paired_hdscore_learned_minus_native": delta})
    return results
