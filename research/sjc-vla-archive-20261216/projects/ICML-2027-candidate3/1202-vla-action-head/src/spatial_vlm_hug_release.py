"""Check the sealed full HUGSIM coverage before permitting outcome aggregation."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import zero_hug_protocol as protocol
from spatial_vlm_hug_actor import POLICIES
from spatial_vlm_hug_run import CONFIG, ROOT, assigned
from zero_hug_run import pair_root


PLAN = CONFIG / "full-v2.json"


def sealed_coverage(output):
    plan = protocol.read(PLAN)
    sha = protocol.digest(PLAN)
    if len(plan["cases"]) != 2180 or [c["noise"] for c in plan["cases"][:5]] != list(protocol.NOISES):
        raise ValueError("Expected all 436 scenarios crossed with all five frozen seeds")
    expected_keys = {(r["scenario_id"], r["noise"]) for r in plan["cases"]}
    if len(expected_keys) != 2180 or len({k[0] for k in expected_keys}) != 436:
        raise ValueError("Duplicate or missing fixed HUGSIM case key")
    coverage = []
    for wave in range(1, 29):
        stage = output / "proof" / f"wave-{wave:02d}"
        proof = protocol.read(stage / "PASS.json")
        if (proof["status"], proof["scope"], proof["wave"], proof["plan_sha256"],
                proof["outcomes_used_for_acceptance"]) != ("PASS", "full", wave, sha, False):
            raise ValueError(f"Wave {wave} did not pass the frozen blind entry")
        indices = []
        for rank in proof["admitted_ranks"]:
            rank_dir = stage / f"rank-{rank:02d}"
            receipt = protocol.read(rank_dir / "PASS.json")
            device = protocol.read(rank_dir / "DEVICE.json")["device"]
            chunk = assigned(plan, rank, 16, wave)
            if receipt["indices"] != chunk or receipt["plan_sha256"] != sha:
                raise ValueError(f"Changed wave/run assignment {rank_dir}")
            for i in chunk:
                case = plan["cases"][i]
                audit = protocol.read(rank_dir / f"pair-{i:04d}.json")
                root = pair_root(output, case)
                source = root / "PAIR.json"
                record = protocol.read(source)
                if (protocol.digest(source) != audit["pair_sha256"] or record["plan_sha256"] != sha
                        or record["index"] != i or record["case"] != case or record["device"] != device
                        or record["status"] != "COMPLETE_SAME_DEVICE_HUGSIM_PAIR"
                        or set(record["episodes"]) != set(POLICIES)):
                    raise ValueError("Expected an admitted same-device, paired episode")
                arms = {}
                for arm in POLICIES:
                    ref = record["episodes"][arm]
                    complete = (root / ref["path"]).resolve()
                    if not complete.is_relative_to(root) or protocol.digest(complete) != ref["sha256"]:
                        raise ValueError("A sealed episode is missing or changed")
                    blind = protocol.read(complete.parent / "BLIND.json")
                    official = complete.parent / "OFFICIAL_METRICS.json"
                    if (blind["frames"] != audit["coverage"][arm]["frames"]
                            or protocol.digest(official) != blind["assets"]["OFFICIAL_METRICS.json"]):
                        raise ValueError("Missing official outcome identity")
                    arms[arm] = official
                coverage.append((i, case, arms, audit["coverage"]))
            indices.extend(chunk)
        if sorted(indices) != proof["indices"]:
            raise ValueError(f"Incomplete ranked wave {wave}")
    if sorted(row[0] for row in coverage) != list(range(2180)):
        raise ValueError("A formal scenario/noise index is missing or repeated")
    return sorted(coverage)


def verify(output):
    coverage = sealed_coverage(output)
    protocol.write(output / "COVERAGE.json", {
        "status": "PASS", "plan_sha256": protocol.digest(PLAN), "pairs": len(coverage), "episodes": 4360,
        "reconstructions": len({case["reconstruction"] for _, case, _, _ in coverage}),
        "frames": {arm: sum(c[arm]["frames"] for _, _, _, c in coverage) for arm in POLICIES},
        "strict_reference_frames": sum(c[POLICIES[1]]["prior_used"] for _, _, _, c in coverage),
        "official_outcomes_opened": False,
    }, immutable=True)


def summarize(rows):
    fields = protocol.METRICS
    score = np.asarray([[np.array([arm[field] for field in fields]) for arm in values] for _, values in rows])
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite official HUGSIM outcome")
    groups = defaultdict(list)
    for i, (case, _) in enumerate(rows):
        groups[case["reconstruction"]].append(i)
    delta = score[:, 1] - score[:, 0]
    values = np.stack([delta[ix].sum(axis=0) for _, ix in sorted(groups.items())])
    lengths = np.array([len(ix) for _, ix in sorted(groups.items())])
    draw = np.random.default_rng(20261202).integers(0, len(lengths), size=(4096, len(lengths)))
    bootstrap = values[draw].sum(axis=1) / lengths[draw].sum(axis=1, keepdims=True)
    return {"pairs": len(rows), "reconstructions": len(groups),
            "mean": {arm: dict(zip(fields, val.tolist(), strict=True))
                     for arm, val in zip(POLICIES, score.mean(axis=0), strict=True)},
            "strict_minus_tracked": dict(zip(fields, delta.mean(axis=0).tolist(), strict=True)),
            "paired_reconstruction_ci95": dict(zip(fields, np.quantile(bootstrap, [.025, .975], axis=0).T.tolist(),
                                                 strict=True))}


def release(output):
    accepted = protocol.read(output / "COVERAGE.json")
    if (accepted["status"], accepted["pairs"], accepted["episodes"], accepted["plan_sha256"]) != (
            "PASS", 2180, 4360, protocol.digest(PLAN)):
        raise ValueError("Approval barrier requires complete sealed full-population coverage")
    coverage = sealed_coverage(output)
    rows = [(case, [protocol.read(arms[arm]) for arm in POLICIES]) for _, case, arms, _ in coverage]
    domains = sorted({case["dataset"] for case, _ in rows})
    protocol.write(output / "RELEASE.json", {
        "status": "PASS", "primary": "hdscore", "plan_sha256": protocol.digest(PLAN),
        "coverage_sha256": protocol.digest(output / "COVERAGE.json"),
        "all": summarize(rows),
        "per_dataset": {d: summarize([r for r in rows if r[0]["dataset"] == d]) for d in domains},
        "per_noise": {str(n): summarize([r for r in rows if r[0]["noise"] == n]) for n in protocol.NOISES},
    }, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "release"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = protocol.local(args.output)
    if not output.is_relative_to(ROOT):
        parser.error("Expected the task-local formal run directory")
    (verify if args.action == "verify" else release)(output)
