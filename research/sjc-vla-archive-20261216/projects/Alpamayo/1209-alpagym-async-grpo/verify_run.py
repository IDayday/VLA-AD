"""Verify complete three-node evidence and summarize the fixed workload."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys


TEAM_RUN = Path("/mnt/data/alpasim/0.197.0-ppu22/alpagym/releases/20261209-nurec-l3")


def load(path):
    return json.loads(path.read_text())


def episode_coverage(episodes):
    combinations = {(e["clip"], e["policy_start_us"], e["render_start_us"]) for e in episodes}
    return dict(
        scene_start_combinations=len(combinations),
        valid_decisions=sum(e["valid_decisions"] for e in episodes),
        camera_counts=sorted({len(e["cameras"]) for e in episodes}),
    )


def placement(episode, node):
    return (episode["clip"], episode["policy_start_us"], episode["render_start_us"], node, episode["lane"])


def fully_warmed_sync(rounds, minimum_groups=0):
    footprints = [{placement(e, e["node_rank"]) for e in step["episodes"]} for step in rounds]
    needed = set.union(*footprints)
    seen = set()
    groups = 0
    for skip, entries in enumerate(footprints, 1):
        seen.update(entries)
        groups += rounds[skip - 1]["group_count"]
        if seen == needed and groups >= minimum_groups:
            break
    if skip == len(rounds):
        return {}
    sys.path.insert(0, str(TEAM_RUN))
    try:
        from performance import window_metrics

        summary = window_metrics(rounds, skip=skip)
    finally:
        sys.path.pop(0)
    return dict(
        fully_warmed_performance=summary,
        measured_groups=sum(step["group_count"] for step in rounds[skip:]),
        warmup_groups=sum(step["group_count"] for step in rounds[:skip]),
    )


def sync_coverage(rows):
    assert len({str(r["hot_performance"]) for r in rows}) == 1
    signatures = [tuple(step["signature"] for step in row["rounds"]) for row in rows]
    assert len(set(signatures)) == 1
    for step in rows[0]["rounds"]:
        episodes = step["episodes"]
        keys = {(e["clip"], e["policy_start_us"]) for e in episodes}
        assert len(keys) * 2 == len(episodes)
        assert len({e["session"] for e in episodes}) == len(episodes)
        assert all(sum((e["clip"], e["policy_start_us"]) == key for e in episodes) == 2 for key in keys)
    return dict(
        turns=sum(len(r["episodes"]) for r in rows[0]["rounds"]),
        steps=len(signatures[0]),
        devices=rows[0]["rounds"][-1]["resources"]["devices"],
        version_signatures=signatures[0],
        hot_performance=rows[0]["hot_performance"],
        **episode_coverage([e for step in rows[0]["rounds"] for e in step["episodes"]]),
        **fully_warmed_sync(rows[0]["rounds"], rows[0].get("rollout_warmup_groups") or 0),
    )


def async_coverage(rows):
    version_sequences = [
        [(step["version"], step["signature"]) for step in r["updates"] if not step.get("empty")]
        for r in rows
    ]
    assert all(seq == version_sequences[0] for seq in version_sequences)
    assert version_sequences[0] and all(r["optimizations"] == len(version_sequences[0]) for r in rows)
    groups = [group for row in rows for group in row["groups"]]
    assert sorted(group["group"] for group in groups) == list(range(len(groups)))
    sessions = set()
    for group in groups:
        first, second = group["pair"]
        assert first["group"] == second["group"] == group["group"]
        assert first["clip"] == second["clip"] and first["render_start_us"] == second["render_start_us"]
        assert first["seed"] + 1 == second["seed"]
        assert first["valid_decisions"] + second["valid_decisions"] == group["consumed"]
        assert math.isfinite(first["reward"]) and math.isfinite(second["reward"])
        sessions.update((first["session"], second["session"]))
    assert len(sessions) == 2 * len(groups)
    assert all(r["hot_performance"] == rows[0]["hot_performance"] for r in rows)
    steps = [r for r in rows[0]["updates"] if not r.get("empty")]
    roles = {k: [r[k] for r in rows] for k in ("drivers", "trainers", "renderers")}
    for device_lists in zip(*roles.values(), strict=True):
        assigned = [device for devices in device_lists for device in devices]
        assert len(assigned) == len(set(assigned))
    coverage = episode_coverage([episode for group in groups for episode in group["pair"]])
    partial = sum(sum(r["retries_after_partial"].values()) for r in rows)
    assert sum(step["decisions"] for step in steps) == coverage["valid_decisions"] + partial
    warmup = rows[0].get("warmup_groups", 0)
    assert all(r.get("warmup_groups", 0) == warmup for r in rows)
    traces = [(group["group"], placement(episode, row["node"])) for row in rows
              for group in row["groups"] for episode in group["pair"]]
    warmed = {key for group, key in traces if group < warmup}
    cold = {key for group, key in traces if group >= warmup and key not in warmed}
    measured = dict(fully_warmed_performance=rows[0]["hot_performance"], measured_groups=len(groups) - warmup,
                    warmup_groups=warmup) if warmup and not cold else {}
    return dict(
        turns=len(sessions), steps=len(steps),
        devices=sum(len(a) for keys in roles.values() for a in keys),
        pairs=len(groups), replayed_new_policy_groups=sum(g["version"] > 0 for g in groups),
        partial_retry_decisions=partial,
        max_mean_lag=max(s["mean_lag"] for s in steps),
        first_signature=steps[0]["signature"], last_signature=steps[-1]["signature"],
        changes=sum(a["signature"] != b["signature"] for a, b in zip(steps, steps[1:])),
        throttle_events=sum(r["throttle_events"] for r in rows),
        throttle_seconds=sum(r["throttle_seconds"] for r in rows),
        roles=roles, hot_performance=rows[0]["hot_performance"], **coverage, **measured,
    )


def async_rollout_diagnostics(rows):
    episodes = [episode for row in rows for group in row["groups"]
                if group["group"] >= row.get("warmup_groups", 0) for episode in group["pair"]]
    result = dict(hot_rollout_median_seconds=median(e["simulation_s"] for e in episodes))
    if "groups_per_card" not in rows[0]:
        return result
    capacity = rows[0]["groups_per_card"]
    counts = []
    for row in rows:
        assert row["groups_per_card"] == capacity
        events = [[] for _ in row["drivers"]]
        for group in row["groups"]:
            if group["group"] < row["warmup_groups"]:
                continue
            first, other = group["pair"]
            card = first["lane"] // (2 * capacity)
            assert other["lane"] // (2 * capacity) == card
            events[card].extend(((min(e["simulation_start_epoch_s"] for e in group["pair"]), 1),
                                 (max(e["simulation_finish_epoch_s"] for e in group["pair"]), -1)))
        for event in events:
            current = peak = 0
            for _, delta in sorted(event):
                current += delta
                peak = max(peak, current)
            assert 0 <= peak <= capacity and current == 0
            counts.append(peak)
    result.update(groups_per_card=capacity, hot_peak_groups_per_driver=max(counts))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    package = Path(__file__).resolve().parent
    rows = [load(package / "evidence" / f"{a.run}-r{i}" / "result.json") for i in range(a.nodes)]
    assert all(r["complete"] and r["group_size"] == 2 for r in rows)
    is_sync = "rounds" in rows[0]
    result = dict(run=a.run, nodes=a.nodes, model=rows[0]["model"], scope=rows[0]["scope"],
                  **(sync_coverage(rows) if is_sync else async_coverage(rows)))
    if not is_sync and a.run.startswith(("batch96-", "batch72-")):
        result.update(async_rollout_diagnostics(rows))
    if rows[0].get("rollout_inference"):
        counts = Counter()
        hits = 0
        attempts = 0
        renderer_requests = 0
        renderer_errors = 0
        batch_size = rows[0]["rollout_batch_size"]
        for row in rows:
            assert row["rollout_batch_size"] == batch_size
            metrics = row["rollout_inference"]
            counts.update(metrics["batch_counts"])
            hits += metrics.get("prefetch_hits", 0)
            attempts += metrics.get("prefetch_rollouts", 0)
            renderer_requests += metrics.get("renderer_prefetch_requests", 0)
            renderer_errors += metrics.get("renderer_prefetch_errors", 0)
        assert 0 <= hits <= attempts
        if rows[0].get("rollout_prefetch"):
            assert attempts >= 2 * result.get("measured_groups", 0)
        result.update(prefetch_hits=hits, prefetch_rollouts=attempts,
                      renderer_prefetch_requests=renderer_requests, renderer_prefetch_errors=renderer_errors)
        if batch_size:
            assert counts and all(1 <= int(size) <= batch_size for size in counts)
            decisions = sum(int(size) * number for size, number in counts.items())
            replicas = rows[0].get("rollout_driver_replicas", 1)
            assert all(row.get("rollout_driver_replicas", 1) == replicas for row in rows)
            result.update(rollout_batch_size=batch_size, rollout_driver_replicas=replicas, rollout_batch_counts=dict(counts),
                          rollout_decisions=decisions, rollout_mean_batch=decisions / counts.total())
    print(json.dumps(result, indent=2, allow_nan=False))
    if a.output:
        with a.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
