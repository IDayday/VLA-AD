"""Compare accelerator activity with the replay and optimizer timeline."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from analyze_accelerators import async_hot_window, load, summarize


PACKAGE = Path(__file__).resolve().parent
STAGES = (
    "replay_load_seconds",
    "replay_and_backward_seconds",
    "ready_collective_seconds",
    "reduce_and_clip_seconds",
    "optimizer_seconds",
    "fingerprint_seconds",
    "publish_and_barrier_seconds",
)


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def mean_utilization(samples, begin, end, cards):
    rows = summarize(samples, [(begin, end)], cards)
    if set(map(int, rows)) != set(cards) or min(row["coverage"] for row in rows.values()) < .9:
        raise ValueError("Insufficient PPU samples in the selected window")
    return mean(row["util_pct"] for row in rows.values())


def driver_medians(rows, fields):
    medians = {}
    for field in fields:
        values = [row[field] for row in rows if field in row]
        if values:
            medians[field] = median(values)
    return medians


def node_profile(run, rank, warmup, scene_count):
    folder = PACKAGE / "evidence" / f"{run}-r{rank}"
    result = load(folder / "result.json")
    start, end = async_hot_window(PACKAGE, run, rank, result)
    versions = {update["version"] for update in result["updates"]
                if update.get("first_rank_started_epoch", 0) >= start}
    episodes = [episode for group in result["groups"] if group["group"] >= warmup
                for episode in group["pair"]]
    dispatched = defaultdict(list)
    for episode in episodes:
        dispatched[episode["group"] // scene_count].append(episode["simulation_start_epoch_s"])
    samples = records(folder / "accelerators.jsonl")
    by_card = {}
    for local_rank, card in enumerate(result["trainers"]):
        steps = [row for row in records(folder / f"timing-{local_rank}.jsonl")
                 if row["version"] in versions]
        if [step["version"] for step in steps] != sorted(versions):
            raise ValueError(f"Missing optimizer timings for node {rank}, local rank {local_rank}")
        by_card[card] = steps
    ready = min(episode["scoring_finished_epoch_s"] for episode in episodes)
    first_update = max(steps[0]["started_epoch"] for steps in by_card.values())
    last_drive = max(episode["simulation_finish_epoch_s"] for episode in episodes)
    overlap = {"sampling": mean_utilization(samples, first_update, last_drive, result["drivers"]),
               "training": mean_utilization(samples, first_update, last_drive, result["trainers"])}
    running = []
    for card, steps in by_card.items():
        windows = [(step["started_epoch"], step["finished_epoch"]) for step in steps]
        row = summarize(samples, windows, [card]).get(str(card))
        if not row or row["coverage"] < .9:
            raise ValueError("Insufficient PPU samples during optimizer steps")
        running.append(row["util_pct"])
    summary = {
        "rank": rank, "hot_seconds": end - start, "first_scored_trajectory_seconds": ready - start,
        "first_update_all_local_ranks_seconds": first_update - start,
        "last_rollout_seconds": last_drive - start, "overlap_gpu_util_pct": overlap,
        "dispatch_spread_seconds_by_pass": {index: max(times) - min(times) for index, times in dispatched.items()},
        "optimizer_window_gpu_util_pct": mean(running),
        "score_cpu_seconds": median(e["scoring_finished_epoch_s"] - e["scoring_started_epoch_s"] for e in episodes),
        "score_queue_seconds": median(e["scoring_started_epoch_s"] - e["scoring_enqueued_epoch_s"] for e in episodes),
    }
    if all('simulation_finish_epoch_s' in episode for episode in episodes):
        lane_count = len({episode['lane'] for episode in episodes})
        segments = []
        width = (end - start) / 5
        for i in range(5):
            begin, finish = start + i * width, start + (i + 1) * width
            active = sum(max(0., min(finish, episode['simulation_finish_epoch_s'])
                             - max(begin, episode['simulation_start_epoch_s'])) for episode in episodes)
            segments.append(active / (width * lane_count))
        summary['active_simulation_lane_fraction_by_time_segment'] = segments
    rpc_profiles = [episode['rpc_profile'] for episode in episodes if 'rpc_profile' in episode]
    if rpc_profiles:
        if len(rpc_profiles) != len(episodes):
            raise ValueError('Rollout RPC coverage differs from accepted rollouts')
        profiles_with_calls = [profile for profile in rpc_profiles if any(
            field.startswith('alpasim_rpc_duration_seconds_count/') and value > 0
            for field, value in profile.items()
        )]
        summary['rollouts_with_rpc_profile'] = len(profiles_with_calls)
        if profiles_with_calls:
            fields = sorted({field for profile in profiles_with_calls for field in profile})
            summary['median_rollout_rpc_profile'] = {
                field: median(profile.get(field, 0.) for profile in profiles_with_calls) for field in fields
            }
    committed = [group["committed_epoch_s"] for group in result["groups"]
                 if group["group"] >= warmup and "committed_epoch_s" in group]
    if committed:
        if len(committed) != len(episodes) // 2 or not all(start <= stamp <= end + .01 for stamp in committed):
            raise ValueError("Group commit events disagree with the measured window")
        width = (end - start) / 5
        bins = [0] * 5
        for stamp in committed:
            bins[min(4, int((stamp - start) / width))] += 1
        summary["committed_groups_by_time_segment"] = bins
        summary["commit_segment_seconds"] = width
        summary["settling_after_last_group_s"] = end - max(committed)
        if result.get("phase_drain"):
            drain = result["phase_drain"]
            summary["trainer_drain_after_last_group_s"] = drain["empty_step_epoch_s"] - max(committed)
            summary["pending_replay_removals_at_drain"] = drain["pending_replays"]
            summary["replay_cleanup_drain_s"] = drain["waiting_for_cleanup_s"]
            summary["replay_cleanup_backpressure_s"] = result["replay_cleanup_backpressure_s"]
    trace = folder / "native-inference.jsonl"
    if trace.is_file():
        accepted = {episode["session"] for episode in episodes}
        decisions = [row for row in records(trace)
                     if row["session"] in accepted and "vlm_generation_s" in row]
        if decisions:
            expected = sum(e["valid_decisions"] for e in episodes)
            if len(decisions) != expected:
                raise ValueError(f"Driver timing coverage differs from accepted replays on node {rank}")
            fields = ("inference_s", "vlm_generation_s", "expert_and_replay_copy_s", "refresh_seconds", "replay_s",
                      "camera_history_s", "prepare_sample_s", "prepare_model_inputs_s", "input_transfer_s",
                      "image_resize_s", "normalize_patches_s", "device_copy_wait_s", "vision_features_s",
                      "vlm_prompt_host_s", "vlm_decode_host_s", "vlm_decode_calls")
            summary["median_seconds_per_driver_decision"] = driver_medians(decisions, fields)
            first = {}
            for row in sorted(decisions, key=lambda item: item["stamp"]):
                first.setdefault(row["session"], row)
            summary["median_seconds_per_first_decision"] = driver_medians(first.values(), fields)
            cache = [row["input_cache_hit"] for row in decisions if "input_cache_hit" in row]
            if cache:
                summary["driver_input_cache"] = {"hits": sum(cache), "requests": len(cache)}
            resize_requests = sum(row.get("resize_cache_requests", 0) for row in decisions)
            if resize_requests:
                summary["driver_resize_cache"] = {"hits": sum(row.get("resize_cache_hits", 0) for row in decisions),
                                                   "requests": resize_requests}
            vision_requests = sum(row.get("vision_cache_requests", 0) for row in decisions)
            if vision_requests:
                summary["driver_vision_cache"] = {"hits": sum(row.get("vision_cache_hits", 0) for row in decisions),
                                                   "requests": vision_requests}
            graph_decisions = sum(row.get("driver_graph_decode", 0) for row in decisions)
            if graph_decisions:
                summary["driver_graph_decode"] = {"graph_decisions": graph_decisions, "total_decisions": len(decisions)}
            locations = defaultdict(int)
            stored_bytes = defaultdict(int)
            for row in decisions:
                if "replay_storage" in row:
                    locations[row["replay_storage"]] += 1
                    stored_bytes[row["replay_storage"]] += row["replay_bytes"]
            if locations:
                summary["driver_replay_storage"] = dict(locations)
                summary["driver_replay_bytes"] = dict(stored_bytes)
    return summary, [step for steps in by_card.values() for step in steps]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    a = p.parse_args()
    result = load(PACKAGE / "evidence" / f"{a.run}.json")
    nodes = []
    steps = []
    for rank in range(result["nodes"]):
        node, timings = node_profile(a.run, rank, result["warmup_groups"], result["scene_start_combinations"])
        nodes.append(node)
        steps.extend(timings)
    last_version = max(step["version"] for step in steps)
    last_starts = [step["started_epoch"] for step in steps if step["version"] == last_version]
    payload = {
        "run": a.run, "measured_groups": result["measured_groups"], "nodes": nodes,
        "last_update_start_spread_seconds": max(last_starts) - min(last_starts),
        "mean_optimizer_window_gpu_util_pct": mean(node["optimizer_window_gpu_util_pct"] for node in nodes),
        "mean_overlap_gpu_util_pct": {role: mean(node["overlap_gpu_util_pct"][role] for node in nodes)
                                     for role in ("sampling", "training")},
        "median_seconds_per_trainer_rank_step": {stage: median(step[stage] for step in steps) for stage in STAGES},
    }
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
