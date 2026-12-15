"""Run a separately qualified two-lane scheduler for the frozen NavSafe PPU trios."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from datetime import datetime
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Barrier, Event, Thread
from time import monotonic
from uuid import uuid4

import navsafe_team_final as final
from navsafe_team_concurrency_engineering import DSW, REFERENCE, compare_files, prior_attempt


BASE = final.ROOT / "runs" / "engineering-concurrency-dlc-v1"
LANE_STATE = ContextVar("navsafe_concurrency_lane", default=None)
GIB = 1024 ** 3


def source_hashes():
    return {name: final.sha(final.TASK / "src" / name) for name in
            ("navsafe_team_concurrency.py", "navsafe_team_concurrency_engineering.py", "navsafe_team_final.py")}


def ppu_samples():
    result = subprocess.run(["ppu-smi", "--query-ppu=index,uuid,pci.bus_id,memory.used,memory.total,utilization.gpu",
                             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=10)
    data = {}
    for line in result.stdout.splitlines():
        index, uid, bus, used, total, utilization = (part.strip() for part in line.split(","))
        data[index] = dict(index=index, uuid=uid, pci_bus=bus, used_mib=int(used),
                           total_mib=int(total), util_pct=int(utilization))
    return data


def memory_state():
    meminfo = {name: int(value.split()[0]) * 1024
               for name, value in (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())}
    cgroup_v2 = Path("/sys/fs/cgroup/memory.max")
    prefix = Path("/sys/fs/cgroup/memory")
    limit = int(meminfo["MemTotal"])
    current, reclaimable = None, 0
    if cgroup_v2.is_file():
        value = cgroup_v2.read_text().strip()
        if value != "max":
            limit = min(limit, int(value))
        current = int(cgroup_v2.with_name("memory.current").read_text())
        stat = dict(line.split() for line in cgroup_v2.with_name("memory.stat").read_text().splitlines())
        reclaimable = int(stat.get("inactive_file", 0))
    elif (prefix / "memory.limit_in_bytes").is_file():
        limit = min(limit, int((prefix / "memory.limit_in_bytes").read_text()))
        current = int((prefix / "memory.usage_in_bytes").read_text())
        stat = dict(line.split() for line in (prefix / "memory.stat").read_text().splitlines())
        reclaimable = int(stat.get("total_inactive_file", 0))
    headroom = meminfo["MemAvailable"]
    if current is not None:
        headroom = min(headroom, limit - (current - reclaimable))
    return dict(limit_bytes=limit, available_bytes=headroom, host_available_bytes=meminfo["MemAvailable"],
                cgroup_current_bytes=current, cgroup_inactive_file_bytes=reclaimable)


def physical_roster(ids):
    cards = ppu_samples()
    by_uuid = {card["uuid"]: card for card in cards.values()}
    found = [cards.get(i) or by_uuid.get(i) for i in ids]
    if len(ids) != 16 or any(v is None for v in found) or len({r["uuid"] for r in found}) != 16:
        raise ValueError("Require 16 distinct physical PPU cards in the explicit allocation")
    if any(r["used_mib"] > 1024 or r["total_mib"] < 90000 for r in found):
        raise ValueError("The allocated PPU devices are occupied or differ from the registered memory class")
    return found


def capacity(cpus_per_lane, dsw):
    cpus = sorted(os.sched_getaffinity(0))
    need = 32 * cpus_per_lane
    if len(cpus) < need:
        raise ValueError(f"Two PPU services per card need {need} separate allowed CPUs")
    cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
    cgroup_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    if cgroup_v2.is_file():
        quota, period = cgroup_v2.read_text().split()
        effective = len(cpus) if quota == "max" else int(quota) / int(period)
    elif cgroup_v1.is_file():
        quota = int(cgroup_v1.read_text())
        effective = len(cpus) if quota < 0 else quota / int(cgroup_v1.with_name("cpu.cfs_period_us").read_text())
    else:
        effective = len(cpus)
    if effective < need:
        raise ValueError(f"CPU quota {effective:.1f} is smaller than the {need} pinned lane CPUs")
    state = memory_state()
    low = dsw["phases"]["concurrent"].get("min_host_available_kib")
    if low is None:
        raise ValueError("The DSW gate lacks measured host memory")
    # A further full-node gate measures actual resident footprint and I/O contention.
    estimate = max(192 * GIB, math.ceil(16 * dsw["phases"]["concurrent"]["host_available_drop_kib"] * 1024 * 1.25 + 32 * GIB))
    if state["available_bytes"] < estimate:
        raise ValueError(f"Two PPU services per card require {math.ceil(estimate/GIB)} GiB of available host memory")
    groups = [cpus[i:i + cpus_per_lane] for i in range(0, need, cpus_per_lane)]
    return groups, {"cpu_groups":groups,"effective_cpu_quota":effective,"initial_memory":state,"minimum_available_bytes":estimate}


def samples(path, stop, device_indices, captured):
    with path.open("x") as out:
        try:
            while not stop.is_set():
                batch = ppu_samples()
                data = {"utc":final.stamp(),"memory":memory_state(),"cards":[batch[d] for d in device_indices]}
                out.write(json.dumps(data) + "\n")
                out.flush()
                captured.append(data)
                stop.wait(2)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
            captured.append({"error":str(error)})


def resource_summary(items):
    if len(items) < 2 or any("error" in x for x in items):
        raise ValueError("Full-node hardware sampling was incomplete")
    peaks = [{"uuid":items[0]["cards"][i]["uuid"],
              "max_used_mib":max(s["cards"][i]["used_mib"] for s in items),
              "sampled_mean_util_pct":sum(s["cards"][i]["util_pct"] for s in items)/len(items),
              "total_mib":items[0]["cards"][i]["total_mib"]} for i in range(16)]
    headroom = min(x["memory"]["available_bytes"] for x in items)
    return {"samples":len(items),"min_available_host_bytes":headroom,"ppu_peaks":peaks,
            "hardware_headroom_ok":headroom >= 24 * GIB and all(d["max_used_mib"]/d["total_mib"] <= .85 for d in peaks)}


def run_parallel(work, node, cards, roster, groups, job):
    original = final.lane_env

    def lane_env(root, device, current_node, slot, arm=None):
        env = original(root, device, current_node, slot, arm)
        actual = LANE_STATE.get()
        if actual is not None:
            if (actual["physical_card"], actual["physical_visible_id"]) != (slot, device) or current_node != node:
                raise ValueError("Actual launch is on a different lane")
            env["NAVSAFE_WORKER_RUNTIME"] = str(work / "cache" / f"lane-{actual['logical_lane']:02d}")
        return env

    clock = monotonic()
    completion, data = Event(), []
    sampler = Thread(target=samples, args=(work / "resources.jsonl", completion, [x["index"] for x in cards], data))
    sampler.start()
    barrier = Barrier(32)
    final.lane_env = lane_env

    def function(logical):
        card, half = logical % 16, logical // 16
        saved = os.sched_getaffinity(0)
        os.sched_setaffinity(0, groups[logical])
        spec = {"logical_lane":logical,"lane_within_card":half,"physical_card":card,
                "physical_visible_id":roster[card],"physical_ppu_uuid":cards[card]["uuid"],"cpus":groups[logical],
                "cache":str(work/"cache"/f"lane-{logical:02d}")}
        key = LANE_STATE.set(spec)
        try:
            barrier.wait(timeout=30)
            return job(spec)
        finally:
            LANE_STATE.reset(key)
            os.sched_setaffinity(0, saved)

    try:
        with ThreadPoolExecutor(max_workers=32) as pool:
            result = list(pool.map(function,range(32)))
    finally:
        final.lane_env = original
        completion.set()
        sampler.join()
    elapsed = monotonic() - clock
    hardware = resource_summary(data)
    hardware["samples_sha256"] = final.sha(work / "resources.jsonl")
    return result, elapsed, hardware


def original_gate_wall(rows, tokens, digest):
    starts, ends = [], []
    for token in tokens:
        for arm in final.ARMS:
            path = prior_attempt(rows[token],arm,digest)
            source = final.read(path.with_suffix(".launch.json"))
            starts.append(datetime.fromisoformat(source["started_utc"]).timestamp())
            ends.append(path.with_suffix(".process.json").stat().st_mtime)
    return max(ends)-min(starts)


def qualify_gate(frozen, digest, node, roster, cards, groups, allocation, timeout, dsw_sha):
    prior = final.read(REFERENCE/"gate"/"complete.json")
    if node != prior["node"]:
        raise ValueError("Run direct 16-device concurrency throughput comparison on the original single-lane gate node")
    tokens = frozen["preflight_scene_tokens"]
    rows = {r["token"]:r for r in frozen["episodes"]}
    old_gate_sha = final.validate_stage(REFERENCE, REFERENCE/"gate", digest, tokens)
    work = BASE / "gate"
    work.mkdir(exist_ok=False,parents=True)
    proof = final.infrastructure_preflight(work,node,roster)
    single_elapsed = original_gate_wall(rows,tokens,digest)

    def job(spec):
        lane, card = spec["lane_within_card"], spec["physical_card"]
        offset = card if lane == 0 else (card+8)%16
        token = tokens[offset]
        row = rows[token]
        branch = work / f"lane-{lane}"
        started = monotonic()
        result = final.trial_group(branch, row, roster[card], card, node, digest, timeout)
        return {**spec,"token":token,"matched_initial":result["all_initial_inputs_exactly_matched"],
                "lane_start_monotonic":started,"lane_end_monotonic":monotonic(),
                "trio_path":str(branch/"episodes"/token/"trio.json")}

    outcomes, elapsed, hardware = run_parallel(work,node,cards,roster,groups,job)
    for outcome in outcomes:
        trio = final.read(outcome["trio_path"])
        row = rows[outcome["token"]]
        outcome["comparisons"] = {arm:compare_files(prior_attempt(row,arm,digest),Path(replay["attempt"]),row,arm)
                                  for arm,replay in trio["arms"].items() if replay["state"] in final.FINISHED}
        outcome["retained_private_cache"] = all(final.read(Path(replay["attempt"])/"attempt_status.json")["cache"]
                                                == outcome["cache"] for replay in trio["arms"].values()
                                                if replay["state"] in final.FINISHED)
    overlap = {}
    for card in range(16):
        lanes = [x for x in outcomes if x["physical_card"]==card]
        overlap[str(card)] = min(x["lane_end_monotonic"] for x in lanes) - max(x["lane_start_monotonic"] for x in lanes)
    exact = all(x["matched_initial"] and set(x["comparisons"])==set(final.ARMS)
                and x["retained_private_cache"] and all(y["exact"] for y in x["comparisons"].values()) for x in outcomes)
    speedup = 2 * single_elapsed / elapsed
    good = exact and speedup >= 1.15 and min(overlap.values()) > 0 and hardware["hardware_headroom_ok"]
    receipt = dict(status="PASS_DLC_CONCURRENCY_2" if good else "FAILED_DLC_CONCURRENCY_2",
                   freeze_sha256=digest,node=node,prior_16_card_gate_sha256=old_gate_sha,dsw_gate_sha256=dsw_sha,
                   sources_sha256=source_hashes(),single_lane_16_trios_wall_s=single_elapsed,
                   two_lane_32_trios_wall_s=elapsed,throughput_speedup=speedup,
                   board_lane_overlap_seconds=overlap,
                   same_per_step_and_closed_loop_exact=exact,physical_cards=cards,hardware=hardware,allocation=allocation,
                   preflight=proof,preflight_sha256=final.sha(proof),technical_only_excluded_from_final=True,
                   outcomes=outcomes,utc=final.stamp())
    final.put(work/"complete.json",receipt)
    if not good:
        raise RuntimeError("Concurrent gate failed exactness, headroom or 1.15x throughput qualification")
    print(f"Qualified two PPU lanes per card with {speedup:.3f}x node throughput",flush=True)


def run_shard(args,frozen,digest,node,roster,cards,groups,allocation,dsw_sha):
    path = BASE/"gate"/"complete.json"
    eligibility = final.read(path)
    if (eligibility["status"]!="PASS_DLC_CONCURRENCY_2" or eligibility["freeze_sha256"]!=digest
            or eligibility["dsw_gate_sha256"]!=dsw_sha or eligibility["sources_sha256"]!=source_hashes()
            or any(len(g)!=args.cpus_per_lane for g in eligibility["allocation"]["cpu_groups"])):
        raise ValueError("Current two-lane execution requires the exact successful independent DLC gate")
    tokens = frozen["shards"][args.shard]
    rows = {r["token"]:r for r in frozen["episodes"]}
    final.validate_stage(REFERENCE,REFERENCE/"gate",digest,frozen["preflight_scene_tokens"])
    stage = REFERENCE/"shards"/f"{args.shard:02d}"
    stage.mkdir(exist_ok=True,parents=True)
    with final.claim(stage/"job.lock"):
        if (stage/"complete.json").exists():
            final.validate_stage(REFERENCE,stage,digest,tokens)
            return
        work = BASE / "shards" / f"{args.shard:02d}" / f"{node}-{uuid4().hex[:10]}"
        work.mkdir(parents=True,exist_ok=False)
        proof = final.infrastructure_preflight(REFERENCE,node,roster)
        queue = Queue()
        for token in tokens:
            queue.put(rows[token])

        def job(spec):
            results = []
            card = spec["physical_card"]
            while True:
                try:
                    row = queue.get_nowait()
                except Empty:
                    return results
                started = final.stamp()
                try:
                    outcome = final.trial_group(REFERENCE,row,roster[card],card,node,digest,args.timeout_s)
                    accepted = outcome["all_initial_inputs_exactly_matched"]
                except BlockingIOError:
                    accepted = False
                results.append({**spec,"token":row["token"],"accepted":accepted,
                                "started_utc":started,"finished_utc":final.stamp()})

        lanes,seconds,hardware = run_parallel(work,node,cards,roster,groups,job)
        operations = [outcome for value in lanes for outcome in value]
        accepted = sorted(r["token"] for r in operations if r["accepted"])
        complete = accepted == sorted(tokens) and len(operations)==len(tokens)
        receipt = dict(experiment=final.EXPERIMENT,freeze_sha256=digest,node=node,
                       preflight=proof,preflight_sha256=final.sha(proof),tokens=list(tokens),accepted_tokens=accepted,
                       held_tokens=sorted(set(tokens)-set(accepted)),elapsed_seconds=seconds,
                       concurrency_gate_sha256=final.sha(path),work=str(work),
                       state="ALL_TRIOS_ACCEPTED" if complete else "INCOMPLETE")
        final.put(work/"complete.json",dict(**receipt,allocation=allocation,sources_sha256=source_hashes(),
                                           concurrency=operations,hardware=hardware,utc=final.stamp()))
        if complete:
            final.put(stage/"complete.json",receipt)
        else:
            raise RuntimeError(f"Partially completed trio outcomes were preserved: {receipt['held_tokens']}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("gate","shard"))
    cli.add_argument("--shard",type=int,choices=range(8))
    cli.add_argument("--cpus-per-lane",type=int,default=4)
    cli.add_argument("--timeout-s",type=int,default=3600)
    args = cli.parse_args()
    if (args.mode=="shard") != (args.shard is not None) or min(args.cpus_per_lane,args.timeout_s)<1:
        cli.error("Specify a shard only for shard mode and positive resource controls")
    frozen,digest = final.verify_freeze(REFERENCE,check_files=True)
    path = DSW/"complete.json"
    dsw = final.read(path)
    if (dsw["status"]!="PASS_DSW_CONCURRENCY_2" or dsw["freeze_sha256"]!=digest or
            not dsw["all_replays_exact"] or dsw["serial_divided_by_concurrent_wall_speedup"] < 1.15 or
            dsw["source_sha256"]!=source_hashes()["navsafe_team_concurrency_engineering.py"]):
        raise ValueError("Requires the accepted single-PPU bitwise and >=1.15x gate")
    node = final.identity()
    roster = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if node not in frozen["devices"]["authorized_node_ids"]:
        raise ValueError("The node is outside the frozen authorized group")
    groups,allocation = capacity(args.cpus_per_lane,dsw)
    with final.claim(BASE/"node-locks"/f"{node}.lock"):
        cards = physical_roster(roster)
        if args.mode=="gate":
            qualify_gate(frozen,digest,node,roster,cards,groups,allocation,args.timeout_s,final.sha(path))
        else:
            run_shard(args,frozen,digest,node,roster,cards,groups,allocation,final.sha(path))


if __name__=="__main__":
    main()
