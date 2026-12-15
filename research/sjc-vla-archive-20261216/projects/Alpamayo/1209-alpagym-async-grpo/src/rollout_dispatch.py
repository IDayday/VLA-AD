"""Dispatch whole two-trajectory groups with scene affinity on measured passes."""

from collections import defaultdict, deque
import json
import time


class GroupQueue:
    def __init__(self, entries, case_for, warmed, hot, allowed=None, homes=None):
        self.entries = deque(entries)
        self.case_for = case_for
        self.warmed = warmed
        self.hot = hot
        self.allowed = allowed
        self.homes = homes

    def take(self, slot, avoid=None):
        if not self.entries:
            return None
        fallback = None
        for entry in self.entries:
            case = self.case_for(entry)
            if self.allowed is not None and case not in self.allowed[slot]:
                continue
            if not self.hot and fallback is None:
                fallback = entry
            seen = slot in self.warmed.get(case, ())
            if seen == self.hot and (self.hot or case != avoid):
                if self.hot and self.homes is not None and self.homes[case] != slot:
                    if fallback is None:
                        fallback = entry
                    continue
                self.entries.remove(entry)
                return entry
        if fallback is None:
            return None
        self.entries.remove(fallback)
        return fallback

    def retry(self, entry):
        self.entries.appendleft(entry)


def pending_fixed_slots(slots, remaining):
    """Keep a late scene in the earliest pass eligible for the next free admission."""
    ready = []
    for slot in slots:
        if slot["job"] is not None:
            continue
        entry = slot["prefetched"]
        if entry is None and slot["groups"]:
            entry = slot["groups"][0]
        if entry is not None and entry[0] in remaining:
            ready.append((entry[0], slot))
    return [slot for _, slot in sorted(ready, key=lambda item: item[0])]


def clip_homes(fixed_cases, cache_size):
    """Retain a home for every start and add alternate slots that can cache its clip."""
    allowed = [set(cases) for cases in fixed_cases]
    clips = [{clip for clip, _ in cases} for cases in allowed]
    if any(len(items) > cache_size for items in clips):
        raise ValueError('The fixed scene assignment exceeds the renderer cache per slot')
    for home, cases in enumerate(fixed_cases):
        for case in sorted(cases, key=str):
            clip, _ = case
            candidates = [slot for slot, slot_cases in enumerate(allowed)
                          if slot != home and case not in slot_cases
                          and (clip in clips[slot] or len(clips[slot]) < cache_size)]
            if candidates:
                slot = min(candidates, key=lambda index: (clip not in clips[index], len(clips[index]), len(allowed[index]), index))
                allowed[slot].add(case)
                clips[slot].add(clip)
    return allowed


def sync_work(queues, lanes, lane_slots, warmed, hot):
    groups = defaultdict(list)
    for queue in queues:
        for task in queue:
            groups[task["group"]].append(task)
    for tasks in groups.values():
        tasks.sort(key=lambda task: task["member"])
        if [task["member"] for task in tasks] != [0, 1]:
            raise ValueError("Shared rollout queue requires complete two-trajectory groups")
    positions = {original: pos for pos, original in enumerate(lanes)}
    slots = {}
    for original in lanes:
        _, pair = lane_slots[original]
        slots[pair[0]] = tuple(positions[i] for i in pair)

    def case_for(group):
        task = groups[group][0]
        return task["clip"], task["policy_start_us"]

    if hot and any(case_for(group) not in warmed for group in groups):
        raise ValueError("Shared rollout queue requires a warmed simulation slot for each measured scene")
    return groups, slots, case_for, GroupQueue(sorted(groups), case_for, warmed, hot)


def write_pair(lanes, task_lanes, seq, tasks, command, write_json, ahead=0):
    for pos, task in zip(task_lanes, tasks, strict=True):
        write_json(lanes[pos] / f"{command}-{seq[pos] + ahead}.json", task)


def prefetch_sync_round(queues, lanes, active_lanes, lane_slots, seq, warmed, hot, write_json):
    groups, slots, _, queue = sync_work(queues, active_lanes, lane_slots, warmed, hot)
    reserved = {}
    for slot, task_lanes in slots.items():
        group = queue.take(slot)
        if group is not None:
            reserved[slot] = group
            write_pair(lanes, task_lanes, seq, groups[group], "prefetch", write_json)
    return reserved


def collect_sync_round(queues, lanes, active_lanes, lane_slots, seq, warmed, hot,
                       prefetched, prefetch, write_json, check, scorer, evaluate):
    groups, slots, case_for, queue = sync_work(queues, active_lanes, lane_slots, warmed, hot)
    pending = dict(prefetched)
    for group in pending.values():
        queue.entries.remove(group)
    active = {}
    futures = []
    started = time.monotonic()
    while active or queue.entries or pending:
        check()
        if time.monotonic() - started > 1800:
            raise TimeoutError("Shared synchronous rollout queue stalled")
        for slot, task_lanes in slots.items():
            old = active.get(slot)
            if old is not None:
                group, finished = old
                for i, pos in enumerate(task_lanes):
                    done = lanes[pos] / f"done-{seq[pos]}.json"
                    if pos not in finished and done.is_file():
                        row = json.loads(done.read_text())
                        if row["seed"] != groups[group][i]["seed"]:
                            raise ValueError("Stale shared-queue rollout receipt")
                        row["scoring_enqueued_epoch_s"] = time.time()
                        futures.append(scorer.submit(evaluate, row))
                        finished.add(pos)
                if len(finished) == len(task_lanes):
                    for pos in task_lanes:
                        seq[pos] += 1
                    warmed.setdefault(case_for(group), set()).add(slot)
                    del active[slot]
            if slot not in active:
                group = pending.pop(slot) if slot in pending else queue.take(slot)
                if group is not None:
                    write_pair(lanes, task_lanes, seq, groups[group], "cmd", write_json)
                    active[slot] = group, set()
        if prefetch:
            for slot, (running, _) in active.items():
                if slot in pending:
                    continue
                group = queue.take(slot, avoid=case_for(running))
                if group is not None:
                    pending[slot] = group
                    write_pair(lanes, slots[slot], seq, groups[group], "prefetch", write_json, ahead=1)
        time.sleep(.05)
    return futures
