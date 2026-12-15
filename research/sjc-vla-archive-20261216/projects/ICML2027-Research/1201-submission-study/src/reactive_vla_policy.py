"""Direct winner acquisition from deterministic nuPlan feedback.

The two policies share the observable inputs, optimistic decision rule and
numerical certificate. The within-action policy only searches native source
histories for the current ego plan. The cross-action policy may also inspect
native histories already acquired for other ego plans.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from numbers import Integral
from time import perf_counter

from acquisition_trace import anchor, certify, score_source
from engine_acquire import actor_geometry
from engine_nuplan import reachable_all_clear, vector_contacts


def _ranking(board, priority):
    actions = tuple(board.plans)
    values = tuple(priority)
    if (not actions or not board.leads or len(actions) != len(values)
            or any(not isinstance(v, Integral) for v in values) or set(values) != set(range(len(actions)))):
        raise ValueError("Expected a complete zero-based ranking in native board action order")
    return {action: int(p) for action, p in zip(actions, values)}


def _aliases(board, rank):
    """Identical serialized tracked states and route verdicts share physical outcomes."""
    groups = {}
    for action, egos in board.egos.items():
        route = board.route[action]
        signature = (tuple(tuple(ego) for ego in egos), route["drivable"], route["progress"])
        groups.setdefault(signature, []).append(action)
    representative = {a: min(group, key=rank.__getitem__) for group in groups.values() for a in group}
    return {a: representative[a] for a in board.plans}


def _bounds(actions, worlds, labels):
    bounds = {}
    for action in actions:
        known = [labels[action, world] for world in worlds if (action, world) in labels]
        lower = sum(bit == 0 for bit in known)
        bounds[action] = (lower, lower + len(worlds) - len(known))
    return bounds


def _next(actions, worlds, rank, labels):
    bounds = _bounds(actions, worlds, labels)
    # Best-case a versus worst-case b is achievable under independent unresolved
    # cells. Alias groups are collapsed before this comparison.
    contenders = [action for action in actions if all(
        (bounds[action][0], rank[action]) < (bounds[other][1], rank[other])
        for other in actions if other != action)]
    if len(contenders) == 1:
        return contenders[0], None, bounds
    if not contenders:
        raise ValueError("At least one compatible winner must remain")
    optimistic = min(contenders, key=lambda a: (bounds[a][0], rank[a]))
    world = next((world for world in worlds if (optimistic, world) not in labels), None)
    if world is None:
        raise ValueError("An already fully known optimistic winner should be certified")
    return None, (optimistic, world), bounds


def _sorted_hits(hits):
    return {k: sorted(v) for k, v in hits.items()}


def _first_event(board, hits):
    tick = min((t for v in hits.values() for t, _ in v), default=None)
    if tick is None:
        return {"first_contact_tick": None, "first_contact_seconds": None}
    times = board.scenario.time_points
    return {"first_contact_tick": tick, "first_contact_seconds": (times[tick].time_us - times[0].time_us) / 1e6}


def _geometry_digest(frames, exclude=None):
    rows = [actor_geometry(actors, exclude=exclude) for actors in frames]
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _known(board, actions, worlds, times):
    records = []
    for action in actions:
        ego, route = board.egos[action], board.route[action]
        start = perf_counter()
        clear = reachable_all_clear(board.scenario, ego, board.initial_manager.agents, board.leader)
        times["envelope_s"] += perf_counter() - start
        start = perf_counter()
        background = _sorted_hits(vector_contacts(ego, board.open_tracks, board.leader))
        times["known_background_once_s"] += perf_counter() - start
        route_pass = bool(route["drivable"] and route["progress"])
        for world in worlds:
            start = perf_counter()
            witnesses = {k: list(v) for k, v in background.items()}
            front = vector_contacts(ego, [[a] for a in board.leads[world]], board.leader)["front"]
            witnesses["front"].extend(front)
            witnesses = _sorted_hits(witnesses)
            times["foreground_geometry_s"] += perf_counter() - start
            collided = any(witnesses.values())
            if not route_pass or collided or clear:
                records.append({"action": action, "world": world, "bit": int(route_pass and not collided),
                                "source": "geometry", "known_route_pass": route_pass,
                                "contact_witnesses": witnesses, **_first_event(board, witnesses)})
    return records


def run_decision(board, priority, family):
    """Acquire the exact winner without access to target outcomes other than native queries."""
    if family not in ("within", "across"):
        raise ValueError("family must be within or across")
    start_all = perf_counter()
    parts = Counter(board_init_s=board.init_s, ego_tracking_s=board.tracking_s, route_scoring_s=board.route_s)
    stage = perf_counter()
    rank = _ranking(board, priority)
    aliases = _aliases(board, rank)
    actions = tuple(a for a, rep in aliases.items() if a == rep)
    worlds = tuple(board.leads)
    parts["alias_preparation_s"] = perf_counter() - stage
    records = _known(board, actions, worlds, parts)
    labels = {(r["action"], r["world"]): r["bit"] for r in records}
    prior = []
    while True:
        stage = perf_counter()
        winner, key, bounds = _next(actions, worlds, rank, labels)
        parts["lazy_decision_s"] += perf_counter() - stage
        if winner is not None:
            break
        action, world = key
        ego, lead, route = board.egos[action], board.leads[world], board.route[action]
        previous = [item for item in prior if item[0][0] == action]
        if family == "across":
            previous.extend(item for item in prior if item[0][0] != action)
        attempts = []
        chosen = None
        for source_key, source, background_hash in previous:
            stage = perf_counter()
            passed, reason, checks = certify(source, ego, lead, board.leader)
            guard_s = perf_counter() - stage
            parts["guard_s"] += guard_s
            attempts.append({"action": source_key[0], "world": source_key[1],
                             "passed": bool(passed), "reason": reason, "checks": checks, "guard_s": guard_s})
            if passed:
                chosen = (source_key, source, background_hash)
                break
        row = {"action": action, "world": world, "guard_attempts": attempts}
        if chosen is not None:
            source_key, source, background_hash = chosen
            row.update(source="certified", guard_anchor_action=source_key[0], guard_anchor=source_key[1],
                       background_sha256=background_hash)
        else:
            stage = perf_counter()
            source = anchor(board.scenario, board.initial_manager, board.leader, lead, ego, board.plans[action])
            elapsed = perf_counter() - stage
            parts["native_audited_rollout_s"] += elapsed
            row.update(source="queried", runtime_s=elapsed, audit_events=len(source["events"]))
            stage = perf_counter()
            frames = [list(frame.observation.tracked_objects) for frame in source["history"].data]
            background_hash = _geometry_digest(frames, board.leader)
            row["geometry_sha256"] = _geometry_digest(frames)
            parts["parity_receipt_s"] += perf_counter() - stage
            prior.append((key, source, background_hash))
        stage = perf_counter()
        hits, bit = score_source(source, ego, lead, board.leader, route)
        parts["scoring_transferred_s" if chosen is not None else "scoring_native_s"] += perf_counter() - stage
        row.update(bit=bit, hits=_sorted_hits(hits), **_first_event(board, hits))
        labels[key] = bit
        records.append(row)
    elapsed = perf_counter() - start_all
    counts = Counter(geometry=0, queried=0, certified=0)
    counts.update(r["source"] for r in records)
    counts["guard_attempts"] = sum(len(r.get("guard_attempts", ())) for r in records)
    counts["guard_refusals"] = sum(r["source"] == "queried" and bool(r["guard_attempts"]) for r in records)
    counts["cross_ego_certified"] = sum(r["source"] == "certified" and r["guard_anchor_action"] != r["action"]
                                        for r in records)
    counts["unresolved"] = len(actions) * len(worlds) - len(labels)
    counts["alias_slots"] = len(aliases) - len(actions)
    counts["target_cells"] = len(aliases) * len(worlds)
    counts["unique_target_cells"] = len(actions) * len(worlds)
    shared = board.init_s + board.tracking_s + board.route_s
    return dict(family=family, status="certified", winner=winner, winner_index=list(rank).index(winner),
                actions=list(rank), canonical_actions=list(actions), aliases=aliases, worlds=list(worlds),
                winner_failure_bounds=list(bounds[winner]), failure_bounds={a: list(bounds[rep]) for a, rep in aliases.items()},
                n_queries=counts["queried"], counts=dict(counts), records=records, parts_s=dict(parts),
                decision_wall_s=elapsed, common_preparation_s=shared, wall_s=elapsed + shared,
                wall_without_native_receipt_hashing_s=elapsed + shared - parts["parity_receipt_s"])


def verify_decision(board, priority, result, stock_records, stock_frames):
    """Audit a completed arm against separately executed, exhaustive native truth."""
    rank = _ranking(board, priority)
    actions, worlds = tuple(result["canonical_actions"]), tuple(board.leads)
    aliases = result["aliases"]
    keys = {(a, w) for a in rank for w in worlds}
    if set(stock_records) != keys or set(stock_frames) != keys:
        raise ValueError("Native audit does not cover the full original menu")
    if aliases != _aliases(board, rank) or actions != tuple(a for a, rep in aliases.items() if a == rep):
        raise ValueError("Incorrect original proposal aliases")
    truth_winner = min(rank, key=lambda a: (sum(stock_records[a, w]["bit"] == 0 for w in worlds), rank[a]))
    if result["winner"] != truth_winner or result["winner_index"] != list(rank).index(truth_winner):
        raise ValueError("Certified winner disagrees with exhaustive native truth")
    for action, rep in aliases.items():
        if action != rep:
            for world in worlds:
                if (stock_records[action, world]["bit"] != stock_records[rep, world]["bit"]
                        or _geometry_digest(stock_frames[action, world]) != _geometry_digest(stock_frames[rep, world])):
                    raise ValueError("Duplicate proposals have different native labels or histories")
    labels = {}
    paid = []
    started = False
    for row in result["records"]:
        action, world = key = row["action"], row["world"]
        if action not in actions or key in labels or key not in stock_records or row["bit"] != stock_records[key]["bit"]:
            raise ValueError(f"Feedback is repeated, misbound or incorrect for {key}")
        frames = stock_frames[key]
        truth_hits = _sorted_hits(vector_contacts(board.egos[action], frames, board.leader))
        if row["source"] == "geometry":
            if started or any(any(hit not in truth_hits[k] for hit in v) for k, v in row["contact_witnesses"].items()):
                raise ValueError(f"Known geometry has an invalid native witness for {key}")
            event = _first_event(board, row["contact_witnesses"])
        else:
            started = True
            _, expected, _ = _next(actions, worlds, rank, labels)
            if expected != key or row["hits"] != truth_hits:
                raise ValueError(f"Non-Lazy request or wrong native contact timeline for {key}")
            available = [k for k in paid if k[0] == action]
            if result["family"] == "across":
                available.extend(k for k in paid if k[0] != action)
            attempts = row["guard_attempts"]
            sources = [(r["action"], r["world"]) for r in attempts]
            if sources != available[:len(sources)] or any(r["passed"] for r in attempts[:-1]):
                raise ValueError(f"Guard attempted a source outside its query history for {key}")
            event = _first_event(board, truth_hits)
            if row["source"] == "queried":
                if (sources != available or any(r["passed"] for r in attempts)
                        or row["geometry_sha256"] != _geometry_digest(frames)):
                    raise ValueError(f"Instrumented native history changed for {key}")
                paid.append(key)
            elif row["source"] == "certified":
                ancestor = (row["guard_anchor_action"], row["guard_anchor"])
                if (not attempts or not attempts[-1]["passed"] or ancestor != sources[-1]
                        or row["background_sha256"] != _geometry_digest(frames, board.leader)):
                    raise ValueError(f"Guard reused invalid native background or source for {key}")
            else:
                raise ValueError(f"Unknown feedback source for {key}")
        if any(row[k] != value for k, value in event.items()):
            raise ValueError(f"Contact clock changed for {key}")
        labels[key] = row["bit"]
    found, next_cell, bounds = _next(actions, worlds, rank, labels)
    if (found != truth_winner or next_cell is not None or len(paid) != result["n_queries"]
            or list(bounds[found]) != result["winner_failure_bounds"]):
        raise ValueError("Receipt ended before the winner was uniquely determined")
    return dict(winner=truth_winner, verified_cells=len(labels), native_queries=len(paid),
                exhaustive_cells=len(keys), exact_verified=True)
