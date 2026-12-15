"""Compare an actual whole-rollout certificate on top of the incremental fallback."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

from acquisition_trace import capture_manager, certify
from engine_acquire import Board, run_strategy, signatures, snapshot_manager
from engine_incremental import IncrementalCandidateMap, IncrementalMap, LocalTransitions, MemoAgent, MemoPolicy
from engine_incremental import delta, fingerprints, run_local, verify
from engine_nuplan import WORLDS, reachable_all_clear, write_atomic
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap


class AuditedIncrementalCandidateMap(IncrementalCandidateMap):
    def get_nearest_entry_to(self, geometry_id):
        closest, polygon, distance = super().get_nearest_entry_to(geometry_id)
        self.parent.audit[-1]['nearest'] = (geometry_id, closest, distance)
        return closest, polygon, distance


class HybridOccupancy(IncrementalMap):
    def __init__(self, geometries, counts, previous, audit):
        super().__init__(geometries, counts, previous, save_trace=True)
        self.index = 0
        self.audit = audit

    def start_tick(self, tick):
        super().start_tick(tick)
        self.index = tick

    def intersects(self, geometry):
        view = super().intersects(geometry)
        stage = perf_counter()
        self.audit.append(dict(index=self.index, query=geometry, members=view.event.members, nearest=None))
        wrapped = AuditedIncrementalCandidateMap(view.event, view.prior, self)
        self.counts['rich_trace_containers_s'] += perf_counter() - stage
        return wrapped


class HybridLocal:
    def __init__(self, board, *, rich_trace=True, exact_prefix=False, track_reads=False):
        self.board = board
        self.rich_trace = rich_trace
        self.prefixes, self.prefix_uses = signatures(board) if exact_prefix else ({}, {})
        self.prefix_cache = {}
        self.prev_local_trace = {}
        self.prev_reads = {}
        self.prev_source = None
        self.track_reads = track_reads
        self.counts = Counter()
        self.local = LocalTransitions(self.counts, memo_geometry=True, track_reads=track_reads)

    def execute(self, action, world):
        b = self.board
        audit, radius_events, timing = [], {}, Counter()
        stage = perf_counter()
        def restore(base):
            if self.rich_trace:
                occupancy = lambda d: HybridOccupancy(d, self.counts, self.prev_local_trace, audit)
            else:
                occupancy = lambda d: IncrementalMap(d, self.counts, self.prev_local_trace, save_trace=True)
            reset = snapshot_manager(base, b.scenario.map_api, occupancy)
            for agent in reset.agents.values():
                agent.__dict__.pop('propagate', None)
                agent.__class__ = MemoAgent
                agent.local = self.local
                agent._policy.__class__ = MemoPolicy
                agent._policy.local = self.local
                agent._policy.track_token = agent._initial_state.metadata.track_token
            if self.rich_trace:
                capture_manager(reset, audit, radius_events, timing)
            return reset

        manager = restore(b.initial_manager)
        prefix = self.prefixes.get((action, world), [])
        latest = None
        inherited_geometry = {}
        all_reads = {}
        self.counts['setup_s'] += perf_counter() - stage
        current_ego, current_lead = b.egos[action], b.leads[world]
        frames, steps = [], []
        for t in range(b.scenario.expected_steps):
            start = perf_counter()
            before = self.counts.copy()
            if self.track_reads:
                self.local.begin_step()
            key = prefix[t - 1] if t and prefix else None
            cached = self.prefix_cache.get(key)
            if cached is not None:
                latest, observed, events, entries, radius, reads = cached
                inherited_geometry.update(entries)
                if self.rich_trace:
                    radius_events[t] = radius
                    audit.extend(events)
                self.counts['exact_prefix_steps_hit'] += 1
            else:
                if latest is not None:
                    manager = restore(latest)
                    latest = None
                    self.counts['exact_prefix_restores'] += 1
                begin_events = len(audit)
                manager.agent_occupancy.start_tick(t)
                if t:
                    dt = b.scenario.time_points[t].time_s - b.scenario.time_points[t - 1].time_s
                    manager.propagate_agents(current_ego[t - 1], dt, t, b.signals[t], [*b.open_tracks[t], current_lead[t]], 100.)
                observed = list(manager.get_active_agents(t, None, None).tracked_objects)
                reads = self.local.step_solver_inputs if self.track_reads else None
                if self.prefix_uses.get(key, 0) > 1:
                    snapshot = snapshot_manager(manager, b.scenario.map_api, STRTreeOccupancyMap)
                    entries = {(t, i): manager.agent_occupancy.trace[t, i] for i in range(manager.agent_occupancy.ordinal)}
                    self.prefix_cache[key] = snapshot, observed, audit[begin_events:], entries, radius_events.get(t), reads
                    self.counts['exact_prefix_snapshots'] += 1
            frames.append([*observed, *b.open_tracks[t], current_lead[t]])
            steps.append(dict(step=t, cpu_s=perf_counter() - start, work=delta(self.counts, before)))
            if self.track_reads:
                earlier = self.prev_reads.get(t, {})
                steps[-1]['changed_numerical_read_ids'] = sorted(token for token in earlier.keys() | reads.keys()
                                                                 if earlier.get(token) != reads.get(token))
                steps[-1]['native_euler_ids'] = sorted(self.local.step_euler_misses)
                steps[-1]['projected_box_rebuild_ids'] = sorted(self.local.step_footprint_misses)
                all_reads[t] = reads
        self.prev_local_trace = inherited_geometry | manager.agent_occupancy.trace
        compare_source = self.prev_source
        self.prev_source = (action, world)
        self.prev_reads = all_reads
        if self.rich_trace:
            assert len(current_ego) == len(radius_events) + 1
            assert all('actual' in event for event in audit)
        return dict(events=audit, filters=radius_events, lead=current_lead, egos=current_ego, frames=frames, steps=steps,
                    extra_hook_reads_s=timing['extra_hook_reads_s'], compared_previous_source=compare_source)


def run_hybrid(board, *, use_guard=True, exact_prefix=False, allow_cross_action=True, track_reads=False):
    start = perf_counter()
    local = HybridLocal(board, rich_trace=use_guard, exact_prefix=exact_prefix, track_reads=track_reads)
    prior, records, traces = [], {}, {}
    pieces = Counter()
    for action, states in board.egos.items():
        stage = perf_counter()
        clear = reachable_all_clear(board.scenario, states, board.initial_manager.agents, board.leader)
        background_clear = board.known_background_clear(action)
        pieces['whole_known_geometry_once_s'] += perf_counter() - stage
        for world, lead in board.leads.items():
            stage = perf_counter()
            bit = board.geometry(action, world, clear, background_clear)
            pieces['foreground_per_cell_s'] += perf_counter() - stage
            key = action, world
            if bit is not None:
                records[key] = dict(bit=bit, source='geometry')
                continue
            attempts = []
            ordered = [item for item in prior if item[0] == action]
            if allow_cross_action:
                ordered.extend(item for item in prior if item[0] != action)
            for source_action, source_world, source in ordered:
                stage = perf_counter()
                proved, reason, checks = certify(source, states, lead, board.leader)
                elapsed = perf_counter() - stage
                pieces['whole_guard_s'] += elapsed
                attempts.append(dict(action=source_action, world=source_world, reason=reason, checks=checks, guard_s=elapsed))
                if proved:
                    stage = perf_counter()
                    frames = [[*(a for a in actors if a.track_token != board.leader), fore]
                              for actors, fore in zip(source['frames'], lead)]
                    bit = board.score(action, frames)
                    pieces['target_scoring_from_source_s'] += perf_counter() - stage
                    records[key] = dict(bit=bit, source='certified', guard_anchor=source_world,
                                        guard_anchor_action=source_action, attempts=attempts)
                    break
            if key in records:
                continue
            stage = perf_counter()
            source = local.execute(action, world)
            elapsed = perf_counter() - stage
            pieces['local_fallback_s' if attempts else 'initial_local_source_s'] += elapsed
            pieces['extra_hook_reads_s_included_in_local_s'] += source['extra_hook_reads_s']
            stage = perf_counter()
            bit = board.score(action, source['frames'])
            pieces['scoring_s'] += perf_counter() - stage
            record = dict(bit=bit, source='queried', steps=source['steps'], attempts=attempts, runtime_s=elapsed,
                          compared_previous_source=source['compared_previous_source'])
            records[key] = record
            traces[key] = source['frames']
            if use_guard:
                prior.append((action, world, source))
    count = Counter(r['source'] for r in records.values())
    count['local_fallback_worlds'] = sum(r['source'] == 'queried' and bool(r['attempts']) for r in records.values())
    count['cross_action_worlds_certified'] = sum(r['source'] == 'certified' and r['guard_anchor_action'] != a
                                               for (a, _), r in records.items())
    return dict(wall_s=perf_counter() - start, counts=dict(count), work=dict(local.counts),
                parts_s=dict(pieces), records=records), traces


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--token', required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--seconds', type=float, default=6.)
    cli.add_argument('--actions', nargs='+', default=['keep', 'accelerate', 'nuplan_log_future'])
    cli.add_argument('--worlds', nargs='+', default=[r[0] for r in WORLDS])
    cli.add_argument('--submitted', type=Path)
    cli.add_argument('--repeat', type=int, default=2)
    cli.add_argument('--prefix', action='store_true', help='Compose exact full-state prefixes with both incremental stages')
    args = cli.parse_args()
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    raw = args.manifest.read_bytes()
    record, = (r for r in json.loads(raw)['scenarios'] if r['token'] == args.token)
    if args.submitted:
        source, = (r['actions'] for r in map(json.loads, args.submitted.read_text().splitlines()) if r['token'] == args.token)
    else:
        source = None
    treatments = ['stock', 'prefix_incremental', 'across', 'prefix_hybrid'] if args.prefix else ['stock', 'semantic', 'across', 'hybrid']
    rounds = []
    for index in range(args.repeat):
        board = Board(record, args.seconds, args.actions, args.worlds, source)
        order = list(treatments if index % 2 == 0 else treatments[::-1])
        runs, geometry = {}, {}
        for method in order:
            if method == 'hybrid':
                row, trace = run_hybrid(board)
            elif method in ('prefix_incremental', 'prefix_hybrid'):
                row, trace = run_hybrid(board, use_guard=method == 'prefix_hybrid', exact_prefix=True)
            elif method == 'semantic':
                row, trace = run_local(board, method)
            else:
                row, trace = run_strategy(board, method)
            print(f'round={index} {method} {row["wall_s"]:.3f}s {row["counts"]}', flush=True)
            runs[method] = row
            geometry[method] = fingerprints(trace)
        verify(runs, geometry['stock'], geometry, board.leader)
        for row in runs.values():
            row['records'] = [dict(action=key[0], world=key[1], **value) for key, value in row['records'].items()]
        rounds.append(dict(round=index, order=order, methods=runs, scenario_prepare_s=board.init_s,
                           tracking_s=board.tracking_s, route_s=board.route_s))
    write_atomic(args.output, dict(scenario=record, actions=list(board.plans), worlds=args.worlds,
                                  trials=rounds, exact_full_pose_and_velocity_parity=True, code_sha256=code,
                                  manifest_sha256=hashlib.sha256(raw).hexdigest()))


if __name__ == '__main__':
    main()
