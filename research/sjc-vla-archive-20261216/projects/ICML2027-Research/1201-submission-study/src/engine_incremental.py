"""Exact per-agent incremental nuPlan baselines for already-open development scenes."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from struct import pack
from time import perf_counter

import numpy as np
from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

from engine_acquire import Board, run_strategy, snapshot_manager
from engine_nuplan import WORLDS, reachable_all_clear, write_atomic


METHODS = ('stock', 'memo', 'local_transition', 'local_geometry', 'semantic', 'across')


def world_bits(values):
    """Use exact IEEE-754 input bytes, including the sign of zero."""
    return pack('>' + 'd' * len(values), *values)


class LocalTransitions:
    def __init__(self, counts, memo_geometry, track_reads=False):
        self.counts, self.memo_geometry = counts, memo_geometry
        self.states, self.footprints = {}, {}
        self.paths, self.canonical_paths = {}, {}
        self.track_reads = track_reads
        self.begin_step()

    def begin_step(self):
        self.step_solver_inputs, self.step_euler_misses, self.step_footprint_misses = {}, [], []

    def solve(self, policy, state, lead, dt):
        started = perf_counter()
        key = world_bits((state.progress, state.velocity, lead.progress, lead.velocity, lead.length_rear, dt,
                          *policy.idm_params))
        if self.track_reads:
            self.step_solver_inputs[policy.track_token] = key
        found = self.states.get(key)
        if found is None:
            stage = perf_counter()
            found = IDMPolicy.solve_forward_euler_idm_policy(policy, state, lead, dt)
            self.counts['transition_native_s'] += perf_counter() - stage
            self.counts['transition_native'] += 1
            self.states[key] = found
            if self.track_reads:
                self.step_euler_misses.append(policy.track_token)
        else:
            self.counts['transition_cache_hits'] += 1
        self.counts['solver_and_lookup_s'] += perf_counter() - started
        return found

    def footprint(self, agent):
        started = perf_counter()
        if self.memo_geometry:
            path = agent._path
            path_id = self.paths.get(path)
            if path_id is None:
                samples = [(s.progress, s.x, s.y, s.heading) for s in path.get_sampled_path()]
                token = np.asarray(samples, dtype='>f8').tobytes()
                path_id = self.canonical_paths.setdefault(token, len(self.canonical_paths) + 1)
                self.paths[path] = path_id
            key = (agent._initial_state.metadata.track_token, path_id,
                   world_bits((agent.progress, agent.velocity, agent.length, agent.width, agent._policy.headway_time)))
            polygon = self.footprints.get(key)
        else:
            polygon = None
        if polygon is None:
            stage = perf_counter()
            polygon = IDMAgent.projected_footprint.fget(agent)
            self.counts['footprint_native_s'] += perf_counter() - stage
            self.counts['footprint_native'] += 1
            if self.track_reads:
                self.step_footprint_misses.append(agent._initial_state.metadata.track_token)
            if self.memo_geometry:
                self.footprints[key] = polygon
        else:
            # The official getter also refreshes the interpolated actor state
            # and clears its dirty flag. Preserve that observable side effect.
            _ = agent.agent
            self.counts['footprint_cache_hits'] += 1
        self.counts['footprint_wall_s'] += perf_counter() - started
        return polygon


class MemoAgent(IDMAgent):
    def propagate(self, lead_agent, tspan):
        stage = perf_counter()
        super().propagate(lead_agent, tspan)
        self.local.counts['agent_propagation_s'] += perf_counter() - stage
        self.local.counts['agent_propagation_requests'] += 1

    @property
    def projected_footprint(self):
        return self.local.footprint(self)


class MemoPolicy(IDMPolicy):
    def solve_forward_euler_idm_policy(self, agent, lead_agent, sampling_time):
        return self.local.solve(self, agent, lead_agent, sampling_time)


@dataclass
class QueryEvent:
    corridor: object
    broad: dict = field(default_factory=dict)
    members: dict = field(default_factory=dict)
    unique_nearest: tuple | None = None


class IncrementalCandidateMap(STRTreeOccupancyMap):
    def __init__(self, event, prior, parent):
        super().__init__(event.members)
        self.event, self.prior, self.parent = event, prior, parent

    def get_nearest_entry_to(self, geometry_id):
        start = perf_counter()
        counts = self.parent.counts
        counts['nearest_requests'] += 1
        if self.prior is not None and self.prior.unique_nearest is not None:
            old_geometry_id, neighbor, distance = self.prior.unique_nearest
            if old_geometry_id == geometry_id:
                self.event.unique_nearest = self.prior.unique_nearest
                counts['nearest_cache_hits'] += 1
                counts['nearest_wall_s'] += perf_counter() - start
                return neighbor, self.get(neighbor), distance
        counts['nearest_indexed'] += 1
        nearest, polygon, distance = super().get_nearest_entry_to(geometry_id)
        self_shape = self.get(geometry_id)
        if any(self_shape.distance(other) <= distance + 1e-8 for token, other in self._geom_map.items()
               if token not in (geometry_id, nearest)):
            # Subset-tree packing might change a tied neighbor identity.
            counts['nearest_tie_native'] += 1
            official = STRTreeOccupancyMap.intersects(self.parent, self.event.corridor)
            nearest, polygon, distance = official.get_nearest_entry_to(geometry_id)
        else:
            self.event.unique_nearest = (geometry_id, nearest, distance)
        counts['nearest_wall_s'] += perf_counter() - start
        return nearest, polygon, distance


class IncrementalMap(STRTreeOccupancyMap):
    def __init__(self, geom_map, counts, previous, save_trace):
        super().__init__(geom_map)
        self.bounds = {key: shape.bounds for key, shape in geom_map.items()}
        self.counts, self.previous, self.save_trace = counts, previous, save_trace
        self.trace = {}
        self.tick = self.ordinal = 0

    def set(self, geometry_id, geometry):
        super().set(geometry_id, geometry)
        self.bounds[geometry_id] = geometry.bounds

    def insert(self, geometry_id, geometry):
        self.set(geometry_id, geometry)

    def remove(self, geometry_ids):
        super().remove(geometry_ids)
        for token in geometry_ids:
            self.bounds.pop(token)

    def start_tick(self, tick):
        self.tick, self.ordinal = tick, 0

    def intersects(self, geometry):
        t0 = perf_counter()
        self.counts['corridor_queries'] += 1
        key = (self.tick, self.ordinal)
        self.ordinal += 1
        prior = self.previous.get(key)
        if prior is not None and not self.shapes_equal(prior.corridor, geometry):
            prior = None
        if prior is not None:
            self.counts['same_corridor_with_source'] += 1
        event = QueryEvent(geometry)
        current_same_members = set(prior.members) if prior is not None else set()
        x0, y0, x1, y1 = geometry.bounds
        recomputed = 0
        for token, (a, b, c, d) in self.bounds.items():
            if a > x1 or c < x0 or b > y1 or d < y0:
                continue
            polygon = self.get(token)
            event.broad[token] = polygon
            source = prior.broad.get(token) if prior is not None else None
            same_parent_geometry = source is not None and self.shapes_equal(source, polygon)
            if same_parent_geometry:
                self.counts['corridor_pair_tests_reused'] += 1
                crossed = token in prior.members
                if crossed:
                    current_same_members.discard(token)
            else:
                recomputed += 1
                crossed = polygon.intersects(geometry)
                if crossed:
                    # A new or edited intersecting polygon invalidates nearest reuse.
                    current_same_members.add(token)
            if crossed:
                event.members[token] = polygon
        self.counts['corridor_pair_tests_native'] += recomputed
        if prior is not None and recomputed == 0:
            self.counts['corridor_all_narrow_tests_reused'] += 1
        if self.save_trace:
            self.trace[key] = event
        self.counts['corridor_wall_s'] += perf_counter() - t0
        return IncrementalCandidateMap(event, prior if not current_same_members else None, self)

    def shapes_equal(self, a, b):
        if a is b:
            self.counts['geometry_identity_hits'] += 1
            return True
        self.counts['geometry_exact_checks'] += 1
        return a.equals_exact(b, 0.0)


class LocalEvaluator:
    def __init__(self, board, variant):
        self.board, self.variant = board, variant
        self.counts, self.previous = Counter(), {}
        self.local = LocalTransitions(self.counts, memo_geometry=variant != 'local_transition')
        self.previous_cell = None

    def run(self, action, world):
        b = self.board
        s = b.scenario
        before = self.counts.copy()
        t0 = perf_counter()
        semantic = self.variant == 'semantic'
        manager = snapshot_manager(b.initial_manager, s.map_api,
                                   lambda d: IncrementalMap(d, self.counts, self.previous, save_trace=semantic))
        for agent in manager.agents.values():
            agent.__class__ = MemoAgent
            agent.local = self.local
            agent._policy.__class__ = MemoPolicy
            agent._policy.local = self.local
        actors = []
        steps = []
        edited = b.leads[world]
        ego = b.egos[action]
        self.counts['setup_s'] += perf_counter() - t0
        for t in range(s.expected_steps):
            start = perf_counter()
            step_before = self.counts.copy()
            manager.agent_occupancy.start_tick(t)
            if t:
                dt = s.time_points[t].time_s - s.time_points[t - 1].time_s
                manager.propagate_agents(ego[t - 1], dt, t, b.signals[t], [*b.open_tracks[t], edited[t]], 100.)
            tracks = list(manager.get_active_agents(t, None, None).tracked_objects)
            actors.append([*tracks, *b.open_tracks[t], edited[t]])
            steps.append(dict(step=t, cpu_s=perf_counter() - start, counts=delta(self.counts, step_before)))
        source = self.previous_cell
        self.previous = manager.agent_occupancy.trace
        self.previous_cell = (action, world)
        return actors, steps, delta(self.counts, before), source


def delta(after, before):
    return {k: v - before[k] for k, v in after.items() if v != before[k]}


def run_local(board, method):
    start = perf_counter()
    evaluator = LocalEvaluator(board, method)
    records, traces = {}, {}
    bookkeeping = Counter()
    for name, ego in board.egos.items():
        t = perf_counter()
        clear = reachable_all_clear(board.scenario, ego, board.initial_manager.agents, board.leader)
        background_clear = board.known_background_clear(name)
        bookkeeping['prescreen_once_s'] += perf_counter() - t
        for world in board.leads:
            t = perf_counter()
            bit = board.geometry(name, world, clear, background_clear)
            bookkeeping['foreground_per_cell_s'] += perf_counter() - t
            if bit is not None:
                records[name, world] = dict(bit=bit, source='geometry')
                continue
            t = perf_counter()
            frames, steps, counts, source = evaluator.run(name, world)
            elapsed = perf_counter() - t
            t = perf_counter()
            bit = board.score(name, frames)
            bookkeeping['scoring_s'] += perf_counter() - t
            records[name, world] = dict(bit=bit, source='queried', runtime_s=elapsed, steps=steps,
                                        work=counts, previous_source=source)
            traces[name, world] = frames
    return dict(wall_s=perf_counter() - start, work=dict(evaluator.counts), parts_s=dict(bookkeeping),
                records=records, counts=dict(Counter(row['source'] for row in records.values()))), traces


def fingerprints(histories, exclude=None):
    def row(a):
        velocity = getattr(a, 'velocity', None)
        values = (a.center.x, a.center.y, a.center.heading, a.box.length, a.box.width,
                  *(tuple(velocity.array) if velocity is not None else ()))
        return a.tracked_object_type.name, world_bits(values)
    return {key: [{a.track_token: row(a) for a in frame if a.track_token != exclude} for frame in trace]
            for key, trace in histories.items()}


def verify(runs, native, all_fingerprints, leader):
    for method, result in runs.items():
        for key, record in result['records'].items():
            assert record['bit'] == runs['stock']['records'][key]['bit'], ('label', method, key)
            if method != 'stock' and record['source'] == 'queried':
                for t, (a, b) in enumerate(zip(all_fingerprints[method][key], native[key])):
                    assert a == b, ('per-tick state', method, key, t,
                                    sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))[:10])
            if record['source'] == 'certified':
                anchor = (record.get('guard_anchor_action', key[0]), record['guard_anchor'])
                for t, (a, b) in enumerate(zip(native[anchor], native[key])):
                    assert {k: v for k, v in a.items() if k != leader} == {k: v for k, v in b.items() if k != leader}, (
                        'certified per-tick state', method, key, anchor, t)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--token', required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--submitted', type=Path)
    cli.add_argument('--seconds', type=float, default=6)
    cli.add_argument('--actions', nargs='+', default=['keep', 'accelerate'])
    cli.add_argument('--worlds', nargs='+', default=[r[0] for r in WORLDS])
    cli.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    cli.add_argument('--repeat', type=int, default=1)
    args = cli.parse_args()
    if 'stock' not in args.methods or len(set(args.methods)) != len(args.methods):
        cli.error('The native stock path and unique treatment names are required')
    data = args.manifest.read_bytes()
    record, = (row for row in json.loads(data)['scenarios'] if row['token'] == args.token)
    source = None
    if args.submitted:
        source = args.submitted.read_bytes()
        proposed, = (row['actions'] for row in map(json.loads, source.splitlines()) if row['token'] == args.token)
    else:
        proposed = None
    trials = []
    for index in range(args.repeat):
        board = Board(record, args.seconds, args.actions, args.worlds, proposed)
        order = list(args.methods if index % 2 == 0 else args.methods[::-1])
        runs, geometry = {}, {}
        for method in order:
            data_for_method, traces = (run_local(board, method) if method in ('local_transition', 'local_geometry', 'semantic')
                                       else run_strategy(board, method))
            runs[method] = data_for_method
            geometry[method] = fingerprints(traces)
            print(f'round={index} {method} {data_for_method["wall_s"]:.3f}s {data_for_method["counts"]}', flush=True)
        verify(runs, geometry['stock'], geometry, board.leader)
        for result in runs.values():
            result['records'] = [dict(action=key[0], world=key[1], **row) for key, row in result['records'].items()]
        trials.append(dict(round=index, order=order, init_s=board.init_s, tracking_s=board.tracking_s,
                           route_s=board.route_s, methods=runs))
    write_atomic(args.output, dict(scenario=record, trials=trials, actions=list(board.plans),
                                  worlds=args.worlds, seconds=args.seconds, exact_full_pose_and_velocity_parity=True,
                                  manifest_sha256=hashlib.sha256(data).hexdigest(),
                                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                  candidate_sha256=hashlib.sha256(source).hexdigest() if source else None))


if __name__ == '__main__':
    main()
