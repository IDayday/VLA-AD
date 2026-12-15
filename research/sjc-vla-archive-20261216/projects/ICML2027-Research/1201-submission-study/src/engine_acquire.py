"""Actually run each query policy and a fast, exact nuPlan state-only baseline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
import json
from pathlib import Path
from time import perf_counter

from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

import engine_nuplan
from engine_nuplan import (
    CONTROLS, OPEN_TYPES, UPSTREAM_ACTIONS, WORLDS, AuditedNearestMap, CachedEgoController,
    CollisionDependencyAuditMap,
    ReactiveWithLeader, Window, comparable_pose, lead_worlds, label, native_proposals,
    reachable_all_clear, references, replay_ego, rollout, route_metrics,
    same_reactive_geometry, tracking_controller, vector_contacts, write_atomic,
)


class TimedAudit(list):
    preparation_s = 0.0


class TimedAuditMap(CollisionDependencyAuditMap):
    def intersects(self, geometry):
        candidates = STRTreeOccupancyMap.intersects(self, geometry)
        start = perf_counter()
        members = dict(zip(candidates.get_all_ids(), candidates.get_all_geometries()))
        event = {'index': self.index, 'query': geometry, 'members': members, 'nearest': None}
        self.audit.append(event)
        wrapper = AuditedNearestMap(members, event)
        if hasattr(self.audit, 'preparation_s'):
            self.audit.preparation_s += perf_counter() - start
        return wrapper


engine_nuplan.CollisionDependencyAuditMap = TimedAuditMap


class IndexedNearestMap(STRTreeOccupancyMap):
    """Keep native nearest semantics, including STRtree-dependent ties."""

    def __init__(self, members, parent, query):
        super().__init__(members)
        self.parent, self.query = parent, query

    def get_nearest_entry_to(self, geometry_id):
        nearest, polygon, distance = super().get_nearest_entry_to(geometry_id)
        actor = self.get(geometry_id)
        if any(actor.distance(other) <= distance + 1e-8 for token, other in self._geom_map.items()
               if token not in (geometry_id, nearest)):
            # Restricting the spatial index can reorder equidistant choices.
            exact = STRTreeOccupancyMap.intersects(self.parent, self.query)
            return exact.get_nearest_entry_to(geometry_id)
        return nearest, polygon, distance


class IndexedOccupancyMap(STRTreeOccupancyMap):
    """Cache mutable AABBs and index only the exact intersecting subset."""

    def __init__(self, geom_map):
        super().__init__(geom_map)
        self._bounds = {token: obj.bounds for token, obj in geom_map.items()}

    def insert(self, geometry_id, geometry):
        self.set(geometry_id, geometry)

    def set(self, geometry_id, geometry):
        super().set(geometry_id, geometry)
        self._bounds[geometry_id] = geometry.bounds

    def remove(self, geometry_ids):
        super().remove(geometry_ids)
        for token in geometry_ids:
            self._bounds.pop(token)

    def intersects(self, geometry):
        min_x, min_y, max_x, max_y = geometry.bounds
        members = {}
        for token, (a, b, c, d) in self._bounds.items():
            if a <= max_x and min_x <= c and b <= max_y and min_y <= d:
                poly = self.get(token)
                if poly.intersects(geometry):
                    members[token] = poly
        return IndexedNearestMap(members, self, geometry)


def snapshot_manager(source, map_api, occupancy_cls=IndexedOccupancyMap):
    agents = {}
    for token, source_agent in source.agents.items():
        agent = copy(source_agent)
        agent._state = copy(source_agent._state)
        agent._policy = copy(source_agent._policy)
        agent._route = copy(source_agent._route)
        agents[token] = agent
    keys = source.agent_occupancy.get_all_ids()
    polygons = source.agent_occupancy.get_all_geometries()
    return IDMAgentManager(agents, occupancy_cls(dict(zip(keys, polygons))), map_api)


def actor_geometry(actors, exclude=None):
    return {a.track_token: (a.center.x, a.center.y, a.center.heading, a.box.length, a.box.width)
            for a in actors if a.track_token != exclude}


def signatures(board):
    """Compute exact shared input prefixes, using interned identities and equal state tuples."""
    paths, interning, usage = {}, {}, Counter()
    for name, ego in board.egos.items():
        for world, lead in board.leads.items():
            prev = 0
            ids = []
            for index in range(1, board.scenario.expected_steps):
                actor = lead[index]
                deps = (prev, index, *comparable_pose(ego[index - 1]),
                        actor.center.x, actor.center.y, actor.center.heading)
                prev = interning.setdefault(deps, len(interning) + 1)
                ids.append(prev)
                usage[prev] += 1
            paths[name, world] = ids
    return paths, usage


class IndexedStepMemo:
    """Call the unchanged native IDM step on misses, reusing exact common prefixes."""

    def __init__(self, board, use_memo=True):
        self.board = board
        self.prefixes, self.usage = signatures(board) if use_memo else ({}, {})
        self.snapshots = {}
        self.work = Counter()

    def run(self, action, world):
        world_input = self.board.leads[world]
        scenario = self.board.scenario
        manager = snapshot_manager(self.board.initial_manager, scenario.map_api)
        actors = [self._scene(manager, 0, world_input)]
        restored = None
        path = self.prefixes.get((action, world), [])
        for t in range(1, scenario.expected_steps):
            step = path[t - 1] if path else None
            previous = self.snapshots.get(step)
            if previous is not None:
                restored, scene = previous
                self.work['memo_hits'] += 1
                actors.append(scene)
                continue
            if restored is not None:
                manager = snapshot_manager(restored, scenario.map_api)
                restored = None
            elapsed = scenario.time_points[t].time_s - scenario.time_points[t - 1].time_s
            manager.propagate_agents(
                self.board.egos[action][t - 1], elapsed, t, self.board.signals[t],
                [*self.board.open_tracks[t], world_input[t]], 100.0,
            )
            self.work['native_steps'] += 1
            scene = self._scene(manager, t, world_input)
            actors.append(scene)
            if self.usage.get(step, 0) > 1:
                self.snapshots[step] = (snapshot_manager(manager, scenario.map_api), scene)
                self.work['snapshot_writes'] += 1
        return actors

    def _scene(self, manager, t, lead):
        active = list(manager.get_active_agents(t, None, None).tracked_objects)
        return [*active, *self.board.open_tracks[t], lead[t]]


class Board:
    def __init__(self, record, seconds, actions, worlds, submitted=None, allow_missing=False):
        t0 = perf_counter()
        self.scenario = Window(record, seconds)
        self.leader = record['leader']
        start_leads = perf_counter()
        self.leads = lead_worlds(self.scenario, record, [row for row in WORLDS if row[0] in worlds])
        self.lead_scripts_s = perf_counter() - start_leads
        mechanical = references(self.scenario, seconds, [row for row in CONTROLS if row[0] in actions], submitted)
        candidates = [row for row in UPSTREAM_ACTIONS if row in actions] if submitted is None else []
        original, errors = native_proposals(self.scenario, seconds, candidates)
        if errors and not allow_missing:
            raise RuntimeError(f'Cannot reproduce native action pool {errors}')
        self.candidate_errors = errors
        self.plans = {**mechanical, **original}
        self.initial_manager = ReactiveWithLeader(self.scenario, self.leader, next(iter(self.leads.values())))._get_idm_agent_manager()
        self.open_tracks = [[x for x in frame.tracked_objects if x.tracked_object_type.name in OPEN_TYPES]
                            for frame in self.scenario.detections]
        signals = []
        for entries in self.scenario.signals:
            current = defaultdict(list)
            for obj in entries:
                current[obj.status].append(str(obj.lane_connector_id))
            signals.append(current)
        self.signals = signals
        self.init_s = perf_counter() - t0
        t0 = perf_counter()
        self.egos = {name: replay_ego(self.scenario, trajectory) for name, trajectory in self.plans.items()}
        self.tracking_s = perf_counter() - t0
        t0 = perf_counter()
        self.route = {name: route_metrics(self.scenario, ego) for name, ego in self.egos.items()}
        self.route_s = perf_counter() - t0

    def evaluate(self, action, world, audit=None, stock=False):
        initial = None if stock else self.initial_manager
        observation = ReactiveWithLeader(self.scenario, self.leader, self.leads[world], initial, audit)
        tracker = tracking_controller(self.scenario) if stock else CachedEgoController(self.egos[action])
        sim = rollout(self.scenario, tracker, observation, self.plans[action])
        if stock:
            assert [comparable_pose(ego) for ego in sim.extract_ego_state] == [comparable_pose(ego) for ego in self.egos[action]]
        return [list(frame.observation.tracked_objects) for frame in sim.data]

    def known_background_clear(self, action):
        contact = vector_contacts(self.egos[action], self.open_tracks, self.leader)
        return label(contact, self.route[action]) == 1

    def geometry(self, action, world, clear, background_clear):
        if not background_clear:
            return 0
        foreground = [[lead] for lead in self.leads[world]]
        known_hits = vector_contacts(self.egos[action], foreground, self.leader)
        if known_hits['front']:
            return 0
        return 1 if clear else None

    def score(self, action, scene):
        return label(vector_contacts(self.egos[action], scene, self.leader), self.route[action])


def run_strategy(board, strategy):
    t0 = perf_counter()
    records = {}
    known = strategy != 'stock'
    indexed = strategy in ('indexed', 'memo')
    rich = strategy in ('within', 'across')
    if rich:
        from acquisition_trace import anchor as acquire_anchor, certify as certify_pair, score_source
    stage = perf_counter()
    backend = IndexedStepMemo(board, use_memo=strategy == 'memo') if indexed else None
    stage_times = Counter(backend_preparation_s=perf_counter() - stage)
    traces = {}
    prior = []
    for name, ego in board.egos.items():
        anchor = None
        stage = perf_counter()
        clear = reachable_all_clear(board.scenario, ego, board.initial_manager.agents, board.leader) if known else False
        stage_times['envelope_s'] += perf_counter() - stage
        if known:
            stage = perf_counter()
            background_clear = board.known_background_clear(name)
            stage_times['known_background_once_s'] += perf_counter() - stage
        for world, lead in board.leads.items():
            row = {}
            records[name, world] = row
            if known:
                stage = perf_counter()
                bit = board.geometry(name, world, clear, background_clear)
                row['geometry_s'] = perf_counter() - stage
                stage_times['foreground_geometry_s'] += row['geometry_s']
                if bit is not None:
                    row.update(bit=bit, source='geometry')
                    continue
            if strategy == 'guarded' and anchor:
                stage = perf_counter()
                proof, reason, _ = same_reactive_geometry(anchor[2], board.leader, anchor[1], lead)
                row.update(guard_s=perf_counter() - stage, guard_reason=reason, guard_anchor=anchor[0])
                stage_times['guard_s'] += row['guard_s']
                if proof:
                    row.update(bit=anchor[3], source='certified')
                    continue
            if rich:
                previous = [item for item in prior if item[0] == name]
                if strategy == 'across':
                    previous.extend(item for item in prior if item[0] != name)
                attempts = []
                certificate = None
                for source_name, source_world, source in previous:
                    stage = perf_counter()
                    proof, reason, counters = certify_pair(source, ego, lead, board.leader)
                    elapsed = perf_counter() - stage
                    stage_times['rich_trace_read_and_guard_s'] += elapsed
                    attempts.append(dict(action=source_name, world=source_world, reason=reason,
                                         guards_s=elapsed, checks=counters))
                    if proof:
                        certificate = (source_name, source_world, source)
                        break
                row['guard_attempts'] = attempts
                if certificate is not None:
                    source_name, source_world, source = certificate
                    stage = perf_counter()
                    _, bit = score_source(source, ego, lead, board.leader, board.route[name])
                    stage_times['scoring_transferred_geometry_s'] += perf_counter() - stage
                    row.update(bit=bit, source='certified', guard_anchor=source_world,
                               guard_anchor_action=source_name,
                               ego_path_changed=any(comparable_pose(a) != comparable_pose(b)
                                                    for a, b in zip(ego, source['egos'])))
                    continue
                if attempts:
                    row['guard_reason'] = 'all_prior_sources_refused'
            audit = TimedAudit() if strategy == 'guarded' and anchor is None else None
            stage = perf_counter()
            if rich:
                source = acquire_anchor(board.scenario, board.initial_manager, board.leader, lead, ego, board.plans[name])
                frames = [list(frame.observation.tracked_objects) for frame in source['history'].data]
                row['audit_events'] = len(source['events'])
                stage_times['rich_trace_build_s_included_in_rollout'] += (
                    source.get('instrumentation', {}).get('extra_hook_reads_s', 0.0))
                prior.append((name, world, source))
            else:
                frames = (backend.run(name, world) if indexed else
                          board.evaluate(name, world, audit=audit, stock=strategy == 'stock'))
            latency = perf_counter() - stage
            row['runtime_s'] = latency
            stage_times['fallback_rollout_s' if 'guard_reason' in row else
                        'audited_rollout_s' if audit is not None or rich else 'regular_rollout_s'] += latency
            stage = perf_counter()
            bit = board.score(name, frames)
            row['scoring_s'] = perf_counter() - stage
            stage_times['scoring_s'] += row['scoring_s']
            row.update(bit=bit, source='queried')
            if audit is not None:
                anchor = (world, lead, audit, bit)
                row['audit_events'] = len(audit)
                row['audit_trace_build_s_included_in_rollout'] = audit.preparation_s
                stage_times['audit_trace_build_s_included_in_rollout'] += audit.preparation_s
            traces[name, world] = frames
    runtime = perf_counter() - t0
    counts = Counter(row['source'] for row in records.values())
    counts['guard_refusals'] = sum('guard_reason' in row and row['source'] == 'queried' for row in records.values())
    counts['cross_ego_certified'] = sum(row.get('ego_path_changed', False) for row in records.values())
    return dict(wall_s=runtime, counts=dict(counts), parts_s=dict(stage_times),
                work=dict(backend.work) if backend else {}, records=records), traces


def check_parity(board, runs, fingerprints):
    reference = runs['stock']['records']
    truth_geometry = fingerprints['stock']
    for method, result in runs.items():
        if method == 'stock':
            continue
        for key, row in result['records'].items():
            assert row['bit'] == reference[key]['bit'], (method, key, row, reference[key])
            if row['source'] == 'queried':
                assert fingerprints[method][key] == truth_geometry[key], ('native exact geometry mismatch', method, key)
            if row['source'] == 'certified':
                anchor_key = row.get('guard_anchor_action', key[0]), row['guard_anchor']
                comparable = [{k: v for k, v in frame.items() if k != board.leader} for frame in truth_geometry[key]]
                anchor = [{k: v for k, v in frame.items() if k != board.leader} for frame in truth_geometry[anchor_key]]
                assert comparable == anchor, ('native proof failed', key, anchor_key)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--token', required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--seconds', type=float, default=6)
    cli.add_argument('--worlds', nargs='+', default=[r[0] for r in WORLDS])
    cli.add_argument('--actions', nargs='+', default=['keep', 'accelerate', 'nuplan_log_future'])
    cli.add_argument('--submitted', type=Path)
    cli.add_argument('--methods', nargs='+', choices=['stock', 'geometry', 'indexed', 'memo', 'guarded', 'within', 'across'],
                     default=['stock', 'geometry', 'indexed', 'memo', 'guarded'])
    cli.add_argument('--repeat', type=int, default=2)
    args = cli.parse_args()
    record, = (row for row in json.loads(args.manifest.read_text())['scenarios'] if row['token'] == args.token)
    if 'stock' not in args.methods or len(args.methods) != len(set(args.methods)):
        cli.error('Distinct methods including stock are required for native parity')
    submitted = None
    if args.submitted:
        row, = (record for record in map(json.loads, args.submitted.read_text().splitlines()) if record['token'] == args.token)
        submitted = row['actions']
    order = args.methods
    rounds = []
    for index in range(args.repeat):
        if index % 2:
            order.reverse()
        board = Board(record, args.seconds, args.actions, args.worlds, submitted)
        runs, row_hashes = {}, {}
        for method in order:
            outcome, traces = run_strategy(board, method)
            row_hashes[method] = {key: [actor_geometry(frame) for frame in trajectory] for key, trajectory in traces.items()}
            runs[method] = outcome
        check_parity(board, runs, row_hashes)
        for method, data in runs.items():
            rows = data['records']
            data['records'] = [dict(action=k[0], world=k[1], **row) for k, row in rows.items()]
            print(f"round={index} {method} {data['wall_s']:.3f}s {data['counts']}", flush=True)
        rounds.append(dict(round=index, order=list(order), init_s=board.init_s,
                           lead_scripts_s_included_in_init=board.lead_scripts_s,
                           tracking_s=board.tracking_s, route_s=board.route_s, methods=runs))
    write_atomic(args.output, dict(scenario=record, trials=rounds, full_geometry_parity=True,
                                  controls=list(board.plans), worlds=args.worlds, expected_seconds=args.seconds))


if __name__ == '__main__':
    main()
