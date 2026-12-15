"""Certify collision over an unexecuted SMART refresh using all native motion tokens."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import rollout as base
from official import ROOT, load_model

import numpy as np
import torch
from engine_nuplan import Window, references, replay_ego, rollout, tracking_controller, vector_contacts, write_atomic
from nuplan.common.actor_state.oriented_box import in_collision


EPS = 1e-6
TICKS = 5
ACTOR_CODE = {0: "veh", 1: "ped", 2: "cyc"}


@dataclass(frozen=True)
class ActorInput:
    slot: int | None
    template: str | None
    anchor: torch.Tensor | None
    heading: torch.Tensor | None
    current: tuple
    active: tuple


def native_templates(decoder):
    result = {}
    for key in ACTOR_CODE.values():
        early = torch.from_numpy(decoder.trajectory_token_all[key]).float()[:, :TICKS]
        final = torch.from_numpy(decoder.trajectory_token[key]).float()[:, None]
        result[key] = torch.cat((early, final), dim=1)
        if result[key].shape != (2048, 6, 4, 2):
            raise ValueError(f"Unexpected motion codebook shape {key}")
    return result


def ego_box(state):
    box = state.car_footprint
    return [box.center.x, box.center.y, box.center.heading, box.length, box.width]


def actor_input(network, data, agents, ticks):
    ordered = data["agent"]["id"][0]
    ids = [r[0] if isinstance(r, list) else str(r) for r in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("SMART tokenizer emitted duplicate actor IDs")
    positions = {token: i for i, token in enumerate(ids)}
    node = data["agent"]
    offset = (network.num_historical_steps - 1) // network.encoder.agent_encoder.shift - 1
    rows = {}
    for token, obs in agents.items():
        b = obs.box
        current = (b.center.x, b.center.y, b.center.heading, b.length, b.width)
        slot = positions.get(token)
        if slot is None:
            rows[token] = ActorInput(None, None, None, None, current, (False,) * ticks)
            continue
        mask = node.get("predict_mask")
        active = (True,) * ticks if mask is None else tuple(mask[slot, :ticks].bool().tolist())
        if len(active) != ticks:
            raise ValueError("Truncated actor prediction mask")
        kind = ACTOR_CODE.get(int(node["type"][slot]))
        if kind is None and any(active):
            raise ValueError(f"No official SMART motion token family for {token}")
        rows[token] = ActorInput(slot, kind, node["token_pos"][slot, offset].clone(),
                                 node["token_heading"][slot, offset].clone(), current, active)
    return rows


def decode_library(tokens, actor, ticks):
    initial = np.asarray(actor.current[:3], dtype=float)
    if not any(actor.active):
        return np.broadcast_to(initial, (1, ticks, 3)).copy(), None
    lib = tokens[actor.template].to(actor.anchor.device)
    c, s = actor.heading.cos(), actor.heading.sin()
    rotation = torch.stack((torch.stack((c, s)), torch.stack((-s, c))))
    # Match the original bosch/SMART float32 bmm and absolute addition before
    # averaging corners. This preserves the rounding of map-frame coordinates.
    # SMART's decoder passes an allocated rotation matrix per batch item.
    # The PPU bmm at Torch 2.8 / HGGC 13 corrupts stride-zero batches.
    rotations = rotation.repeat(lib.shape[0] * lib.shape[1], 1, 1)
    boxes = torch.bmm(lib.reshape(-1, 4, 2), rotations)
    boxes = boxes.reshape(lib.shape) + actor.anchor
    centers = boxes[:, 1:, ...].clone().mean(dim=2)
    direction = boxes[:, 1:, 0, :] - boxes[:, 1:, 3, :]
    angles = torch.atan2(direction[..., 1], direction[..., 0])
    unmasked = torch.cat((centers, angles[..., None]), dim=-1).cpu().numpy()
    if not np.isfinite(unmasked).all():
        raise ValueError("Nonfinite native codebook decode")
    realized = np.empty((len(unmasked), ticks, 3), dtype=float)
    latest = np.broadcast_to(initial, (len(unmasked), 3))
    for tick, is_used in enumerate(actor.active):
        if is_used:
            latest = unmasked[:, tick, :]
        realized[:, tick] = latest
    return realized, unmasked


def aabb_disjoint(pred, dimensions, ego):
    def extent(yaw, shape):
        c, s = np.abs(np.cos(yaw)), np.abs(np.sin(yaw))
        l, w = np.moveaxis(shape / 2, -1, 0)
        return np.stack((c * l + s * w, s * l + c * w), axis=-1)

    ext = extent(pred[..., 2], dimensions)
    left = (pred[..., :2] - ext).min(axis=0)
    right = (pred[..., :2] + ext).max(axis=0)
    ego_ext = extent(ego[..., 2], ego[..., 3:])
    ego_left, ego_right = ego[:, :2] - ego_ext, ego[:, :2] + ego_ext
    return ((left > ego_right + EPS) | (right < ego_left - EPS)).any(axis=-1).all()


def reach_margins(pred, dimensions, ego):
    dx, dy = np.moveaxis(pred[..., :2] - ego[:, :2], -1, 0)
    ch, sh = np.cos(ego[:, 2]), np.sin(ego[:, 2])
    ca, sa = np.cos(pred[..., 2]), np.sin(pred[..., 2])
    c, s = np.abs(np.cos(pred[..., 2] - ego[:, 2])), np.abs(np.sin(pred[..., 2] - ego[:, 2]))
    al, aw = dimensions / 2
    el, ew = ego[:, 3] / 2, ego[:, 4] / 2
    return np.maximum.reduce((
        np.abs(dx*ch + dy*sh) - el - al*c - aw*s,
        np.abs(-dx*sh + dy*ch) - ew - al*s - aw*c,
        np.abs(dx*ca + dy*sa) - al - el*c - ew*s,
        np.abs(-dx*sa + dy*ca) - aw - el*s - ew*c,
    ))


def simple_radius(tokens, actor, ego):
    dims = np.asarray(actor.current[3:5])
    size = np.hypot(*dims) / 2 + np.hypot(ego[:, 3], ego[:, 4]) / 2
    origins = np.tile(np.asarray(actor.current[:2]), (len(ego), 1))
    radii = np.zeros(len(ego))
    if any(actor.active):
        lib = tokens[actor.template]
        # Max norm of any point is also a valid bound on the mean of four corners.
        # Allow a conservative float32 rotation, addition and accumulation error.
        local_rad = torch.linalg.vector_norm(lib[:, 1:], dim=-1).amax((0, 2)).numpy()
        anchor = actor.anchor.cpu().numpy().astype(float)
        error = 8 * np.finfo(np.float32).eps * (np.linalg.norm(anchor) + float(local_rad.max()) + 1)
        previous = None
        for tick, is_used in enumerate(actor.active):
            if is_used:
                previous = tick
            if previous is not None:
                origins[tick] = anchor
                radii[tick] = local_rad[previous] + error
    return (np.linalg.norm(origins - ego[:, :2], axis=1) > radii + size + EPS).all()


def classify(tokens, actors, ego):
    """Infer only collision/no-collision, with None for overapproximation overlap."""
    slices = {}
    start = perf_counter()
    radius_safe = {k: bool(simple_radius(tokens, actor, ego)) for k, actor in actors.items()}
    radial_s = perf_counter() - start
    for key, actor in actors.items():
        secs = perf_counter()
        preds, unm = decode_library(tokens, actor, len(ego))
        aabb_safe = aabb_disjoint(preds, np.asarray(actor.current[3:5]), ego)
        rectangle_s = perf_counter() - secs
        secs = perf_counter()
        m = reach_margins(preds, np.asarray(actor.current[3:5]), ego)
        sat_s = perf_counter() - secs
        all_pass = bool((m > EPS).all())
        all_contact = bool((m < -EPS).any(axis=1).all())
        if (radius_safe[key] or aabb_safe) and not all_pass:
            raise ValueError(f"Invalid outer geometric certificate for {key}")
        slices[key] = {"radius_safe": radius_safe[key], "aabb_safe": bool(aabb_safe),
                       "all_tokens_pass": all_pass, "all_tokens_contact": all_contact,
                       "possible_contact_tokens": int((m <= EPS).any(1).sum()),
                       "possible_clear_tokens": int((m >= -EPS).all(1).sum()),
                       "realized_states": preds, "raw_outputs": unm,
                       "rectangle_s": rectangle_s, "sat_s": sat_s}
    return slices, radial_s


def visibility_check(actors, slices, result):
    selected = result["next_token_idx"][:, 0].detach().cpu().numpy()
    actual_xy = result["pred_traj"][:, :TICKS].detach().cpu().numpy()
    actual_yaw = result["pred_head"][:, :TICKS].detach().cpu().numpy()
    maximum = 0.
    expected = {}
    for key, actor in actors.items():
        unmasked = slices[key]["raw_outputs"]
        if unmasked is None:
            idx = 0
        else:
            idx = int(selected[actor.slot])
            raw = np.column_stack((actual_xy[actor.slot], actual_yaw[actor.slot]))
            maximum = max(maximum, float(np.max(np.abs(unmasked[idx] - raw))))
            if not np.array_equal(unmasked[idx], raw):
                raise ValueError(f"Official sampled token output differs from codebook endpoint for {key}")
        expected[key] = slices[key]["realized_states"][idx]
    return maximum, expected


def verdict(slices):
    if any(row["all_tokens_contact"] for row in slices.values()):
        return True
    if all(row["all_tokens_pass"] for row in slices.values()):
        return False
    return None


class TerminalStudy(base.AuditSMART):
    def __init__(self, model, scenario, token, draw, ego_trace, validate_dir):
        super().__init__(model, scenario, token, draw, one_token=True, skip_cached_features=True)
        self.fixed_ego = ego_trace
        self.directory = validate_dir
        self.proofs = []
        self.prefix_hit = False
        self.prefix_started_at = None
        self.library = native_templates(model.smart.encoder.agent_encoder)

    def update_observation(self, iteration, next_iteration, history):
        if not self.prefix_hit:
            ego, others = history.current_state
            assert np.array_equal(ego_box(ego), self.fixed_ego[iteration.index]), "Ego execution differs from fixed replay"
            self.prefix_hit = any(in_collision(ego.car_footprint, actor.box) for actor in others.tracked_objects)
            if self.prefix_hit:
                self.prefix_started_at = iteration.index
        return super().update_observation(iteration, next_iteration, history)

    def _run_smart_inference(self, features):
        previous = base.run_audited_forward

        def intercept(network, data, infer, short, audit):
            tick = self._frame_ctr
            ego = self.fixed_ego[tick:tick + TICKS]
            actor_rows = actor_input(network, data, self._agents, len(ego))
            start = perf_counter()
            joined, radial_s = classify(self.library, actor_rows, ego)
            wall = perf_counter() - start
            compact = {k: {f: v for f, v in val.items() if f not in ("realized_states", "raw_outputs")}
                       for k, val in joined.items()}
            row = {"refresh_tick": tick, "terminal": tick + TICKS >= len(self.fixed_ego),
                   "predicted_frame_count": len(ego), "actors": compact, "actual_selected_token_read": False,
                   "early_stop_from_prior_contact": self.prefix_hit,
                   "early_stop_first_tick": self.prefix_started_at,
                   "radius_contact_bit": False if all(a["radius_safe"] for a in compact.values()) else None,
                   "aabb_contact_bit": False if all(a["aabb_safe"] for a in compact.values()) else None,
                   "full_token_contact_bit": verdict(compact), "complete_proof_s": wall, "circle_s": radial_s,
                   "aabb_s": sum(a["rectangle_s"] for a in compact.values()),
                   "exact_sat_only_s": sum(a["sat_s"] for a in compact.values()),
                   "pre_model_input_sha": base.digest(base.record_native_input(network, data))}
            write_atomic(self.directory / f"before-{tick:02}.json", row)
            start = perf_counter()
            out = previous(network, data, infer, short, audit)
            network_s = perf_counter() - start
            diff, expected = visibility_check(actor_rows, joined, out)
            self.proofs.append((row, expected, diff, network_s))
            return out

        with patch.object(base, "run_audited_forward", intercept):
            return super()._run_smart_inference(features)


def run_arm(model, record, window, action, source_arm, output, draw):
    output.mkdir(parents=True, exist_ok=True)
    expected_ego = np.asarray([ego_box(r) for r in replay_ego(window, action)])
    observer = TerminalStudy(model, window, record["token"], draw, expected_ego, output)
    trial = rollout(window, tracking_controller(window), observer, action)
    final = base.traced_geometry(trial)
    if base.digest(final) != source_arm["history_sha256"]:
        raise ValueError(f"Study replay changed the established native geometry {record['token']}")
    contacts = vector_contacts([s.ego_state for s in trial.data],
                               [s.observation.tracked_objects for s in trial.data], record["leader"], exact_devkit=True)
    checks = []
    for row, expected, diff, network_s in observer.proofs:
        tick = row["refresh_tick"]
        stop = tick + row["predicted_frame_count"]
        actual_contact = any(tick <= i < stop for entries in contacts.values() for i, _ in entries)
        for j, frame in enumerate(final[tick:stop]):
            if frame["actors"].keys() != expected.keys():
                raise ValueError("Modeled actor set differs from the complete box support")
            for key, state in frame["actors"].items():
                if not np.array_equal(state[:3], expected[key][j]):
                    raise ValueError(f"Mask and native actor box update mismatch at {record['token']}/{tick}/{key}")
        for method in ("radius_contact_bit", "aabb_contact_bit", "full_token_contact_bit"):
            if row[method] is not None and row[method] != actual_contact:
                raise ValueError(f"False certified contact outcome {record['token']}/{tick}/{method}")
        checks.append({**row, "network_one_token_s": network_s, "actual_block_contact_bit": actual_contact,
                       "sampled_outputs_equal_codebook": True, "realized_geometry_equal_codebook": True,
                       "max_selected_abs_difference": diff})
    return checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", type=Path, required=True)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--actions", nargs="+", default=["0", "3"])
    cli.add_argument("--limit", type=int, default=2)
    args = cli.parse_args()
    if (ROOT / "results/smart") not in args.output.resolve().parents:
        cli.error("Output must stay within results/smart")
    bound = json.loads((args.baseline / "binding.json").read_bytes())
    cases = json.loads(args.cases.read_bytes())["scenarios"][:args.limit]
    model, binding = load_model(traffic_wrapper=True)
    payload = []
    for case in cases:
        token = case["token"]
        original_path = args.baseline / f"{token}.json"
        original = json.loads(original_path.read_bytes())
        requested = args.native / f"{token}.json"
        predictions = json.loads(requested.read_bytes())
        if sha256(requested.read_bytes()).hexdigest() != original["native_prediction_sha256"]:
            raise ValueError(f"Different original proposals for {token}")
        scenario = Window(case, bound["seconds"])
        paths = references(scenario, bound["seconds"], [], submitted=[
            row for row in predictions["actions"] if str(row["candidate_index"]) in args.actions])
        for slot in args.actions:
            results = run_arm(model, case, scenario, paths[slot], original["arms"][slot],
                              args.output / token / slot, bound["seed"])
            entry = {"token": token, "recording": case["recording"], "action_slot": slot, "blocks": results}
            write_atomic(args.output / token / f"{slot}.json", entry)
            payload.append(entry)
            print(f"certified {token}/{slot}: terminal = {results[-1]['full_token_contact_bit']}", flush=True)
    write_atomic(args.output / "ACCEPTED.json", {"model": binding, "source": str(args.baseline),
                "actions": len(payload), "cases": len(cases), "reports": payload})


if __name__ == "__main__":
    main()
