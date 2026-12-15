"""Reproduce the frozen r2 PPU certificate failure on two known fixtures."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import token_bounds as old
import rollout as base
from official import ROOT, load_model
from engine_nuplan import CONTROLS, Window, references, replay_ego, rollout, tracking_controller


FIXTURES = (
    ("1a1a559267eb5df8", "2cbfaa316726553b", "inputs/engine-dev.json", "brake"),
    ("bd52a40e1b8a5b66", "00396c9e0b375f26", "inputs/native/nuplan-camera-smoke-scenarios.json", "3"),
)


def contiguous(tokens, actor, ticks):
    original = torch.bmm

    def bmm(x, y):
        return original(x, y.contiguous())

    with patch.object(torch, "bmm", bmm):
        return old.decode_library(tokens, actor, ticks)


def run(model, output, fixture):
    token, watched, manifest, action = fixture
    case = next(row for row in json.loads((ROOT / manifest).read_bytes())["scenarios"] if row["token"] == token)
    scene = Window(case, .7)
    submitted = None
    if action == "3":
        all_actions = json.loads((ROOT / f"results/native/nuplan-smoke/infer/{token}.json").read_bytes())["actions"]
        submitted = [r for r in all_actions if r["candidate_index"] == 3]
    plan = references(scene, .7, [c for c in CONTROLS if c[0] == action], submitted=submitted)[action]
    ego = np.asarray([old.ego_box(state) for state in replay_ego(scene, plan)])
    output.mkdir(parents=True, exist_ok=True)
    observer = old.TerminalStudy(model, scene, token, 20261201, ego, output)
    saved = {}
    records = []

    def audit(tokens, actors, host_ego):
        table = {}
        for key, actor in actors.items():
            gpu, raw = old.decode_library(tokens, actor, len(host_ego))
            dim = np.asarray(actor.current[3:5])
            m = old.reach_margins(gpu, dim, host_ego)
            circle = bool(old.simple_radius(tokens, actor, host_ego))
            rectangle = bool(old.aabb_disjoint(gpu, dim, host_ego))
            safe = bool((m > old.EPS).all())
            failure = (circle or rectangle) and not safe
            if key == watched or failure:
                step = observer._frame_ctr
                regular, regular_raw = contiguous(tokens, actor, len(host_ego))
                cpu = replace(actor, anchor=actor.anchor.cpu() if actor.anchor is not None else None,
                              heading=actor.heading.cpu() if actor.heading is not None else None)
                reference, reference_raw = old.decode_library(tokens, cpu, len(host_ego))
                name = f"arrays-{step:02}-{key}.npz"
                np.savez_compressed(output / name, old=gpu, contiguous=regular, cpu=reference, ego=host_ego,
                                    old_raw=raw, contiguous_raw=regular_raw, cpu_raw=reference_raw,
                                    anchor=cpu.anchor.numpy() if cpu.anchor is not None else np.zeros(0),
                                    heading=cpu.heading.numpy() if cpu.heading is not None else np.zeros(0),
                                    current=actor.current, active=actor.active)
                entry = {"file": name, "tick": step, "actor": key, "slot": actor.slot, "template": actor.template,
                         "failure": failure, "circle_safe": circle, "aabb_safe": rectangle, "sat_safe": safe,
                         "nonfinite_original": int((~np.isfinite(gpu)).sum()),
                         "nonfinite_dense_rotation": int((~np.isfinite(regular)).sum()),
                         "nonfinite_cpu": int((~np.isfinite(reference)).sum())}
                records.append(entry)
                saved[(step, key)] = (entry, raw, regular_raw, reference_raw)
                print(json.dumps(entry), flush=True)
            table[key] = {"radius_safe": circle, "aabb_safe": rectangle, "all_tokens_pass": safe,
                          "all_tokens_contact": bool((m < -old.EPS).any(axis=1).all()),
                          "rectangle_s": 0., "sat_s": 0.}
        return table, 0.

    def inspect(actors, slices, answer):
        step = observer._frame_ctr
        for (tick, _), (report, *draws) in saved.items():
            if tick != step or report["slot"] is None or draws[0] is None:
                continue
            i = report["slot"]
            selected = int(answer["next_token_idx"][i, 0].item())
            actual = np.column_stack((answer["pred_traj"][i, :5].cpu().numpy(), answer["pred_head"][i, :5].cpu().numpy()))
            report["selected"] = selected
            report["selected_matches_r2_dense_cpu"] = [bool(np.array_equal(x[selected], actual)) for x in draws]
            np.save(output / f"native-{step:02}-{report['actor']}.npy", actual)
        (output / "report.json").write_text(json.dumps(records, indent=2) + "\n")
        return 0., {}

    with patch.object(old, "classify", audit), patch.object(old, "visibility_check", inspect):
        rollout(scene, tracking_controller(scene), observer, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load_model(traffic_wrapper=True)
    base.cpu_neighbor_search_for_accelerator()
    for setting in FIXTURES:
        run(model, args.output / setting[0], setting)
