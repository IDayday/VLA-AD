"""Generate native HUGSIM ten-slot menus and separately bind fresh native targets."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import traceback
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT.parent / "1201-submission-study"
PILOT = ROOT.parent / "1130-idea-pilot"
INPUT = ROOT / "inputs/fresh-menus"
OUTPUT = ROOT / "results/fresh-menus"
TMP = ROOT / "tmp/fresh-menus"
ROSTER = INPUT / "roster.json"
RAW = PILOT / "inputs/world-motion"
ORIGINAL = STUDY / "inputs/hug"
LOCK = ROOT / "inputs/learning/PREDICTIONS_LOCK.json"
COUNTS = {"train": 55, "test": 67}
QWEN_SLOTS = [f"{head}_{mode}_{i}" for mode in ("greedy", "sampled") for head in ("rl", "il") for i in range(2)]
SLOTS = [*QWEN_SLOTS, "alpa15_0", "alpa15_1"]
META = ("id", "group", "recording", "corpus", "split")
sys.path[:0] = [str(STUDY / "src"), str(PILOT / "src")]

from hug_board import SALT, WORLDS, displacements
from study_common import arrays, digest, load, save, stable_hash


def check(yes, why):
    if not yes:
        raise ValueError(why)


def encoded(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def freeze():
    source = RAW / "manifest.json"
    parent = ORIGINAL / "roster.json"
    classes_path = ORIGINAL / "recording-classes.json"
    originals = load(parent)["rows"]
    classes = load(classes_path)
    check(classes["roster_sha256"] == digest(parent), "Old group/recording binding changed")
    grouped = {v["group"]: v["recording"] for v in classes["rows"].values()}
    check(len(grouped) == len(originals) == 73, "Expected one old anchor per reconstruction")
    seen = {classes["rows"][r["id"]]["recording"] for r in originals if r["split"] == "development"}
    original_ids = {r["id"] for r in originals}
    old_training = sorted(r["id"] for r in originals if classes["rows"][r["id"]]["recording"] in seen)
    old_reference = sorted(original_ids - set(old_training))
    anchor_rows = load(source)["cases"]
    check(len(anchor_rows) == len({r["id"] for r in anchor_rows}) == 195 and len(old_training) == 35
          and len(old_reference) == 38 and len(seen) == 13, "Unexpected archived source population")
    rows = []
    for case in anchor_rows:
        ident = case["id"]
        if ident in original_ids:
            continue
        group = case["group"]
        recording = grouped[group]
        split = "train" if recording in seen else "test"
        factual = ("slow", "fast")[int(stable_hash(SALT, "factual", ident)[:6], 16) % 2]
        render_path = RAW / "rendered" / ident / "RENDER.json"
        render = load(render_path)
        check(render["case_id"] == ident and render["pair_id"] == case["pair_id"] and render["current_rgb_exact"]
              and render["all_historical_physical_contacts_excluded"], f"Original rendered history rejected for {ident}")
        seed = {kind + "_seeds": [int(encoded(["cross-hug-1201-v1", ident, kind, i])[:8], 16)
                                  for i in (0, 1)] for kind in ("text", "action")}
        rows.append({"id": ident, "group": group, "dataset": group.split("/")[0], "corpus": group.split("/")[0],
                     "recording": recording, "split": split, "factual_history": factual,
                     "initial_speed": case["speed_m_s"][factual], "input_sha256": encoded(case),
                     "render_sha256": digest(render_path), "frames_sha256": render["frames_sha256"],
                     "action_seeds": [[int(stable_hash(SALT, ident, mode, i)[:8], 16) % 2147483647
                                       for i in (0, 1)] for mode in ("greedy", "sampled")],
                     "text_seed": int(stable_hash(SALT, "text", ident)[:8], 16) % 2147483647,
                     "alpa_seeds": seed,
                     "previous_supplement": (PILOT / "inputs/world-motion-alpa15/supplement" / ident / "RENDER.json").is_file()})
    rows.sort(key=lambda row: stable_hash(SALT, "order", row["id"]))
    recording_counts = {split: len({r["recording"] for r in rows if r["split"] == split}) for split in COUNTS}
    check(Counter(r["split"] for r in rows) == COUNTS and len(set(grouped.values()) - seen) == 36 and
          recording_counts == {"train": 12, "test": 33}, "Fresh recording split differs")
    save(ROSTER, {"schema_version": 1, "source_sha256": digest(source), "old_roster_sha256": digest(parent),
                  "recording_binding_sha256": digest(classes_path), "training_recordings": sorted(seen),
                  "test_recordings_in_parent": sorted(set(grouped.values()) - seen),
                  "fresh_recording_counts": recording_counts,
                  "old_train_ids": old_training, "old_reference_ids": old_reference,
                  "world_names": list(WORLDS), "slot_names": SLOTS, "rows": rows}, immutable=True)
    print("frozen", len(rows), dict(Counter(r["split"] for r in rows)), digest(ROSTER), flush=True)


def entry(row):
    return {**row, **row["alpa_seeds"]}


def supplement(row):
    if row["previous_supplement"]:
        return PILOT / "inputs/world-motion-alpa15/supplement"
    return INPUT / "supplement"


def setup_engine(rank):
    import qwen_hugsim as core
    import world_view_render as renderer
    with patch.object(core, "RUNTIME", TMP / "runtime"), patch.object(renderer, "PILOT", ROOT):
        renderer.configure(core, rank, "fresh-menus/engine")
    return core


def render_rows(rows, source, rank):
    from alpa15_motion_inputs import inspect_source
    import alpa15_motion_render as render
    from world_motion_inputs import normalize
    core = None
    for row in rows:
        ident = row["id"]
        parent = supplement(row)
        final = parent / ident
        receipt_path = final / "RENDER.json"
        if receipt_path.is_file():
            receipt = load(receipt_path)
            check(receipt["input_sha256"] == row["input_sha256"] and receipt["focal_replay_exact"] and
                  receipt["source_receipt_sha256"] == row["render_sha256"] and
                  receipt["frames_sha256"] == digest(final / "frames.zip"), f"Old native supplement differs: {ident}")
            continue
        check(not row["previous_supplement"], f"Read-only supplement unexpectedly absent: {ident}")
        if core is None:
            core = setup_engine(rank)
        real = inspect_source(source[ident])
        check(real["state"] == "source_ready", f"Saved original history unavailable: {ident}")
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent, prefix=".render-") as folder:
            output = Path(folder) / "verified"
            output.mkdir()
            with patch.object(render, "PILOT", TMP / "engine"), patch.object(render, "PANEL", ROSTER):
                value = render.render_one(core, entry(row), normalize(source[ident]), real, output)
            save(output / "RENDER.json", value)
            output.rename(final)
        print("rendered", ident, round(value["setup_seconds"] + value["render_seconds"], 2), flush=True)


def qwen_rows(rows):
    import hug_candidates as qwen
    with patch.object(qwen, "DIRECTORY", INPUT), patch.object(qwen, "BOARD", ROSTER):
        qwen.generate(rows)


def alpa_rows(rows, source):
    import numpy as np
    import torch
    import alpa15_motion_infer as driver
    import alpa15_motion_inputs as bridge
    model = None
    identity = None
    for row in rows:
        start = monotonic()
        ident = row["id"]
        output = INPUT / "alpa-candidates" / (ident + ".json")
        render = supplement(row) / ident / "RENDER.json"
        binding = {"manifest_sha256": digest(ROSTER), "supplement_sha256": digest(render),
                   "inference_code_sha256": digest(Path(driver.__file__)), "factual_history": row["factual_history"]}
        if output.is_file():
            old = load(output)
            check(old["binding"] == binding and old["id"] == ident and len(old["actions"]) == 2,
                  f"Alpamayo output does not match frozen input: {ident}")
            continue
        case = source[ident]
        with patch.object(bridge, "SUPPLEMENT", supplement(row)):
            mapped, proof = bridge.load_case(entry(row), case)
        factual = row["factual_history"]
        requests = [driver.build_native_input(case, mapped[factual], proof, seed, factual)
                    for seed in row["alpa_seeds"]["text_seeds"]]
        expected = ("Turn right", "Turn left", "Continue straight")[int(case["ego_states_prefix"][-1]["command"])]
        check(all(r.navigation.instruction_text == expected for r in requests), f"Native nav cues differ: {ident}")
        if model is None:
            check(torch.cuda.device_count() == 1, "Alpamayo uses one assigned accelerator per process")
            model = driver.native.load_model("1.5")
            identity = driver.identity()
        actions = []
        for request, seed in zip(requests, row["alpa_seeds"]["action_seeds"], strict=True):
            result = driver.task_inputs(model, request, seed)
            check(np.array_equal(result["native_relative_times_us"], np.arange(1, 65) * 100000)
                  and result["expert_noise"]["seed"] == seed, "Native Alpamayo grid or draw changed")
            actions.append(result)
        save(output, {"binding": binding, "id": ident, "actions": actions, "observation_proof": proof,
                      "driver": identity, "seconds": monotonic() - start}, immutable=True)
        print("alpamayo", ident, round(monotonic() - start, 2), flush=True)


def pack_rows(rows, source):
    import numpy as np
    import hug_candidates
    from hug_truth import route_public
    from native_il_action_menu import localize
    from world_motion_inputs import normalize
    from world_pair_physics import controls_for_native, rollout_ego
    for row in rows:
        ident = row["id"]
        split = row["split"]
        qpath = INPUT / "candidates" / (ident + ".json")
        apath = INPUT / "alpa-candidates" / (ident + ".json")
        public = OUTPUT / "public" / split / (ident + ".json")
        physical = INPUT / "private/physical" / (ident + ".json")
        control_path = INPUT / "private/controls" / (ident + ".npz")
        seal = control_path.with_suffix(".json")
        qp, ap = load(qpath), load(apath)
        binding = {"source_input_sha256": row["input_sha256"], "factual_history": row["factual_history"],
                   "qwen_sha256": digest(qpath), "alpamayo_sha256": digest(apath),
                   "original_render_sha256": row["render_sha256"], "original_frames_sha256": row["frames_sha256"],
                   "added_render_sha256": ap["binding"]["supplement_sha256"]}
        if public.is_file():
            old = load(public)
            locked = load(seal)
            check(old["source"] == binding and locked["public_sha256"] == digest(public) and
                  locked["controls_sha256"] == digest(control_path) and locked["physical_sha256"] == digest(physical),
                  f"Public menu or raw inputs changed: {ident}")
            continue
        check(qp["id"] == ap["id"] == ident and qp["roster_sha256"] == ap["binding"]["manifest_sha256"] == digest(ROSTER)
              and qp["factual_history"] == ap["binding"]["factual_history"] == row["factual_history"]
              and qp["inference_code_sha256"] == digest(Path(hug_candidates.__file__))
              and qp["frames_sha256"] == row["frames_sha256"]
              and [a["name"] for a in qp["actions"]] == QWEN_SLOTS, f"Source candidate or history changed: {ident}")
        case = normalize(source[ident])
        check(case["id"] == ident and case["clear"]["reconstruction"] == case["traffic"]["reconstruction"],
              f"Physical scenario changed: {ident}")
        save(physical, case, immutable=True)
        current = case["ego_states_prefix"][-1]
        box = current["ego_box"]
        origin = np.asarray([*box[:2], box[6], current["ego_velo"], case["steering"]])
        native = [a["native"] for a in qp["actions"]]
        native.extend(a["native_trajectory_forward_left_yaw"][:50] for a in ap["actions"])
        native = np.asarray(native, dtype=np.float32)
        check(native.shape == (10, 50, 3) and np.isfinite(native).all(), f"Invalid ten-slot native proposals: {ident}")
        controls = np.stack([controls_for_native(p, origin, 4.) for p in native])
        tracks = np.stack([rollout_ego(origin, u) for u in controls])
        paths = np.stack([localize(track, origin) for track in tracks])
        disp = displacements(row["initial_speed"])
        _, eligible, _ = route_public(case, tracks)
        check(controls.shape == (10, 16, 2) and paths.shape == (10, 17, 3) and disp.shape == (6, 17) and
              np.isfinite(controls).all() and np.isfinite(paths).all() and len(eligible) == 10,
              f"Invalid occupied paths, controls or route gates: {ident}")
        aliases = [next(j for j in range(i + 1) if np.array_equal(controls[i], controls[j])) for i in range(10)]
        canonical = sorted(set(aliases))
        check(all(np.array_equal(paths[i], paths[a]) and eligible[i] == eligible[a] for i, a in enumerate(aliases)),
              "Exactly equal controls produced different paths or route eligibility")
        value = {**{k: row[k] for k in META}, "schema_version": 1, "slot_names": SLOTS, "world_names": list(WORLDS),
                 "dt_s": .25, "local_paths": paths.tolist(), "displacement": disp.tolist(),
                 "eligible": [bool(e) for e in eligible], "aliases": aliases, "canonical_slots": canonical,
                 "source": binding}
        arrays(control_path, controls=controls, world_tracks=tracks)
        temporary_public = control_path.with_suffix(".public.json")
        save(temporary_public, value)
        save(seal, {"public_sha256": digest(temporary_public), "controls_sha256": digest(control_path),
                    "physical_sha256": digest(physical)}, immutable=True)
        save(public, value, immutable=True)
        temporary_public.unlink()
        check(load(seal)["public_sha256"] == digest(public), "Public serialization drift")
        print("public", ident, "unique", len(canonical), flush=True)


def gate():
    public = OUTPUT / "public/test/ACCEPTED.json"
    check(LOCK.is_file() and public.is_file(), "Test targets remain sealed until the accepted prediction lock exists")
    lock = load(LOCK)
    p = load(public)
    check(lock["status"] == "accepted" and lock["fresh_test_public_sha256"] == digest(public) and
          p["status"] == "accepted" and p["n"] == 67 and set(p["rows_sha256"]) ==
          {r["id"] for r in load(ROSTER)["rows"] if r["split"] == "test"},
          "Test prediction lock does not bind the complete frozen public test cohort")
    path = Path(lock["fresh_test_prediction_file"])
    file = (ROOT / path).resolve()
    parents = {ROOT / "inputs/learning", ROOT / "results/learning"}
    check(not path.is_absolute() and any(parent in file.parents for parent in parents) and
          file.is_file() and lock["fresh_test_prediction_sha256"] == digest(file),
          "Test lock does not bind an immutable prediction file under the learning directories")
    return {"prediction_lock_sha256": digest(LOCK), "test_public_acceptance_sha256": digest(public),
            "test_prediction_sha256": digest(file)}


def score_rows(rows, rank):
    if not rows:
        return
    gate_binding = gate() if rows[0]["split"] == "test" else None
    import numpy as np
    from hug_truth import NativeOracle, full_geometry, route_public, world_tracks
    from hug_runner import check_mode
    core = setup_engine(rank)
    for row in rows:
        tick = monotonic()
        ident, split = row["id"], row["split"]
        base = INPUT / "private/controls" / (ident + ".npz")
        physical = INPUT / "private/physical" / (ident + ".json")
        public_path = OUTPUT / "public" / split / (ident + ".json")
        final = OUTPUT / "truth" / split / (ident + ".json")
        p = load(public_path)
        sealed = load(base.with_suffix(".json"))
        check(sealed == {"controls_sha256": digest(base), "physical_sha256": digest(physical),
                        "public_sha256": digest(public_path)}, f"Private/public hashes differ: {ident}")
        if gate_binding:
            check(gate() == gate_binding and load(OUTPUT / "public/test/ACCEPTED.json")["rows_sha256"][ident]
                  == sealed["public_sha256"], "Locked test prediction/public row changed")
        binding = {**sealed, "gate": gate_binding}
        if final.is_file():
            old = load(final)
            check(old["source"] == binding and old["all_equal"] and old["native_calls"] == 60,
                  f"Existing native outcome failed to validate: {ident}")
            continue
        case = load(physical)
        with np.load(base, allow_pickle=False) as z:
            controls, ego = z["controls"], z["world_tracks"]
        # The target layer is reached only after the test gate. Published rows
        # never contain these privately restored foreground or background boxes.
        actors = world_tracks(case, np.asarray(p["displacement"]))
        spec, eligible, _ = route_public(case, ego)
        check(list(map(bool, eligible)) == p["eligible"], "Route gate changed between public and target passes")
        white = full_geometry(spec, ego, actors)
        oracle = NativeOracle(core, case, controls, ego, actors, TMP / "oracle" / ident)
        try:
            parity = check_mode(oracle)
            events = [[oracle.run(w, a) for a in range(10)] for w in range(6)]
        finally:
            oracle.close()
        bits = [[attempt["bit"] for attempt in world] for world in events]
        agreement = bool(np.array_equal(white["labels"], bits))
        check(all(world[a] == world[alias] for world in bits for a, alias in enumerate(p["aliases"])),
              f"True duplicate controls differ in native truth: {ident}")
        value = {**{k: row[k] for k in META}, "schema_version": 1, "slot_names": SLOTS, "world_names": list(WORLDS),
                 "failure_grid": bits, "native_calls": 60, "native_events": events, "parity_calls": len(parity),
                 "parity_events": parity, "whitebox_failure_grid": white["labels"], "all_equal": agreement,
                 "public_sha256": sealed["public_sha256"], "source": binding,
                 "native_engine": {"step_sha256": oracle.step_sha256, "step_filename": oracle.step_source.name,
                                   "geometry_code_sha256": digest(STUDY / "src/hug_geometry.py"),
                                   "oracle_code_sha256": digest(STUDY / "src/hug_truth.py")},
                 "timing_s": {"native_setup": oracle.setup_seconds,
                              "native_rollouts": sum(e["elapsed_s"] for world in events for e in world),
                              "parity_rollouts": sum(e["elapsed_s"] for e in parity),
                              "whitebox_static_index": white["cold_checkpoint_index_seconds"],
                              "whitebox_after_index": white["all_cells_after_index_seconds"],
                              "total": monotonic() - tick}}
        save(final, value, immutable=True)
        check(agreement, f"Independent full geometry and native outcomes disagree: {ident}")
        print("truth", ident, "60+4 actual", round(value["timing_s"]["total"], 2), flush=True)


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "render", "qwen", "alpa", "pack", "score"))
    cli.add_argument("--split", choices=COUNTS)
    cli.add_argument("--rank", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--id")
    args = cli.parse_args()
    stage = args.stage
    if stage == "freeze":
        freeze()
        return
    check(args.split is not None and 0 <= args.rank < args.shards, "Invalid stage partition")
    if stage == "score" and args.split == "test":
        gate()
    manifest = load(ROSTER)
    rows = [r for r in manifest["rows"] if r["split"] == args.split and (args.id is None or args.id == r["id"])]
    check(rows, "No rows match the requested frozen split and ID")
    if args.id is None:
        rows = rows[args.rank::args.shards]
    source_path = RAW / "manifest.json"
    check(manifest["source_sha256"] == digest(source_path), "Source cohort changed")
    source = {r["id"]: r for r in load(source_path)["cases"]}
    job = {"qwen": lambda batch: qwen_rows(batch), "render": lambda batch: render_rows(batch, source, args.rank),
           "alpa": lambda batch: alpa_rows(batch, source), "pack": lambda batch: pack_rows(batch, source),
           "score": lambda batch: score_rows(batch, args.rank)}
    try:
        job[stage](rows)
    except Exception:
        # Preserve a failed frozen shard and its complete roster membership.
        issue = ROOT / "logs/fresh-menus/failures" / f"{args.split}-{stage}-{args.rank:02}.json"
        save(issue, {"ids": [r["id"] for r in rows], "error": traceback.format_exc()})
        raise


if __name__ == "__main__":
    run()
