"""Extend the registered TRAIN cross-menu wide-box study without changing its algorithms."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

from cross_menu_audit import entries, evaluate_one, replay, seal_shards, summarize
from cross_menu_data import BLIND, CELLS, GEOM, MODES, TASK, e_input, layout, lock, own, read, save, sha
from heldout_action import geometry, label_bindings, read_label_cells, slot_arrays, stage, utc


PREFIX = TASK / "runtime/cross-menu-full256"
FINITE = TASK / "runtime/cross-menu-finite2048"
SOURCE = Path(__file__).resolve()
NATIVE = TASK / "results/clean-labels"
BATCHES = 4
SHARDS_PER_BATCH = 4
PUBLISHED_SCOPE = ("The full 2,048-scene finite-center study and 256-scene wide-box prefix "
                   "were previously revealed. This continuation freezes the unchanged solver "
                   "and one-cell E-only interface before new continuous compatibility. "
                   "The project has previously seen these D scores.")
BOUND = (
    SOURCE,
    *(TASK / "src" / f"{module}.py" for module in (
        "cross_menu_solve", "cross_menu_audit", "cross_menu_data", "continuous_ranking_cell_data",
        "adaptive_metric_data", "heldout_action", "heldout_action_eval", "heldout_action_math",
        "features_data", "features_pack")),
)
MISSING = object()


def sources():
    return {str(path.relative_to(TASK)): sha(path) for path in BOUND}


def save_rows(path, records):
    with Path(path).open("xb") as out:
        with gzip.GzipFile(filename="", fileobj=out, mode="wb", compresslevel=4, mtime=0) as stream:
            for row in records:
                stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())


def row_input(deck, index):
    return {k: v[index] for k, v in deck.items()}


def closed_worker(cell):
    evidence = (BLIND / cell / "evidence/evidence.npz").resolve()

    def restrict(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if (path.is_relative_to(NATIVE.resolve()) or path.name.endswith(("-scored.json", "-scored.jsonl.gz"))
                or path in ((PREFIX / "summary.json").resolve(), (FINITE / "summary.json").resolve())):
            raise PermissionError(f"Raw native D labels and scored results are outside the blind worker: {path}")
        if path.is_relative_to(BLIND.resolve()) and path.suffix == ".npz" and path != evidence:
            raise PermissionError(f"An E-only worker can open only {evidence.name} for {cell}")

    sys.addaudithook(restrict)


def root_path(path):
    path = own(path)
    if not path.name.startswith("cross-menu-expand"):
        raise ValueError("Use a separate cross-menu-expand* output")
    return path


def frozen_plan(root):
    p = read(root / "PLAN.json")
    if (p["status"] != "FROZEN_EXPANSION_E_ONLY"
            or p["contract_lock_sha256"] != lock() or p["source_sha256"] != sources()
            or p["geometry_receipt_sha256"] != sha(GEOM / "complete.json")
            or p["old_blind_sha256"] != sha(BLIND / "complete.json")
            or p["prior_D_visibility"] != PUBLISHED_SCOPE):
        raise ValueError("Expansion registration or source code changed after PLAN.json")
    return p


def block_records(order, g, prior):
    blocks = {}
    rest = np.array_split(order[128:], BATCHES * SHARDS_PER_BATCH)
    for i, part in enumerate(rest):
        name = f"new{i:03d}"
        selection = np.flatnonzero(np.isin(g["pair_id"], part))
        blocks[name] = {"batch": i // SHARDS_PER_BATCH, "pairs": part.tolist(),
                        "rows": g["rows"][selection].tolist(), "source": "new"}
    for i, (name, item) in enumerate(sorted(prior.items())):
        blocks[f"prior{i:03d}"] = {**item, "batch": i // 2, "source": "prefix_replay",
                                  "old_shard": name}
    return blocks


def registered_prefix(first, g):
    _, binds, ids = seal_shards(PREFIX, enforce_top=True)
    summary_path = PREFIX / "summary.json"
    summary = read(summary_path)
    prior_seal = sha(PREFIX / "SEALED.json")
    if (summary["status"] != "CROSS_MENU_NATIVE_D_EVALUATION_COMPLETE" or summary["scenes"] != 256
            or summary["finite_only"] or summary["seal_sha256"] != prior_seal
            or summary["continue_wide_box_not_trivial_by_full_D_rule"] is not True
            or set(binds) != {f"shard{i:03d}" for i in range(8)}
            or ids != g["rows"][np.isin(g["pair_id"], first)].tolist()):
        raise ValueError("The original 256-scene wide-box continuation gate is invalid")
    prior = {}
    for i, name in enumerate(sorted(binds)):
        loc = PREFIX / name
        part = read(loc / "layout.json")
        pairs = first[i * 16:(i + 1) * 16].tolist()
        rows = g["rows"][np.isin(g["pair_id"], pairs)].tolist()
        if (part["finite_only"] or part["smoke_pairs"] is not None or part["split"] != "TRAIN"
                or part["pairs"] != pairs or part["rows"] != rows):
            raise ValueError(f"Unexpected prefix scene/pair order: {name}")
        prior[name] = {"pairs": pairs, "rows": rows, "old_proof_sha256": binds[name]}
    return prior, {"prefix_wide_box_seal_sha256": prior_seal,
                   "prefix_wide_box_published_summary_sha256": sha(summary_path),
                   "finite2048_seal_sha256": sha(FINITE / "SEALED.json"),
                   "finite2048_prior_reveal_authorization_sha256": sha(FINITE / "D-label-reveal-authorized.json")}


def prepare(root, smoke):
    g, _, decks, original, at = layout(0, 1, None, True)
    if (len(at), len(original), len(set(g["sessions"]))) != (2048, 1024, 130):
        raise ValueError("Expected all 1,024 original pairs and 130 source recordings")
    prior, predecessor = registered_prefix(original[:128], g)
    blocks = block_records(original, g, prior)
    if smoke:
        p = original[128:129]
        rows = g["rows"][np.isin(g["pair_id"], p)].tolist()
        blocks = {"new000": {"batch": 0, "pairs": p.tolist(), "rows": rows, "source": "new"}}
    with stage(root) as temp:
        save(temp / "PLAN.json", {
            "status": "FROZEN_EXPANSION_E_ONLY",
            "split": "TRAIN", "smoke": smoke, "cells": list(CELLS), "modes": list(MODES),
            "created_utc": utc(), "prior_D_visibility": PUBLISHED_SCOPE,
            "contract_lock_sha256": lock(), "source_sha256": sources(),
            "geometry_receipt_sha256": sha(GEOM / "complete.json"),
            "old_blind_sha256": sha(BLIND / "complete.json"),
            "E_sha256": {key: sha(p[0]) for key, p in decks.items()},
            "prior": predecessor, "native_label_files_opened_by_prepare": False,
            "pair_order": original.tolist(), "blocks": blocks,
        })


def block_geometry(plan, block):
    _, _, g = geometry(GEOM)
    positions = np.flatnonzero(np.isin(g["pair_id"], block["pairs"]))
    if g["rows"][positions].tolist() != block["rows"] or len(positions) != 2 * len(block["pairs"]):
        raise ValueError("Changed row identities or split an intact pair")
    return g, positions


def cell_deck(plan, block, cell):
    g, picks = block_geometry(plan, block)
    evidence = BLIND / cell / "evidence/evidence.npz"
    if sha(evidence) != plan["E_sha256"][cell]:
        raise ValueError(f"Changed E-only deck {cell}")
    return e_input(evidence, cell, picks, g)


def cell_source(root, plan, name, cell):
    block = plan["blocks"][name]
    if block["source"] == "new":
        there = root / name / cell / "solve"
        record = read(there / "proof.json")
        raw = there / "proof.jsonl.gz"
        if (record["status"] != "SOLVED_E_ONLY_WITH_FROZEN_SOLVER"
                or (record["name"], record["cell"], record["rows"]) != (name, cell, block["rows"])
                or record["E_sha256"] != plan["E_sha256"][cell]
                or record["plan_sha256"] != sha(root / "PLAN.json")
                or record["raw_sha256"] != sha(raw)
                or record["solver_sha256"] != plan["source_sha256"]["src/cross_menu_solve.py"]):
            raise ValueError(f"Failed solver-to-replay binding: {name}/{cell}")
        return raw, there / "proof.json", None
    orig = PREFIX / block["old_shard"]
    checked = orig / f"{cell}-verified.json"
    original_record = orig / "verified.json"
    verify = read(original_record)
    if (sha(original_record) != block["old_proof_sha256"] or verify["cells"][cell] != sha(checked)
            or sha(PREFIX / "SEALED.json") != plan["prior"]["prefix_wide_box_seal_sha256"]):
        raise ValueError(f"Changed previously signed certificate {name}/{cell}")
    raw, meta = orig / f"{cell}.jsonl.gz", orig / f"{cell}.json"
    signed = read(checked)
    record = read(meta)
    if (signed["blind_sha256"] != sha(raw) or signed["blind_receipt_sha256"] != sha(meta)
            or signed["source_sha256"] != plan["source_sha256"]["src/cross_menu_audit.py"]
            or signed["status"] != "REPLAYED_WITHOUT_LP_OR_D_LABELS"
            or record["solver_sha256"] != plan["source_sha256"]["src/cross_menu_solve.py"]
            or record["cell_evidence_sha256"] != plan["E_sha256"][cell]
            or record["native_D_label_reads"] != 0 or signed["cell"] != cell
            or [r["row"] for r in signed["rows"]] != block["rows"]):
        raise ValueError(f"Changed previously signed raw certificate payload {name}/{cell}")
    return raw, meta, signed["rows"]


def solve_cell(root, name, cell):
    closed_worker(cell)
    from cross_menu_solve import solve_one

    plan = frozen_plan(root)
    block = plan["blocks"][name]
    if block["source"] != "new":
        raise ValueError("The first 256 source proofs are replay-only")
    dest = root / name / cell / "solve"
    if dest.exists():
        cell_source(root, plan, name, cell)
        return
    start = monotonic()
    deck = cell_deck(plan, block, cell)
    calls = 0

    def predictions():
        nonlocal calls
        for i in range(len(block["rows"])):
            row = solve_one(row_input(deck, i), cell, finite_only=False)
            calls += sum(part["lp_calls"] for part in row["modes"].values())
            yield row

    with stage(dest) as tmp:
        save_rows(tmp / "proof.jsonl.gz", predictions())
        save(tmp / "proof.json", {
            "status": "SOLVED_E_ONLY_WITH_FROZEN_SOLVER", "name": name, "cell": cell, "rows": block["rows"],
            "E_sha256": plan["E_sha256"][cell], "plan_sha256": sha(root / "PLAN.json"),
            "solver_sha256": plan["source_sha256"]["src/cross_menu_solve.py"],
            "raw_sha256": sha(tmp / "proof.jsonl.gz"), "lp_calls": calls, "wall_seconds": monotonic() - start,
        })
    print("solve", name, cell, len(block["rows"]), calls, flush=True)


def check_replayed(row):
    if list(row["modes"]) != list(MODES):
        raise ValueError("An independent replay is missing a mode")
    for part in row["modes"].values():
        f, lb, ub, u = (part[k] for k in ("finite", "checked_feasible", "opt_upper", "unknown"))
        if (any(s != sorted(set(s)) or not set(s) <= set(range(32)) for s in (f, lb, ub, u))
                or not set(f) <= set(lb) or set(lb) & set(u) or set(lb) | set(u) != set(ub)
                or part["excluded"] + len(ub) != 32):
            raise ValueError("Loss of D coverage or an unresolved candidate was falsely excluded")


def replay_receipt(root, plan, name, cell):
    dest = root / name / cell / "verify"
    rec = read(dest / "complete.json")
    raw, meta, _ = cell_source(root, plan, name, cell)
    if (rec["status"] != "REPLAYED_INDEPENDENTLY_WITHOUT_LP_OR_D"
            or (rec["name"], rec["cell"], rec["rows"]) != (name, cell, plan["blocks"][name]["rows"])
            or rec["raw_sha256"] != sha(raw) or rec["raw_receipt_sha256"] != sha(meta)
            or rec["verified_sha256"] != sha(dest / "replayed.jsonl.gz")
            or rec["independent_verifier_sha256"] != plan["source_sha256"]["src/cross_menu_audit.py"]
            or rec["plan_sha256"] != sha(root / "PLAN.json")
            or rec["E_sha256"] != plan["E_sha256"][cell]
            or rec["original_prefix_verified_rows_match"] is not (plan["blocks"][name]["source"] == "prefix_replay")):
        raise ValueError(f"Changed independent replay: {name}/{cell}")
    return rec


def verify_cell(root, name, cell):
    closed_worker(cell)
    start = monotonic()
    plan = frozen_plan(root)
    block = plan["blocks"][name]
    dest = root / name / cell / "verify"
    if dest.exists():
        replay_receipt(root, plan, name, cell)
        return
    evidence = cell_deck(plan, block, cell)
    raw, meta, old = cell_source(root, plan, name, cell)
    counts = Counter()

    def records():
        paired = zip_longest(block["rows"], entries(raw), fillvalue=MISSING)
        for i, (wanted, proof) in enumerate(paired):
            if wanted is MISSING or proof is MISSING:
                raise ValueError(f"Partial or surplus row certificate: {name}/{cell}")
            checked = replay(row_input(evidence, i), proof, cell, finite_only=False)
            if checked["row"] != wanted or (old is not None and old[i] != checked):
                raise ValueError(f"Old certificates do not exactly match the independent replay: {name}/{cell}")
            check_replayed(checked)
            counts["rows"] += 1
            for mode, result in checked["modes"].items():
                counts[mode + "_dual_supports"] += result["dual_supports_replayed"]
                counts[mode + "_unresolved_D"] += len(result["unknown"])
                counts[mode + "_empty_upper"] += not bool(result["opt_upper"])
                counts[mode + "_empty_lower"] += not bool(result["checked_feasible"])
            yield checked

    with stage(dest) as tmp:
        save_rows(tmp / "replayed.jsonl.gz", records())
        save(tmp / "complete.json", {
            "status": "REPLAYED_INDEPENDENTLY_WITHOUT_LP_OR_D", "name": name, "cell": cell, "rows": block["rows"],
            "raw_sha256": sha(raw), "raw_receipt_sha256": sha(meta), "verified_sha256": sha(tmp / "replayed.jsonl.gz"),
            "independent_verifier_sha256": plan["source_sha256"]["src/cross_menu_audit.py"],
            "plan_sha256": sha(root / "PLAN.json"), "E_sha256": plan["E_sha256"][cell],
            "original_prefix_verified_rows_match": old is not None,
            "counts": dict(counts), "wall_seconds": monotonic() - start,
        })
    print("verify", name, cell, counts["rows"], flush=True)


def run_batch(root, batch, workers):
    start = monotonic()
    plan = frozen_plan(root)
    blocks = [name for name, r in plan["blocks"].items() if r["batch"] == batch]
    if not blocks or not 1 <= workers <= min(32, len(os.sched_getaffinity(0))):
        raise ValueError("Invalid frozen batch or unavailable worker count")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    def one(work):
        mode, name, cell = work
        subprocess.run([sys.executable, "-B", str(SOURCE), mode, "--root", str(root),
                        "--block", name, "--cell", cell], cwd=TASK, env=env, check=True)

    # A solver is never the process that verifies any of its own output.
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, [("solve-cell", name, cell) for name in blocks
                           if plan["blocks"][name]["source"] == "new" for cell in CELLS]))
        list(pool.map(one, [("verify-cell", name, cell) for name in blocks for cell in CELLS]))
    files = {name: {cell: sha(root / name / cell / "verify/complete.json") for cell in CELLS} for name in blocks}
    rec = root / f"batch-{batch}.json"
    if rec.exists():
        if read(rec)["verified_receipt_sha256"] != files or read(rec)["plan_sha256"] != sha(root / "PLAN.json"):
            raise ValueError("Re-running a batch changed a sealed output")
        return
    save(rec, {"status": "BATCH_ALL_CELLS_REPLAYED", "batch": batch,
               "verified_receipt_sha256": files, "plan_sha256": sha(root / "PLAN.json"),
               "new_scenes": sum(len(plan["blocks"][n]["rows"]) for n in blocks if n.startswith("new")),
               "legacy_scenes_no_lp": sum(len(plan["blocks"][n]["rows"]) for n in blocks if n.startswith("prior")),
               "wall_seconds": monotonic() - start})


def replay_full_manifest(root, allow_smoke=False):
    plan = frozen_plan(root)
    if plan["smoke"] and not allow_smoke:
        raise ValueError("The one-pair smoke cannot authorize a D reveal")
    # Independently reconstruct every assignment from the original fixed pair draw.
    g, _, _, original, all_positions = layout(0, 1, None, True)
    prior, pre = registered_prefix(original[:128], g)
    expected = block_records(original, g, prior)
    if plan["smoke"]:
        first = original[128:129].tolist()
        expected = {"new000": {"batch": 0, "pairs": first, "rows": g["rows"][np.isin(g["pair_id"], first)].tolist(),
                               "source": "new"}}
    if (plan["blocks"] != expected or plan["pair_order"] != original.tolist()
            or plan["prior"] != pre or plan["cells"] != list(CELLS) or plan["modes"] != list(MODES)):
        raise ValueError("Expansion plan has been altered")
    seen, pair_seen = set(), set()
    binding = {}
    counts = {cell: Counter() for cell in CELLS}
    expected_cases = (expected["new000"]["rows"] if plan["smoke"] else g["rows"][all_positions].tolist())
    if {d.name for d in root.iterdir() if d.is_dir() and (d.name.startswith("prior") or d.name.startswith("new"))} != set(expected):
        raise ValueError("Missing, surplus, or unfinished blocks")
    n_batches = 1 if plan["smoke"] else BATCHES
    if {p.name for p in root.glob("batch-*.json")} != {f"batch-{i}.json" for i in range(n_batches)}:
        raise ValueError("Missing or surplus batch completions")
    for name, block in expected.items():
        rows, pairs = block["rows"], block["pairs"]
        if (seen.intersection(rows) or pair_seen.intersection(pairs) or len(rows) != len(set(rows))
                or len(rows) != 2 * len(pairs) or {d.name for d in (root / name).iterdir()} != set(CELLS)):
            raise ValueError("Missing cells, overlapping rows or split recordings within an identity pair")
        seen.update(rows)
        pair_seen.update(pairs)
        binding[name] = {}
        row_to_pair = dict(zip(g["rows"].tolist(), g["pair_id"].tolist(), strict=True))
        for cell in CELLS:
            rec = replay_receipt(root, plan, name, cell)
            file = root / name / cell / "verify/replayed.jsonl.gz"
            # Bind the verified row stream and its exact D identities to the frozen geometry.
            _, d = slot_arrays(g, cell)
            by_row = {int(r): i for i, r in enumerate(g["rows"])}
            for want, result in zip(rows, entries(file), strict=True):
                if (result["row"] != want or result["pair_id"] != row_to_pair[want]
                        or result["did"] != g["ids"][by_row[want], d[by_row[want]]].tolist()):
                    raise ValueError(f"Cross-cell row/ID misalignment: {name}/{cell}/{want}")
                check_replayed(result)
            if rec["counts"]["rows"] != len(rows):
                raise ValueError("Incomplete independent replay")
            counts[cell].update(rec["counts"])
            binding[name][cell] = sha(file.with_name("complete.json"))
    if sorted(seen) != expected_cases or len(seen) != (2 if plan["smoke"] else 2048):
        raise ValueError("The distinct row union must exactly reproduce the frozen cohort")
    batch_files = {}
    for i in range(n_batches):
        f = root / f"batch-{i}.json"
        b = read(f)
        if (b["status"] != "BATCH_ALL_CELLS_REPLAYED" or b["batch"] != i
                or b["plan_sha256"] != sha(root / "PLAN.json")
                or b["verified_receipt_sha256"] != {name: binding[name] for name, part in expected.items() if part["batch"] == i}):
            raise ValueError("A scheduled batch failed completeness or immutable receipt checks")
        batch_files[str(i)] = sha(f)
    return plan, g, sorted(seen), binding, counts, batch_files


def seal_info(root, replayed):
    plan, _, rows, binding, counts, batches = replayed
    return {"status": "ENGINEERING_ONLY_NO_D_REVEAL" if plan["smoke"] else "ALL_2048_ALL_8_VERIFIED_BEFORE_NEW_D_READ",
            "plan_sha256": sha(root / "PLAN.json"), "contract_lock_sha256": plan["contract_lock_sha256"],
            "rows": rows, "cells": list(CELLS), "independent_replay_sha256": binding, "batch_receipt_sha256": batches,
            "counts": {key: dict(v) for key, v in counts.items()},
            "newly_solved_rows": 2 if plan["smoke"] else 1792, "prefix_replayed_without_lp_rows": 0 if plan["smoke"] else 256,
            "prior_D_visibility": PUBLISHED_SCOPE}


def regret_bounds(rows):
    from cross_menu_audit import BOOT_SEED, DRAWS
    from heldout_action_eval import recording_block, to_blocks

    sessions, codes, _ = recording_block(np.asarray([r["session"] for r in rows]))
    n = len(sessions)
    rng = np.random.default_rng(BOOT_SEED)
    boot = rng.multinomial(n, np.ones(n) / n, size=DRAWS)

    def endpoint(values):
        valid = np.asarray([v is not None for v in values])
        x = np.asarray([v if v is not None else 0. for v in values])
        if valid.sum() == 0:
            return {"defined_scene_folds": 0, "mean": None, "recording_ci95": None}
        num = boot @ to_blocks(x, codes, n)
        den = boot @ to_blocks(valid.astype(float), codes, n)
        draw = num[den > 0] / den[den > 0]
        return {"defined_scene_folds": int(valid.sum()), "mean": float(x.sum() / valid.sum()),
                "recording_ci95": np.quantile(draw, [.025, .975]).tolist() if len(draw) else None}

    return {mode: {name: endpoint([row["menus"][mode]["compatibility_regret_endpoints"][name] for row in rows])
            for name in ("best_regret_lower", "best_regret_upper", "worst_regret_lower", "worst_regret_upper")}
            for mode in MODES}


def aggregate_cohort(scored, subset):
    strata = {k: [k] for k in CELLS}
    for kind in ("random_id", "geometry_block"):
        for protocol in ("v1", "v2"):
            strata[f"{kind}-crossfit-{protocol}"] = [f"{kind}-fold{i}-{protocol}" for i in range(2)]
    results = {}
    for label, keys in strata.items():
        rows = [z for key in keys for z in scored[key] if z["row"] in subset]
        if len(rows) != len(subset) * len(keys) or len({r["row"] for r in rows}) != len(subset):
            raise ValueError(f"Fold or scene denominator incomplete for {label}")
        bounds = regret_bounds(rows)
        m = {}
        for mode in MODES:
            ss = [r["menus"][mode] for r in rows]
            m[mode] = {
                **{label: summarize(rows, ("menus", mode, label)) for label in ("finite", "lower", "upper")},
                "regret_interval_endpoints": bounds[mode],
                "D_candidate_denominator": 32 * len(rows),
                "excluded_D_candidates": sum(r["excluded"] for r in ss),
                "unresolved_D_candidates": sum(r["unknown"] for r in ss),
                "known_feasible_D_candidates": sum(r["lower"]["n"] for r in ss),
                "scene_folds_with_any_unresolved": sum(r["unknown"] > 0 for r in ss),
                "scene_folds_empty_lower": sum(r["lower"]["n"] == 0 for r in ss),
                "scene_folds_empty_upper": sum(r["upper"]["n"] == 0 for r in ss),
                "scene_folds_certified_nonempty_with_all_reachable_near_optimal":
                    sum(r["lower"]["n"] > 0 and r["upper"]["all_near_optimal"] for r in ss),
                "nonzero_dual_supports_replayed": sum(r["dual_supports_replayed"] for r in ss),
            }
        results[label] = {"scene_folds": len(rows), "distinct_scenes": len(subset),
                          "recordings": len({r["session"] for r in rows}),
                          "constant_E": sum(row["constant_E"] for row in rows),
                          "constant_D": sum(row["D_constant"] for row in rows),
                          "point": summarize(rows, ("point",)), "point_ties": summarize(rows, ("point_ties",)),
                          "definitions": m}
    return results


def reveal(root):
    started = monotonic()
    sealed = root / "SEALED.json"
    signed = read(sealed)
    if signed["status"] != "ALL_2048_ALL_8_VERIFIED_BEFORE_NEW_D_READ":
        raise ValueError("A complete 2,048-scene blind expansion seal is required")
    snap = replay_full_manifest(root)
    plan, g, rows, _, _, _ = snap
    expected = {k: v for k, v in signed.items() if k != "sealed_utc"}
    if expected != seal_info(root, snap):
        raise ValueError("The frozen full seal no longer binds all independent replay artifacts")
    _, grec, _ = geometry(GEOM)
    bindings, _ = label_bindings()
    if bindings != grec["labels_declared_identity"]:
        raise ValueError("Native TRAIN label receipt drift")
    target = root / "revealed"
    token = root / "D-label-reveal-authorized.json"
    seal_sha = sha(sealed)
    if token.exists():
        auth = read(token)
        if (auth["status"] != "ALL_2048_E_ONLY_AND_REPLAY_PRECEDE_THIS_D_READ"
                or auth["seal_sha256"] != seal_sha or auth["expected_D_label_bindings"] != bindings):
            raise ValueError("A prior reveal authorization applies to different bytes")
    else:
        save(token, {"status": "ALL_2048_E_ONLY_AND_REPLAY_PRECEDE_THIS_D_READ", "seal_sha256": seal_sha,
                     "expected_D_label_bindings": bindings, "scenes": len(rows), "utc": utc(),
                     "prior_D_visibility": PUBLISHED_SCOPE})
    with stage(target) as tmp:
        # First content opens of the native TRAIN score arrays in this continuation.
        for b in bindings.values():
            if sha(Path(b["file"])) != b["sha256"]:
                raise ValueError("Underlying native TRAIN labels changed from the earlier registration")
        deck = {}
        by_row = {int(row): i for i, row in enumerate(g["rows"])}
        scored_files = {}
        for cell in CELLS:
            p = {}
            for name, block in plan["blocks"].items():
                saved = root / name / cell / "verify/replayed.jsonl.gz"
                for r in entries(saved):
                    if r["row"] in p or r["row"] not in block["rows"]:
                        raise ValueError(f"Duplicate or misplaced replay row: {cell}")
                    p[r["row"]] = r
            if p.keys() != set(rows):
                raise ValueError(f"Missing 2,048 unique verified rows before indexing native D: {cell}")
            e, d = slot_arrays(g, cell)
            v = cell.rsplit("-", 1)[-1]
            q = read_label_cells(bindings[v], g["rows"], d)
            frozen_e = e_input(BLIND / cell / "evidence/evidence.npz", cell, np.arange(len(rows)), g)
            if not np.array_equal(frozen_e["eq"], read_label_cells(bindings[v], g["rows"], e)):
                raise ValueError(f"Original E-only scores differ from authoritative native TRAIN: {cell}")
            output = []
            for row in rows:
                i = by_row[row]
                selected = p[row]
                if selected["did"] != g["ids"][i, d[i]].tolist():
                    raise ValueError(f"D action order changed at reveal: {cell}/{row}")
                output.append({**evaluate_one(selected, q[i]), "session": str(g["sessions"][i])})
            deck[cell] = output
            f = tmp / f"{cell}-scored.jsonl.gz"
            save_rows(f, output)
            scored_files[cell] = sha(f)
        extension = {row for name, part in plan["blocks"].items() if name.startswith("new") for row in part["rows"]}
        if len(extension) != 1792:
            raise ValueError("The supplementary denominator omits exactly the original 256")
        from cross_menu_audit import BOOT_SEED, DRAWS
        summary = {"status": "NATIVE_D_WIDE_BOX_FULL_AND_EXCLUDING_PREFIX_COMPLETE", "split": "TRAIN",
                   "scenes_full": len(rows), "scenes_excluding_prefix": len(extension),
                   "recordings_full": int(len(set(g["sessions"]))), "prior_D_visibility": PUBLISHED_SCOPE,
                   "protocols": {"v1": "PDMS", "v2": "ePDMS singleton noEC"},
                   "units": "native 0_to_1 fraction", "bootstrap_unit": "original source recording",
                   "bootstrap_seed": BOOT_SEED, "bootstrap_replicates": DRAWS,
                   "cells": list(CELLS), "seal_sha256": seal_sha, "native_label_bindings": bindings,
                   "reported": {"all_2048": aggregate_cohort(deck, set(rows)),
                                "new_1792_excluding_prior_256": aggregate_cohort(deck, extension)},
                   "wall_seconds_including_blind_recheck": monotonic() - started}
        save(tmp / "summary.json", summary)
        save(tmp / "complete.json", {"status": "SEALED_D_EVALUATION_COMPLETE",
                                     "summary_sha256": sha(tmp / "summary.json"), "sealed_sha256": seal_sha,
                                     "scored_cell_sha256": scored_files, "scenes": len(rows),
                                     "new_scenes": len(extension), "prefix_lp_calls_added": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "batch", "solve-cell", "verify-cell", "seal", "reveal"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        if name == "prepare":
            p.add_argument("--smoke-one-pair", action="store_true")
        elif name == "batch":
            p.add_argument("--batch", type=int, required=True, choices=range(BATCHES))
            p.add_argument("--workers", type=int, default=32)
        elif name in ("solve-cell", "verify-cell"):
            p.add_argument("--block", required=True)
            p.add_argument("--cell", required=True, choices=CELLS)
    a = parser.parse_args()
    root = root_path(a.root)
    if a.command == "prepare":
        return prepare(root, a.smoke_one_pair)
    if a.command == "batch":
        return run_batch(root, a.batch, a.workers)
    if a.command == "solve-cell":
        return solve_cell(root, a.block, a.cell)
    if a.command == "verify-cell":
        return verify_cell(root, a.block, a.cell)
    if a.command == "seal":
        snap = replay_full_manifest(root, allow_smoke=True)
        proof = seal_info(root, snap)
        save(root / ("SMOKE-SEALED.json" if snap[0]["smoke"] else "SEALED.json"),
             {**proof, "sealed_utc": utc()})
        print(proof["status"], len(proof["rows"]), flush=True)
        return
    return reveal(root)


if __name__ == "__main__":
    main()
