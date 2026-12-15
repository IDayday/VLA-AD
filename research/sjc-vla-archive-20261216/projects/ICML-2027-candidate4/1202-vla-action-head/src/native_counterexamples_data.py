"""Bind same-observation native TRAIN returns to the clean action menu."""
import json
from pathlib import Path

import numpy as np

from features_data import TASK, read_json
from features_pack import sha
from offgrid_certificate import embed


COHORT = TASK / "manifests/physical-proxy-certificate"
CLEAN = TASK / "manifests/score-clean-4096-512"
LABELS = TASK / "results/clean-labels"
PACKS = {"main": ("onpolicy-main-16384-packed", 16384, "primary_generator"),
         "transfer": ("onpolicy-transfer-2048-packed", 2048, "transfer_only")}
VERSIONS = ("v1", "v2")
SCALAR = {"v1": "score", "v2": "score_no_ec"}
ACTIONS = 56


def verify(path, expected):
    if not expected or sha(path) != expected:
        raise ValueError(f"Frozen input hash mismatch: {path}")
    return expected


def load_all(args):
    reference = read_json(COHORT / "complete.json")
    for name in ("cohort.npz", "vocabulary-queries.npz"):
        verify(COHORT / name, reference["hashes"][name])
    with np.load(COHORT / "cohort.npz", allow_pickle=False) as src:
        plan = {key: src[key] for key in src.files}
    if reference["split"] != "TRAIN" or len(plan["tokens"]) != 1282:
        raise ValueError("Expected the exact preregistered intersection of 1,282 TRAIN scenes")
    clean_manifest = read_json(CLEAN / "complete.json")
    for name in ("BANK.npz", "TRAIN.npz"):
        verify(CLEAN / name, clean_manifest["files_sha256"][name])
    label_receipt = read_json(LABELS / "complete.json")
    verify(CLEAN / "complete.json", label_receipt["menu_plan_sha256"])
    with np.load(CLEAN / "BANK.npz", allow_pickle=False) as f:
        bank = embed(f["poses"])
        if bank.shape != (256, 32) or f["interval"].item() != .5:
            raise ValueError("Expected the fitted 256 action bank at 2 Hz")
    pack_name, n_rows, purpose = PACKS[args.head]
    root = TASK / "runtime" / pack_name
    native = read_json(root / "complete.json")
    if (native["population"], native["scenes"], native["purpose"], native["status"]) != (
        "TRAIN", n_rows, purpose, "complete_train_feedback"
    ):
        raise ValueError("Expected completed original native TRAIN pack")
    for v in VERSIONS:
        if max(native["proof"][v]["max_error_by_metric"].values()) > 1e-6:
            raise ValueError("Official singleton parity failed")
    native_sha = verify(root / "panel.npz", native["panel_sha256"])
    with np.load(root / "panel.npz", allow_pickle=False) as d, np.load(CLEAN / "TRAIN.npz", allow_pickle=False) as c:
        lookup = {str(token): i for i, token in enumerate(d["tokens"])}
        clean_lookup = {str(token): i for i, token in enumerate(c["tokens"])}
        full_lookup = {str(token): i for i, token in enumerate(plan["tokens"])}
        if args.head == "main":
            expected = set(lookup).intersection(clean_lookup)
            if len(expected) != 1282 or set(full_lookup) != expected:
                raise ValueError("Main panel is not the exact prespecified intersection")
            tokens = plan["tokens"]
        elif args.bank == 256:
            tokens = [token for token in plan["tokens"] if token in lookup]
        else:
            tokens = [token for token in d["tokens"] if token in clean_lookup]
        if not len(tokens):
            raise ValueError("There is no exact labeled overlap for this head and bank")
        total = len(tokens)
        if args.limit is not None:
            tokens = np.asarray(tokens)[np.linspace(0, total - 1, min(total, args.limit), dtype=int)]
        rows = np.array([lookup[str(t)] for t in tokens])
        clean_rows = np.array([clean_lookup[str(t)] for t in tokens])
        for key in ("tokens", "sessions", "logs", "aux"):
            if not np.array_equal(d[key][rows], c[key][clean_rows]):
                raise ValueError(f"Same-state identity failed for {key}")
        if not np.array_equal(d["index"][rows], c["indices"][clean_rows]):
            raise ValueError("Global TRAIN row identity changed")
        if args.head == "main":
            indices = [full_lookup[str(token)] for token in tokens]
            if (not np.array_equal(rows, plan["onpolicy_row"][indices])
                    or not np.array_equal(clean_rows, plan["clean_row"][indices])
                    or not np.array_equal(d["sessions"][rows], plan["sessions"][indices])):
                raise ValueError("Preregistered main row positions changed")
        common = ("axis_id", "radius", "sign", "role", "candidate_labels")
        per_scene = ("tokens", "sessions", "logs", "aux", "poses", "canonical", "geometry_nontrivial", "candidate_map",
                     "waypoint_xy_rms_m", "phi_distance", "max_heading_change_rad", "returns_by_protocol", "split",
                     "v1_components", "v2_components")
        panel = {key: d[key] for key in common}
        panel.update({key: d[key][rows] for key in per_scene})
        ids = c["candidate_ids"][clean_rows]
    role = panel["role"]
    if (len(role) != ACTIONS or not np.array_equal(np.bincount(role), [1, 48, 6, 1])
            or not np.all(panel["axis_id"][role == 2] == 8)
            or panel["poses"].shape != (len(tokens), ACTIONS, 8, 3)):
        raise ValueError("Invalid frozen insert / held-out action roles")
    if not np.isfinite(panel["returns_by_protocol"]).all() or not np.isfinite(panel["poses"]).all():
        raise ValueError("Unexpected nonfinite action or return")
    if ids.shape != (len(tokens), 64) or np.any((ids < 0) | (ids >= 256)):
        raise ValueError("Malformed scene's native64 menu")
    values = {}
    checks = {}
    receipt = {"head": args.head, "bank": args.bank, "source_native_sha256": native_sha, "sources": {},
               "original_overlap": total, "population": "TRAIN", "inspected": len(tokens),
               "cohort_sha256": reference["hashes"]["cohort.npz"], "menu_sha256": sha(CLEAN / "complete.json")}
    for version in VERSIONS:
        clean_path = LABELS / f"{version}-TRAIN.npy"
        verify(clean_path, label_receipt["files_sha256"][clean_path.name])
        clean_version = label_receipt["cohorts"][f"{version}-TRAIN"]
        if (clean_version["scenes"], clean_version["candidates_per_scene"], clean_version["max_singleton_delta"]) != (4096, 64, 0):
            raise ValueError("Missing accepted native64 parity")
        native64 = np.load(clean_path, mmap_mode="r", allow_pickle=False)
        q64 = native64[clean_rows, :, clean_version["metric_names"].index(SCALAR[version])]
        receipt["sources"][version] = {"clean64_sha256": label_receipt["files_sha256"][clean_path.name]}
        if args.bank == 64:
            values[version] = q64
            continue
        folder = (args.v1_dir if version == "v1" else args.v2_dir).resolve()
        header = read_json(folder / "complete.json")
        if (header["protocol"], header["split"], header["candidates_per_scene"]) != (version, "TRAIN", 256):
            raise ValueError("Expected the native 256-action replay protocol")
        if header["scenes"] == 1282:
            score_input = COHORT / "vocabulary-queries.npz"
            expected_tokens = plan["tokens"]
        elif args.limit is not None and args.head == "main" and header["scenes"] == len(tokens) <= 4:
            score_input = folder.parent / "vocabulary-queries.npz"
            expected_tokens = np.asarray(tokens)
        else:
            raise ValueError("Expected complete native 256-action replay of all 1,282 frozen scenes")
        verify(score_input, header["input_sha256"])
        verify(CLEAN / "BANK.npz", header["bank_sha256"])
        if header["verified"] <= 0 or max(header["max_error_by_metric"].values()) > 1e-6:
            raise ValueError("Missing native256 singleton parity")
        for name in ("tokens.npy", "candidate_ids.npy", "metrics.npy"):
            verify(folder / name, header["files_sha256"][name])
        full_tokens = np.load(folder / "tokens.npy", allow_pickle=False).astype("U16")
        full_ids = np.load(folder / "candidate_ids.npy", allow_pickle=False)
        frozen_ids = np.broadcast_to(np.arange(256), (len(expected_tokens), 256))
        if not np.array_equal(full_tokens, expected_tokens) or not np.array_equal(full_ids, frozen_ids):
            raise ValueError("Native256 scores reordered tokens or action IDs")
        if header["scenes"] == 1282:
            indices = [full_lookup[str(t)] for t in tokens]
        else:
            with np.load(score_input, allow_pickle=False) as scoring_query:
                if not np.array_equal(scoring_query["tokens"], expected_tokens) or not np.array_equal(scoring_query["candidate_ids"], frozen_ids):
                    raise ValueError("Engineering 256 replay differs from the prescribed source subset")
            indices = np.arange(len(tokens))
        metric = np.load(folder / "metrics.npy", mmap_mode="r", allow_pickle=False)
        if metric.shape[:2] != frozen_ids.shape:
            raise ValueError("Native256 metric dimensions changed")
        native256 = metric[indices, :, header["metric_names"].index(SCALAR[version])]
        overlap = native256[np.arange(len(tokens))[:, None], ids]
        error = float(np.max(np.abs(overlap - q64)))
        if error > 1e-6:
            raise ValueError(f"Same 64-action replay disagrees with 256 protocol by {error}")
        values[version] = native256
        checks[version] = error
        receipt["sources"][version]["native256_receipt_sha256"] = sha(folder / "complete.json")
    if not all(np.isfinite(val).all() and (val >= 0).all() and (val <= 1 + 1e-6).all() for val in values.values()):
        raise ValueError("Malformed native action scores")
    panel["embedded"] = embed(panel["poses"])
    panel["bank_ids"] = ids if args.bank == 64 else np.broadcast_to(np.arange(256), (len(tokens), 256))
    panel["names"] = {version: native["proof"][version]["metric_names"] for version in VERSIONS}
    receipt["same64_max_error"] = checks
    return bank, panel, values, receipt
