"""Freeze, extend and audit the clean-bank TRAIN and TUNE confirmation labels."""

import argparse
from argparse import Namespace
import fcntl
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

import clean_bank as bank
import clean_bank_score as scorer
from clean_bank_api import CleanLabels


ROOT = bank.ROOT
CONFIRMATION = ROOT / "TUNE-confirmation"
VERSIONS = ("v2.2", "v1.1")
SHARDS = tuple(f"TRAIN-add-{i:02d}" for i in range(1, 5))
DEV = bank.DEV_PANEL
CONF = DEV.with_name("confirmation.json")
UNUSED = DEV.with_name("unused-dev-recordings.json")
TRAIN_COUNT, PREFIX_COUNT, CONF_COUNT = 85813, 20000, 15859
JOIN_KEYS = ("version", "split", "codebook_sha256", "candidates_sha256", "source", "interval")
ARRAYS = (("token", "tokens"), ("candidate_ids", "candidate_ids"), ("metrics", "metrics"))


def immutable_json(path, value):
    if path.is_file():
        if bank.score.read(path) != value:
            raise ValueError(f"Existing {path} binds different content")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        bank.score.dump(path, value)


def read_membership():
    data = bank.score.read(bank.DATA)
    train = [data["rows"][i] for i in data["indices"]["TRAIN"]]
    tune = {data["rows"][i]["token"]: data["rows"][i] for i in data["indices"]["TUNE"]}
    manifest_sha = bank.score.digest(bank.DATA)
    panels = [bank.score.read(path) for path in (DEV, CONF, UNUSED)]
    for panel, name, count in zip(panels, ("dev", "confirmation", "unused-dev-recordings"), (1577, CONF_COUNT, 39), strict=True):
        if (panel["panel"], panel["split"], panel["source_sha256"], panel["seed"], len(panel["tokens"])) != (
                name, "TUNE", manifest_sha, bank.SEED, count):
            raise ValueError(f"Changed independent TUNE manifest for {name}")
    dev, confirmation, unused = [[tune[token] for token in panel["tokens"]] for panel in panels]
    train_tokens = {row["token"] for row in train}
    tune_tokens = [row["token"] for group in (dev, confirmation, unused) for row in group]
    if len(train) != TRAIN_COUNT or len(train_tokens) != TRAIN_COUNT or (train_tokens & set(tune_tokens)):
        raise ValueError("Unexpected TRAIN membership")
    if len(tune_tokens) != len(set(tune_tokens)) or set(tune_tokens) != set(tune):
        raise ValueError("TUNE manifests no longer partition the frozen split")
    session_sets = [{row["session"] for row in group} for group in (train, dev, confirmation, unused)]
    train_sessions, dev_sessions, conf_sessions, unused_sessions = session_sets
    if (train_sessions & (dev_sessions | conf_sessions | unused_sessions) or
            conf_sessions & (dev_sessions | unused_sessions) or (len(dev_sessions), len(conf_sessions)) != (6, 26)):
        raise ValueError("TUNE confirmation and development recordings overlap")
    return train, confirmation, manifest_sha


def label_source(path, coverage, version):
    part = bank.score.retry(lambda: CleanLabels(path, verify_hashes=True))
    names = scorer.V2_FIELDS if version == "v2.2" else bank.score.V1_FIELDS
    if (part.proof["seal_sha256"] != bank.score.retry(lambda: bank.score.digest(path / "seal.json")) or
            part.proof["version"] != version or part.seal["version"] != version or
            len(part) != coverage or part.proof["candidate_count"] != bank.K or
            part.proof["native_verified"] != coverage or part.proof["max_native_error"] != 0 or
            part.candidate_ids.shape != (coverage, bank.K) or part.candidate_ids.dtype != np.int16 or
            part.metrics.shape != (coverage, bank.K, len(names)) or part.metrics.dtype != np.float64 or
            part.metric_names != tuple(names)):
        raise ValueError(f"Native supervision failed acceptance at {path}")
    return part


def prepare():
    train, confirmation, manifest_sha = read_membership()
    full_panel_path = ROOT / "TRAIN-full.json"
    full = bank.score.read(full_panel_path)
    choices_sha = bank.score.digest(ROOT / "TRAIN-candidates.npz")
    codebook_sha = bank.score.digest(ROOT / "BANK.npz")
    if (full["split"], full["seed"], full["candidate_file_sha256"], len(full["tokens"]), set(full["tokens"])) != (
            "TRAIN", bank.SEED, choices_sha, TRAIN_COUNT, {row["token"] for row in train}):
        raise ValueError("Full TRAIN manifest changed")
    prefix_path = ROOT / "TRAIN-20k.json"
    prefix = bank.score.read(prefix_path)["tokens"]
    ordered = [row["token"] for row in bank.stratified(train, TRAIN_COUNT)]
    if len(prefix) != PREFIX_COUNT or prefix != ordered[:PREFIX_COUNT]:
        raise ValueError("20k TRAIN is no longer the frozen stratified prefix")
    merged_proofs = {}
    numerical_sources = {str(p): bank.score.digest(p) for p in
                         (Path(scorer.__file__), Path(bank.__file__), Path(bank.score.__file__))}
    for version in VERSIONS:
        path = ROOT / f"{version}-TRAIN-20k"
        part = label_source(path, PREFIX_COUNT, version)
        if (part.tokens.tolist() != prefix or part.seal["panel_sha256"] != bank.score.digest(prefix_path) or
                part.seal["codebook_sha256"] != codebook_sha or part.seal["candidates_sha256"] != choices_sha or
                part.seal["source"] != numerical_sources or part.seal["interval"] != bank.INTERVAL):
            raise ValueError(f"{version} existing TRAIN label identity changed")
        merged_proofs[version] = bank.score.digest(path / "complete.json")
    sizes = []
    manifest_hashes = {}
    remaining = ordered[PREFIX_COUNT:]
    for name, indices in zip(SHARDS, np.array_split(np.arange(len(remaining)), len(SHARDS)), strict=True):
        tokens = [remaining[i] for i in indices]
        path = ROOT / f"{name}.json"
        immutable_json(path, {"split": "TRAIN", "seed": bank.SEED, "tokens": tokens})
        sizes.append(len(tokens))
        manifest_hashes[name] = bank.score.digest(path)
    conf_path = CONFIRMATION / "panel.json"
    immutable_json(conf_path, {"split": "TUNE", "seed": bank.SEED, "tokens": [row["token"] for row in confirmation],
                               "parent_panel_sha256": bank.score.digest(CONF)})
    plan = {"status": "PASS", "seed": bank.SEED, "source_sha256": manifest_sha,
            "codebook_sha256": codebook_sha, "train_candidates_sha256": choices_sha,
            "train_panel_sha256": bank.score.digest(full_panel_path), "train_rows": TRAIN_COUNT,
            "reused_rows": PREFIX_COUNT, "reused_completion_sha256": merged_proofs,
            "new_train_shards": dict(zip(SHARDS, sizes, strict=True)), "new_train_manifest_sha256": manifest_hashes,
            "confirmation_panel_sha256": bank.score.digest(conf_path), "confirmation_scenes": len(confirmation),
            "confirmation_source_recordings": len({row["session"] for row in confirmation}),
            "confirmation_source_logs": len({row["log_name"] for row in confirmation}),
            "tune_development_source_recordings": 6, "tune_session_overlap": 0}
    immutable_json(bank.EVIDENCE / "full-expansion-plan.json", plan)
    print(f"Frozen {PREFIX_COUNT} retained, {sizes} new TRAIN scenes and {CONF_COUNT} separate TUNE confirmation scenes", flush=True)


def confirmation_menu():
    _, rows, _ = read_membership()
    plan = bank.score.read(bank.EVIDENCE / "full-expansion-plan.json")
    if bank.score.digest(CONFIRMATION / "panel.json") != plan["confirmation_panel_sha256"]:
        raise ValueError("Confirmation candidate population changed")
    alias = CONFIRMATION / "BANK.npz"
    if not alias.exists():
        alias.symlink_to("../BANK.npz")
    if alias.resolve() != ROOT / "BANK.npz" or bank.score.digest(alias) != plan["codebook_sha256"]:
        raise ValueError("Confirmation must use the existing TRAIN-only codebook")
    path = CONFIRMATION / "TUNE-candidates.npz"
    receipt = CONFIRMATION / "candidates.json"
    if receipt.is_file():
        saved = bank.score.read(receipt)
        if (saved["candidate_sha256"], saved["codebook_sha256"], saved["panel_sha256"]) != (
                bank.score.digest(path), plan["codebook_sha256"], plan["confirmation_panel_sha256"]):
            raise ValueError("Confirmation candidate identity changed")
        return
    observed = bank.score.retry(lambda: bank.tune_state(rows))
    with np.load(alias, allow_pickle=False) as source:
        medoid = source["observed_state"]
    tokens = [row["token"] for row in rows]
    candidate_ids = np.stack([bank.select_candidates(token, state, medoid)
                              for token, state in zip(tokens, observed, strict=True)])
    bank.save_npz(path, token=tokens, candidate_ids=candidate_ids, observed_state=observed,
                  session=[row["session"] for row in rows], log_name=[row["log_name"] for row in rows])
    immutable_json(receipt, {"status": "PASS", "input": "raw observed NAVSIM log, indexed at the current frame",
                             "candidate_count": bank.K, "scenes": len(tokens), "seed": bank.SEED,
                             "panel_sha256": plan["confirmation_panel_sha256"], "codebook_sha256": plan["codebook_sha256"],
                             "candidate_sha256": bank.score.digest(path)})


def part_record(part):
    return {"path": str(part.root), "completion_sha256": bank.score.digest(part.root / "complete.json"),
            "seal_sha256": bank.score.digest(part.root / "seal.json"), "coverage": len(part),
            "native_verified": part.proof["native_verified"], "max_native_error": part.proof["max_native_error"],
            "elapsed_seconds": part.proof.get("elapsed_seconds", part.proof.get("join_seconds"))}


def run_panel(name, workers):
    confirmation = name == "TUNE-confirmation"
    base = CONFIRMATION if confirmation else ROOT
    base.mkdir(parents=True, exist_ok=True)
    panel_path = base / ("panel.json" if confirmation else f"{name}.json")
    plan = bank.score.read(bank.EVIDENCE / "full-expansion-plan.json")
    ref = plan["confirmation_panel_sha256"] if confirmation else plan["new_train_manifest_sha256"][name]
    if bank.score.digest(panel_path) != ref:
        raise ValueError(f"{name} population changed")
    tokens = bank.score.read(panel_path)["tokens"]
    with (base / f".{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if confirmation:
            confirmation_menu()
            choice_sha = bank.score.read(base / "candidates.json")["candidate_sha256"]
        else:
            choice_sha = plan["train_candidates_sha256"]
        options = {"panel": panel_path, "verify": 1, "workers": workers, "block": 32}
        split = "TUNE" if confirmation else "TRAIN"
        menu_path = base / f"{split}-candidates.npz"
        if bank.score.digest(menu_path) != choice_sha:
            raise ValueError(f"{name} candidates changed")
        with np.load(menu_path, allow_pickle=False) as data:
            row_by_token = {token: index for index, token in enumerate(data["token"].tolist())}
            canonical = data["candidate_ids"][[row_by_token[token] for token in tokens]]
        details = {}
        for version in VERSIONS:
            target = base / (version if confirmation else f"{version}-{name}")
            if not (target / "complete.json").is_file():
                # Keep the previous scorer byte-for-byte identical. Only input lookup is namespaced;
                # spawned workers receive the explicit vocabulary and use the common native runtime.
                try:
                    bank.ROOT = base
                    args = Namespace(version=version, output=target, **options)
                    bank.score.retry(lambda: scorer.main(args))
                finally:
                    bank.ROOT = ROOT
            part = label_source(target, len(tokens), version)
            if (part.tokens.tolist() != tokens or part.seal["panel_sha256"] != ref or
                    part.seal["split"] != split or part.seal["candidates_sha256"] != choice_sha or
                    part.seal["codebook_sha256"] != plan["codebook_sha256"]):
                raise ValueError(f"{name} returned a different manifest or menu identity")
            np.testing.assert_array_equal(part.candidate_ids, canonical)
            details[version] = part_record(part)
        evidence = {"status": "PASS", "panel_sha256": ref, "scenes": len(tokens), "candidate_count": bank.K,
                    "label_pairs_per_version": len(tokens) * bank.K, "versions": details}
        if confirmation:
            evidence["usage"] = "sealed confirmation labels; no policy predictions or results read"
        immutable_json(bank.EVIDENCE / f"{name}-acceptance.json", evidence)


def join_files(root, parts, slots):
    files = {}
    for key, attribute in ARRAYS:
        array = getattr(parts[0], attribute)
        shape = (TRAIN_COUNT, *array.shape[1:])
        path = root / f"{key}.npy"
        tmp = root / f".{key}.{uuid4().hex}.npy"
        try:
            output = np.lib.format.open_memmap(tmp, mode="w+", shape=shape, dtype=array.dtype)
            for part, positions in zip(parts, slots, strict=True):
                data = getattr(part, attribute)
                for start in range(0, len(part), 1024):
                    stop = start + 1024
                    output[positions[start:stop]] = data[start:stop]
            output.flush()
            for part, positions in zip(parts, slots, strict=True):
                data = getattr(part, attribute)
                for start in range(0, len(part), 1024):
                    stop = start + 1024
                    np.testing.assert_array_equal(output[positions[start:stop]], data[start:stop])
            del output
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        files[key] = {"path": path.name, "shape": shape, "sha256": bank.score.digest(path)}
    return files


def combine_version(version, full_path, plan, positions):
    t = monotonic()
    source_panels = ("TRAIN-20k", *SHARDS)
    counts = (plan["reused_rows"], *(plan["new_train_shards"][name] for name in SHARDS))
    parts = [label_source(ROOT / f"{version}-{name}", count, version)
             for name, count in zip(source_panels, counts, strict=True)]
    original = parts[0]
    if bank.score.digest(original.root / "complete.json") != plan["reused_completion_sha256"][version]:
        raise ValueError("Existing 20k label receipt changed since preparation")
    slot_arrays = []
    split_identity = {key: original.seal[key] for key in JOIN_KEYS}
    for name, part in zip(source_panels, parts, strict=True):
        manifest = ROOT / f"{name}.json"
        if (part.tokens.tolist() != bank.score.read(manifest)["tokens"] or part.seal["panel_sha256"] != bank.score.digest(manifest) or
                {key: part.seal[key] for key in JOIN_KEYS} != split_identity):
            raise ValueError(f"Cannot join changed or incompatible supervision at {part.root}")
        slot_arrays.append(np.asarray([positions[token] for token in part.tokens.tolist()], dtype=np.intp))
    slots = np.concatenate(slot_arrays)
    np.testing.assert_array_equal(np.sort(slots), np.arange(TRAIN_COUNT))

    root = ROOT / f"{version}-TRAIN-full"
    root.mkdir(parents=True, exist_ok=True)
    identity = split_identity | {"panel_sha256": bank.score.digest(full_path),
                                "merged_parts": [part_record(part) for part in parts]}
    immutable_json(root / "seal.json", identity)
    if not (root / "complete.json").is_file():
        files = join_files(root, parts, slot_arrays)
        bank.score.dump(root / "complete.json", {"coverage": TRAIN_COUNT, "metrics": original.metric_names, "split": "TRAIN",
                        "version": version, "candidate_count": bank.K, "files": files,
                        "seal_sha256": bank.score.digest(root / "seal.json"),
                        "native_verified": sum(part.proof["native_verified"] for part in parts),
                        "max_native_error": max(part.proof["max_native_error"] for part in parts),
                        "prior20k_bitwise_reused": True, "existing_candidate_labels_reused": PREFIX_COUNT * bank.K,
                        "added_candidate_labels": (TRAIN_COUNT - PREFIX_COUNT) * bank.K, "elapsed_seconds": monotonic() - t})
    merged = label_source(root, TRAIN_COUNT, version)
    if merged.tokens.tolist() != list(positions):
        raise ValueError("Merged TRAIN label order differs from the frozen full manifest")
    return merged


def combine():
    with (ROOT / ".full-join.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = bank.score.read(bank.EVIDENCE / "full-expansion-plan.json")
        full_path = ROOT / "TRAIN-full.json"
        if bank.score.digest(full_path) != plan["train_panel_sha256"]:
            raise ValueError("Full TRAIN manifest changed after preparation")
        order = bank.score.read(full_path)["tokens"]
        positions = {token: i for i, token in enumerate(order)}
        parts = [combine_version(version, full_path, plan, positions) for version in VERSIONS]
        choice_path = ROOT / "TRAIN-candidates.npz"
        if bank.score.digest(choice_path) != plan["train_candidates_sha256"]:
            raise ValueError("Full TRAIN candidate file changed after preparation")
        with np.load(choice_path, allow_pickle=False) as data:
            catalogue = {token: i for i, token in enumerate(data["token"].tolist())}
            canonical = data["candidate_ids"][[catalogue[token] for token in order]]
        for part in parts:
            np.testing.assert_array_equal(part.candidate_ids, canonical)
        immutable_json(bank.EVIDENCE / "TRAIN-full-acceptance.json", {
            "status": "PASS", "scenes": TRAIN_COUNT, "reused_scenes": PREFIX_COUNT,
            "added_scenes": TRAIN_COUNT - PREFIX_COUNT, "candidate_count": bank.K,
            "label_pairs_per_version": TRAIN_COUNT * bank.K, "train_panel_sha256": plan["train_panel_sha256"],
            "prior20k_bitwise_reused": True, "matches_original_train_candidate_ids_and_order": True,
            "versions": {version: part_record(part) for version, part in zip(VERSIONS, parts, strict=True)}})
        print(f"Accepted both versions of {TRAIN_COUNT} TRAIN scenes, with exact reuse of {PREFIX_COUNT} scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("prepare")
    phases.add_parser("combine")
    score_panel = phases.add_parser("score")
    score_panel.add_argument("panel", choices=(*SHARDS, "TUNE-confirmation"))
    score_panel.add_argument("--workers", type=int, default=56)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "score":
        run_panel(args.panel, args.workers)
    else:
        combine()
