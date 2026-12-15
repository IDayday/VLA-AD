"""Bind Edge feature, past ego state and permitted FIT targets by token and index."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from model import CANDIDATE_METHODS, FEATURE_WIDTH, SLOTS, select_menu


TASK = Path(__file__).resolve().parents[2]
OUT = TASK / "runtime/edge_student"
PANEL = TASK / "runtime/edge-priority-panel"
TRAIN = TASK / "runtime/corpus-raw/TRAIN"
V1 = TASK / "results/dawam-v1-pack"
VOCAB = TASK / "results/drivesuprim-pack/vocab_10hz.npy"
TEACHER = TASK / "runtime/public_planner_teacher/TRAIN-v1"
CHECKPOINT = "0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d"
ROLES = {"fit": (5120, 85), "design": (1536, 22), "confirm": (1536, 23)}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def local_output(path):
    path = path.resolve()
    if not path.is_relative_to(OUT) or path == OUT:
        raise ValueError("Use a new directory under runtime/edge_student")
    return path


def roster(role):
    proof = read(PANEL / "complete.json")
    path = PANEL / f"{role}.json"
    tokens = read(path)
    if (proof["status"] != "BOUND_BY_RECORDING_BEFORE_EDGE_HEAD_LABELS"
            or (len(set(tokens)), len(proof["recordings"][role])) != ROLES[role]
            or sha(path) != proof["sha256"][role]):
        raise ValueError(f"Frozen panel identity changed: {role}")
    groups = [set(proof["recordings"][name]) for name in ROLES]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("FIT, DESIGN and CONFIRM must use disjoint recordings")
    return tokens, set(proof["recordings"][role]), proof["sha256"][role]


def load_bank():
    manifest = read(V1 / "cache_manifest.json")
    if sha(VOCAB) != manifest["anchor"]["sha256"]:
        raise ValueError("Static candidates do not match the native v1 score cache")
    bank = load(VOCAB)
    if bank.shape != (8192, 40, 3) or manifest["score_head_order"] != ["noc", "dac", "ep", "ttc", "comfort", "final"]:
        raise ValueError("Unexpected static vocabulary or score layout")
    return np.ascontiguousarray(bank[:, 4::5], dtype=np.float32)


def feature_blocks(root, plan_root, tokens, allowed_chunks=None):
    plan_path = plan_root / "TRAIN/plan.json"
    plan, plan_sha = read(plan_path), sha(plan_path)
    if plan["split"] != "TRAIN":
        raise ValueError("Only project TRAIN feature exports may enter this study")
    wanted = set(tokens)
    blocks = []
    for block in plan["chunks"]:
        if allowed_chunks is not None and block["name"] not in allowed_chunks:
            continue
        directory = root / "TRAIN" / block["name"]
        receipt = directory / "complete.json"
        if not receipt.is_file():
            continue
        local = load(directory / "token.npy").astype(str).tolist()
        present = {token: row for row, token in enumerate(local) if token in wanted}
        if not present:
            continue
        item = read(receipt)
        if (item["count"], item["plan_sha256"], item["rows_sha256"]) != (
                block["count"], plan_sha, block["sha256"]):
            raise ValueError(f"Changed Edge feature block {directory}")
        if len(local) != len(set(local)) or len(local) != block["count"]:
            raise ValueError(f"Unexpected token coverage in {directory}")
        if any(sha(directory / f"{field}.npy") != item["files"][field]
               for field in ("token", "index", "z", "query")):
            raise ValueError(f"Changed Edge feature payload {directory}")
        blocks.append((directory, present, sha(receipt)))
    joined = [token for _, local, _ in blocks for token in local]
    if len(joined) != len(set(joined)):
        raise ValueError("Duplicate Edge feature identity")
    return blocks, set(joined), plan_sha


def teacher_rows(tokens, indices):
    complete_path = TEACHER / "complete.json"
    complete = read(complete_path)
    if (complete["status"], complete["split"], complete["rows"], complete["teacher_version"],
            complete["checkpoint_sha256"]) != ("EXACT_FULL_TRAIN_EXPORT", "TRAIN", 85813, "v1", CHECKPOINT):
        raise ValueError("Expected the audited DrivoR-v1 project TRAIN release")
    wanted = {token: (row, int(index)) for row, (token, index) in enumerate(zip(tokens, indices, strict=True))}
    output = np.empty((len(wanted), 8, 3), np.float32)
    seen = set()
    for part, receipt_sha in sorted(complete["shard_receipts_sha256"].items()):
        directory = TEACHER / part
        file = directory / "plans.npz"
        with np.load(file, allow_pickle=False) as arrays:
            rows = [(i, token) for i, token in enumerate(arrays["token"].astype(str)) if token in wanted]
            if not rows:
                continue
            receipt = directory / "complete.json"
            proof = read(receipt)
            if (sha(receipt) != receipt_sha or proof["predictions_sha256"] != sha(file)
                    or proof["native_runtime"]["checkpoint_sha256"] != CHECKPOINT or proof["split"] != "TRAIN"):
                raise ValueError(f"Changed DrivoR target shard {part}")
            source_index, plans = arrays["index"], arrays["plan"]
            for i, token in rows:
                row, index = wanted[token]
                if token in seen or source_index[i] != index or plans.dtype != np.float32:
                    raise ValueError(f"Wrong DrivoR alignment at {token}")
                output[row] = plans[i]
                seen.add(token)
    if seen != set(tokens) or not np.isfinite(output).all():
        raise ValueError("Incomplete or invalid DrivoR targets")
    return output, sha(complete_path)


def attach_fit(out, tokens, indices, source_rows, aux):
    gt = np.asarray(load(TRAIN / "gt.npy")[source_rows], dtype=np.float32)
    teacher, teacher_sha = teacher_rows(tokens, indices)
    menu = select_menu(aux, load_bank())
    label_rows = load(TRAIN / "label_row.npy")[source_rows]
    if (np.any((label_rows < 0) | (label_rows >= 85813))
            or load(V1 / "tokens.npy")[label_rows].astype(str).tolist() != tokens):
        raise ValueError("Static PDM score rows do not match FIT tokens")
    cache = load(V1 / "TRAIN.npy")
    if cache.shape != (85813, 8192, 6):
        raise ValueError("Unexpected frozen v1 cache shape")
    scores = np.asarray(cache[label_rows[:, None], menu], dtype=np.float32)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid FIT candidate score")
    for name, arr in {"gt": gt, "teacher": teacher, "candidate_ids": menu, "scores": scores}.items():
        np.save(out / f"{name}.npy", arr, allow_pickle=False)
    return {"teacher_sha256": teacher_sha, "static_manifest_sha256": sha(V1 / "cache_manifest.json"),
            "static_vocab_sha256": sha(VOCAB)}


def prepare(role, features, plans, output, *, smoke=False, confirmation=None, allowed_chunks=None):
    output = local_output(output)
    if role == "confirm":
        proof = read(confirmation) if confirmation else {}
        if proof.get("status") != "DESIGN_FROZEN_FOR_CONFIRMATION" or not proof.get("weights_sha256"):
            raise ValueError("CONFIRM features require a frozen DESIGN decision")
    tokens, groups, roster_sha = roster(role)
    blocks, observed, plan_sha = feature_blocks(features, plans, tokens, allowed_chunks)
    if smoke and role == "fit":
        tokens = [token for token in tokens if token in observed][:8]
        if not tokens:
            raise ValueError("No completed Edge feature block intersects the preregistered FIT tokens")
    if not tokens or not set(tokens).issubset(observed):
        raise ValueError(f"{role} is missing {len(set(tokens) - observed)} requested feature tokens")
    raw_tokens = load(TRAIN / "token.npy").astype(str)
    raw_rows = {token: i for i, token in enumerate(raw_tokens)}
    source_rows = np.array([raw_rows[token] for token in tokens])
    sessions = load(TRAIN / "session.npy")[source_rows].astype(str)
    if not set(sessions).issubset(groups):
        raise ValueError("Feature roster and TRAIN recording membership differ")
    indices = load(TRAIN / "index.npy")[source_rows]
    aux = np.asarray(load(TRAIN / "aux.npy")[source_rows], dtype=np.float32)
    destination = {token: i for i, token in enumerate(tokens)}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".panel-") as scratch:
        temporary = Path(scratch) / "panel"
        temporary.mkdir()
        z = np.lib.format.open_memmap(temporary / "z.npy", mode="w+", dtype=np.uint16,
                                      shape=(len(tokens), SLOTS, FEATURE_WIDTH))
        query = np.lib.format.open_memmap(temporary / "query.npy", mode="w+", dtype=np.uint16,
                                          shape=(len(tokens), FEATURE_WIDTH))
        for directory, local, _ in blocks:
            rows = [(source, destination[token]) for token, source in local.items() if token in destination]
            if not rows:
                continue
            source, target = np.asarray(rows, dtype=np.int64).T
            if np.any(load(directory / "index.npy")[source] != indices[target]):
                raise ValueError(f"Edge index and past state disagree in {directory}")
            spatial, context = (load(directory / name) for name in ("z.npy", "query.npy"))
            if (spatial.dtype != np.uint16 or context.dtype != np.uint16
                    or spatial.shape[1:] != (SLOTS, FEATURE_WIDTH) or context.shape[1:] != (FEATURE_WIDTH,)):
                raise ValueError(f"Unexpected BF16 storage at {directory}")
            z[target], query[target] = spatial[source], context[source]
        z.flush()
        query.flush()
        del z, query
        for name, array in {"token": np.asarray(tokens), "index": indices, "aux": aux, "session": sessions}.items():
            np.save(temporary / f"{name}.npy", array, allow_pickle=False)
        inputs = attach_fit(temporary, tokens, indices, source_rows, aux) if role == "fit" else {}
        files = {path.name: sha(path) for path in sorted(temporary.glob("*.npy"))}
        proof = {"role": role, "split": "TRAIN", "rows": len(tokens), "smoke": smoke, "files": files,
                 "roster_sha256": roster_sha, "feature_plan_sha256": plan_sha, "inputs": inputs,
                 "feature_blocks": {directory.name: digest for directory, _, digest in blocks}}
        (temporary / "complete.json").write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n")
        temporary.rename(output)
    return proof


def observation_bundle(path, *, train_method=None, device="cpu", verify=True):
    proof = read(path / "complete.json")
    fields = ["z", "query", "aux"]
    if proof["split"] != "TRAIN" or train_method and proof["role"] != "fit":
        raise ValueError("The requested role is not authorized for training")
    if train_method in CANDIDATE_METHODS:
        fields.extend(("candidate_ids", "scores"))
    elif train_method:
        fields.append("gt")
        if train_method == "drivor-v1":
            fields.append("teacher")
    output = {}
    for field in fields:
        file = path / f"{field}.npy"
        if verify and sha(file) != proof["files"][file.name]:
            raise ValueError(f"Changed bound input {file}")
        array = np.array(load(file), copy=True)
        tensor = torch.from_numpy(array)
        if field in ("z", "query"):
            tensor = tensor.view(torch.bfloat16)
        output[field] = tensor.to(device)
    return proof, output


def batch_rows(bundle, rows, bank=None):
    batch = {name: tensor[rows] for name, tensor in bundle.items()}
    if "candidate_ids" in batch:
        batch["poses"] = bank[batch.pop("candidate_ids").long()]
        scores = batch.pop("scores")
        batch["components"], batch["final_scores"] = scores[..., :5], scores[..., 5]
    return batch
