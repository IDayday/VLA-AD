"""Select only the clean paired panel and bind every training label to its scored action."""
from collections import defaultdict
import argparse
from pathlib import Path
import shutil
import uuid

import numpy as np

from features_data import NAVSIM_INDEX, TASK, read_json
from features_pack import receipt_ok, sha, write_json


MENU = TASK / "manifests/score-clean-4096-512"
LABELS = TASK / "results/clean-labels"
V2_NAMES = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound",
            "ego_progress", "driving_direction_compliance", "lane_keeping", "traffic_light_compliance", "history_comfort")
V1_NAMES = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
            "time_to_collision_within_bound", "comfort", "score")
WIDTHS = (384, 1536)


def runtime_path(path):
    root = TASK / "runtime"
    path = Path(path).resolve()
    if path == root or not path.is_relative_to(root) or not path.relative_to(root).parts[0].startswith("clean_actor"):
        raise ValueError("Use a runtime/clean_actor* directory in this task")
    return path


def ref(path):
    return {"path": str(path), "sha256": sha(path)}


def signed(path, expected):
    result = ref(path)
    if result["sha256"] != expected:
        raise ValueError(f"Frozen input SHA mismatch: {path}")
    return result


def cohort(split, metadata, plan):
    path = MENU / f"{split}.npz"
    fields = ["tokens", "indices", "logs", "sessions", "aux"]
    if split == "TRAIN":
        fields += ["gt", "candidate_ids", "menu_origin", "pair_id", "pair_side"]
    with np.load(path, allow_pickle=False) as archive:
        out = {key: archive[key] for key in fields}
    expected = 4096 if split == "TRAIN" else 512
    if len(out["tokens"]) != expected or len(set(out["tokens"])) != expected or len(set(out["indices"])) != expected:
        raise ValueError(f"Invalid clean {split} cohort")
    for idx, token, log, session in zip(out["indices"], out["tokens"], out["logs"], out["sessions"], strict=True):
        source = metadata["rows"][int(idx)]
        if (source["token"], source["log_name"], source["session"], source["population"]) != (token, log, session, split):
            raise ValueError(f"Clean panel identity mismatch for {token}")
    if out["aux"].shape != (expected, 24) or not np.isfinite(out["aux"]).all():
        raise ValueError(f"Invalid auxiliary state for {split}")
    if split == "TRAIN":
        ids = out["candidate_ids"]
        if (out["gt"].shape != (expected, 8, 3) or not np.isfinite(out["gt"]).all()
                or ids.shape != (expected, 64) or (ids < 0).any() or (ids >= 256).any()
                or not np.array_equal(ids[::2], ids[1::2])
                or not np.array_equal(out["pair_id"], np.repeat(np.arange(expected // 2), 2))
                or not np.array_equal(out["pair_side"], np.tile([0, 1], expected // 2))
                or np.any(out["sessions"][::2] == out["sessions"][1::2])
                or np.any(out["menu_origin"][:, :48] > 1)
                or any(len(set(row)) != 64 for row in ids)):
            raise ValueError("Malformed frozen TRAIN pair layout or shared menus")
    out["source"] = signed(path, plan["files_sha256"][path.name])
    return out


def clean_labels(plan, data, metadata):
    path = LABELS / "complete.json"
    info = read_json(path)
    if info["status"] != "complete" or info["menu_plan_sha256"] != sha(MENU / "complete.json"):
        raise ValueError("Label receipt is not attached to this frozen clean menu")
    bank_path = MENU / "BANK.npz"
    sources = {"label_receipt": ref(path), "bank": signed(bank_path, plan["files_sha256"][bank_path.name])}
    with np.load(bank_path, allow_pickle=False) as archive:
        bank = archive["poses"]
        train_indices = set(metadata["indices"]["TRAIN"])
        fit, representatives = archive["fit_indices"], archive["expert_indices"]
        if (bank.shape != (256, 8, 3) or not np.isfinite(bank).all() or archive["interval"].item() != .5
                or not set(fit).issubset(train_indices) or not set(representatives).issubset(fit)
                or not np.array_equal(archive["expert_tokens"],
                                      [metadata["rows"][int(idx)]["token"] for idx in representatives])):
            raise ValueError("Expected the verified TRAIN-only bank")
    output = np.empty((len(data["indices"]), 64, 14), dtype=np.float32)
    for version, names, dest in (("v2", V2_NAMES, slice(0, 8)), ("v1", V1_NAMES, slice(8, 14))):
        key = f"{version}-TRAIN"
        path = LABELS / (key + ".npy")
        sources[key] = signed(path, info["files_sha256"][path.name])
        attrs = info["cohorts"][key]
        metrics = attrs["metric_names"]
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if (arr.shape != (len(data["indices"]), 64, len(metrics)) or not np.isfinite(arr).all()
                or attrs["scenes"] != len(data["indices"]) or attrs["candidates_per_scene"] != 64
                or attrs["max_singleton_delta"] != 0):
            raise ValueError(f"Unverified official label array {path}")
        output[..., dest] = arr[..., [metrics.index(name) for name in names]]
        if version == "v2":
            nc, dac, ttc, ep, ddc, lk, tlc, hc = np.moveaxis(arr[..., [metrics.index(name) for name in V2_NAMES]], -1, 0)
            expected = nc * dac * ddc * tlc * (5 * ep + 5 * ttc + 2 * lk + 2 * hc) / 14
            if not np.array_equal(expected, arr[..., metrics.index("score_no_ec")]):
                raise ValueError("Frozen one_step utility does not match official score_no_ec")
    for item in plan["score_shards"]["TRAIN"]:
        shard_path = MENU / item["name"]
        signed(shard_path, plan["files_sha256"][shard_path.name])
        sl = slice(item["row_start"], item["row_stop"])
        with np.load(shard_path, allow_pickle=False) as shard:
            if (not np.array_equal(shard["tokens"], data["tokens"][sl])
                    or not np.array_equal(shard["candidate_ids"], data["candidate_ids"][sl])):
                raise ValueError(f"Scored menu order differs at {shard_path}")
    return output, bank, sources


def index_ready(root, split, by_index):
    split = root / split
    wanted = set(by_index)
    stamped = []
    plan_path = split / "plan.json"
    if plan_path.is_file():
        plan = read_json(plan_path)
        if plan["tokens"] != 64 or plan["width"] not in WIDTHS:
            raise ValueError(f"Unsupported feature shape in {plan_path}")
        width = plan["width"]
        for item in plan["chunks"]:
            folder = split / item["name"]
            if receipt_ok(folder, item):
                stamped.append((folder, item["count"], folder / "complete.json"))
        source = ref(plan_path)
    else:
        source = ref(split / "complete.json")
        proof = read_json(split / "complete.json")
        width = proof.get("width", 384)
        if width not in WIDTHS:
            raise ValueError("Corpus has an unsupported width")
        stamped.append((split, proof["rows"], split / "complete.json"))
    locations = {}
    receipts = {}
    for folder, count, receipt in stamped:
        ids = np.load(folder / "index.npy", mmap_mode="r", allow_pickle=False)
        if ids.shape != (count,) or ids.dtype != np.int64:
            raise ValueError(f"Invalid global index at {folder}")
        selected = np.flatnonzero(np.isin(ids, list(wanted)))
        if len(selected) == 0:
            continue
        tokens = np.load(folder / "token.npy", mmap_mode="r", allow_pickle=False).astype("U16")
        if tokens.shape != ids.shape:
            raise ValueError(f"Feature token / index axis mismatch at {folder}")
        for offset in selected:
            index = int(ids[offset])
            if index in locations or tokens[offset] != by_index[index]:
                raise ValueError(f"Scene identity or duplicate at {folder}/{offset}")
            locations[index] = (folder, int(offset))
        receipts[str(receipt)] = sha(receipt)
    return locations, width, source, receipts


def choose(data, locations, split, partial, limit):
    mask = np.isin(data["indices"], list(locations))
    if not partial and not mask.all():
        raise ValueError(f"Only {mask.sum()}/{len(mask)} ready for {split}")
    if split == "TRAIN":
        pairs = np.flatnonzero(mask.reshape(-1, 2).all(axis=1))[:limit]
        rows = (pairs[:, None] * 2 + [0, 1]).ravel()
    else:
        rows = np.flatnonzero(mask)[:limit]
    if not len(rows):
        raise ValueError(f"No complete selected {split} rows ready")
    return rows


def materialize(folder, data, rows, locations, width, split):
    folder.mkdir()
    groups = defaultdict(list)
    for dest_row, source_row in enumerate(rows):
        chunk, local = locations[int(data["indices"][source_row])]
        groups[chunk].append((dest_row, local))
    specs = {"z": ((len(rows), 64, width), np.uint16), "mask": ((len(rows), 64), np.bool_),
             "aux": ((len(rows), 24), np.float32)}
    if split == "TRAIN":
        specs["gt"] = ((len(rows), 8, 3), np.float32)
    maps = {key: np.lib.format.open_memmap(folder / f"{key}.npy", mode="w+", dtype=dtype, shape=shape)
            for key, (shape, dtype) in specs.items()}
    for chunk, entries in groups.items():
        dest, source = np.asarray(entries, dtype=np.int64).T
        for key, result in maps.items():
            values = np.load(chunk / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            if values.shape[1:] != result.shape[1:] or values.dtype != result.dtype:
                raise ValueError(f"Feature type/shape drift in {chunk}/{key}.npy")
            result[dest] = values[source]
    for key in ("aux", "gt") if split == "TRAIN" else ("aux",):
        if not np.array_equal(maps[key], data[key][rows]):
            raise ValueError(f"Source feature {key} differs from frozen clean {split}")
    if not maps["mask"][:, :52].any(axis=1).all():
        raise ValueError(f"Missing effective visual slots in {split}")
    for array in maps.values():
        array.flush()
    for output, source in (("index", "indices"), ("token", "tokens"), ("sessions", "sessions")):
        np.save(folder / f"{output}.npy", data[source][rows], allow_pickle=False)
    if split == "TRAIN":
        for key in ("candidate_ids", "pair_id"):
            np.save(folder / f"{key}.npy", data[key][rows], allow_pickle=False)


def assemble(args):
    if args.root.exists():
        raise FileExistsError(args.root)
    plan = read_json(MENU / "complete.json")
    meta = read_json(NAVSIM_INDEX)
    index_source = signed(NAVSIM_INDEX, plan["source_files_sha256"][str(NAVSIM_INDEX)])
    bundles = {}
    for split, limit in (("TRAIN", args.max_pairs), ("TUNE", args.max_tune)):
        data = cohort(split, meta, plan)
        by_index = dict(zip(map(int, data["indices"]), data["tokens"], strict=True))
        locations, width, source, receipts = index_ready(args.features, split, by_index)
        rows = choose(data, locations, split, args.partial, limit)
        bundles[split] = (data, locations, rows, width, source, receipts)
    if len({item[3] for item in bundles.values()}) != 1:
        raise ValueError("TRAIN and TUNE must share the same width")
    training = bundles["TRAIN"][0]
    labels, bank, base_sources = clean_labels(plan, training, meta)
    args.root.parent.mkdir(parents=True, exist_ok=True)
    temp = args.root.with_name(f".{args.root.name}-{uuid.uuid4().hex}")
    temp.mkdir()
    receipt = {"source_index": index_source, "source_menu": ref(MENU / "complete.json"),
               "training_sources": base_sources, "partial": args.partial, "splits": {}}
    try:
        for split, (data, locations, rows, width, source, source_receipts) in bundles.items():
            folder = temp / split
            materialize(folder, data, rows, locations, width, split)
            if split == "TRAIN":
                np.save(folder / "labels.npy", labels[rows], allow_pickle=False)
                np.save(folder / "bank.npy", bank, allow_pickle=False)
            hashes = {path.name: sha(path) for path in sorted(folder.glob("*.npy"))}
            receipt["splits"][split] = {"rows": len(rows), "input_width": width, "source_features": source,
                                       "source_scene_manifest": data["source"], "source_block_receipts": source_receipts,
                                       "files_sha256": hashes}
            print(f"{split} selected {len(rows)} scenes, {width} hidden dimensions", flush=True)
        write_json(temp / "complete.json", receipt)
        temp.rename(args.root)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--max-pairs", type=int)
    p.add_argument("--max-tune", type=int)
    args = p.parse_args()
    args.root = runtime_path(args.root)
    limits = [value for value in (args.max_pairs, args.max_tune) if value is not None]
    if limits and (not args.partial or min(limits) <= 0):
        p.error("Positive limits are available for explicit partial engineering runs")
    assemble(args)


if __name__ == "__main__":
    main()
