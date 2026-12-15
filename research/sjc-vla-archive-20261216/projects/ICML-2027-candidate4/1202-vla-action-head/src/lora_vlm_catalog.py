"""Build a once-per-log causal image catalog for an expanded TRAIN-only LoRA experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from time import monotonic
import uuid

import numpy as np

from features_data import NAVSIM_INDEX, TASK, read_json
from features_online import RawCases, prompt_and_aux
from lora_vlm_data import json_write, ref, runtime_path, signed


def train_rows():
    metadata = read_json(NAVSIM_INDEX)
    ids = metadata["indices"]["TRAIN"]
    fields = ("token", "session", "log_name", "raw_path", "frame_index", "sensor_root")
    rows = [{"index": int(i), **{key: metadata["rows"][i][key] for key in fields}} for i in ids]
    if (len(rows) != 85813 or len(set(row["token"] for row in rows)) != len(rows)
            or any(metadata["rows"][i]["population"] != "TRAIN" or metadata["rows"][i]["global_index"] != i for i in ids)):
        raise ValueError("Expected the frozen 85,813 TRAIN identity rows")
    return sorted(rows, key=lambda row: (row["raw_path"], row["frame_index"]))


def dense_probe(toks):
    # The reference release uses a shared action vocabulary and an identical index
    # across both versions. Only the TRAIN array and TRAIN v2 blocks are opened.
    from score_pack import PackedDriveSuprim
    from score_training_labels import DRIVESUPRIM_VOCAB_SHA256

    v2_root = TASK / "results/drivesuprim-pack"
    v1_root = TASK / "results/dawam-v1-pack"
    v2 = PackedDriveSuprim(v2_root)
    v1_receipt = read_json(v1_root / "complete.json")
    v1_index = signed(v1_root / "tokens.npy", v1_receipt["files_sha256"]["tokens.npy"])
    v2_index = ref(v2_root / "tokens.npy")
    if v1_index["sha256"] != v2_index["sha256"] or v1_receipt["vocabulary_sha256"] != DRIVESUPRIM_VOCAB_SHA256:
        raise ValueError("Public training label token or action IDs differ")
    v1_train = np.load(v1_root / "TRAIN.npy", mmap_mode="r", allow_pickle=False)
    if v1_train.shape != (85813, 8192, 6) or v1_train.dtype != np.float16:
        raise ValueError("Unexpected TRAIN label shape")
    ids = np.array([0, 15, 73, 255, 1023, 2047, 4095, 8191], dtype=np.int64)
    for token in toks:
        row = v2.by_token[str(token)]
        if row >= 85813:
            raise ValueError("A non-TRAIN token was requested from the public labels")
        labels = np.concatenate((v2.targets_at("TRAIN", row, ids), v1_train[row, ids]), axis=-1)
        if labels.shape != (len(ids), 14) or not ((labels >= 0) & (labels <= 1)).all():
            raise ValueError("Malformed sampled TRAIN component values")
    return {"probed_train_tokens": list(map(str, toks)), "action_ids": ids.tolist(), "index": v2_index,
            "v1_complete": ref(v1_root / "complete.json"), "v2_complete": ref(v2_root / "complete.json"),
            "vocabulary_sha256": DRIVESUPRIM_VOCAB_SHA256, "labels": "external donor-native; TRAIN only"}


def run(args):
    rows = train_rows()
    core = Counter(row["raw_path"] for row in rows)
    sessions = Counter(row["session"] for row in rows)
    stat = {"full_train_scenes": len(rows), "full_train_logs": len(core), "full_train_sessions": len(sessions),
            "largest_session": max(sessions.values()), "source_log_bytes": sum(Path(path).stat().st_size for path in core),
            "full_epoch_pairs": len(rows) // 2, "full_epoch_singletons": len(rows) % 2}
    if args.plan_only:
        print(json.dumps(stat))
        return
    root = runtime_path(args.root)
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    temp = root.with_name(f".{root.name}.{uuid.uuid4().hex}")
    temp.mkdir()
    try:
        selected = rows if args.limit is None else rows[:args.limit]
        raw = RawCases(max_logs=1)
        auxes = []
        targets = []
        offsets = []
        started = monotonic()
        with (temp / "observations.jsonl").open("xb") as handle:
            for row in selected:
                case, gt = raw.one(row, supervised=True)
                _, aux = prompt_and_aux(case)
                if not Path(case["images"][0]).is_file():
                    raise ValueError(f"Missing raw causal front camera at {case['token']}")
                offsets.append(handle.tell())
                handle.write((json.dumps(case, default=lambda x: x.tolist(), allow_nan=False, separators=(",", ":")) + "\n").encode())
                auxes.append(aux)
                targets.append(gt)
        np.savez(temp / "index.npz", indices=[row["index"] for row in selected], tokens=[row["token"] for row in selected],
                 logs=[row["log_name"] for row in selected], sessions=[row["session"] for row in selected],
                 aux=np.stack(auxes), offsets=np.asarray(offsets, dtype=np.int64))
        np.save(temp / "TRAIN-gt.npy", np.stack(targets), allow_pickle=False)
        with (temp / "observations.jsonl").open("rb") as handle:
            for j in {0, len(selected) - 1}:
                handle.seek(offsets[j])
                case = json.loads(handle.readline())
                if case["token"] != selected[j]["token"] or not np.array_equal(prompt_and_aux(case)[1], auxes[j]):
                    raise ValueError("Catalog output no longer reconstructs the original causal condition")
        stat.update(catalog_scenes=len(selected), catalog_logs=len({row["raw_path"] for row in selected}),
                    engineering=args.limit is not None, source_index=ref(NAVSIM_INDEX),
                    catalog_hashes={path.name: ref(path)["sha256"] for path in sorted(temp.iterdir())},
                    seconds=monotonic() - started)
        if args.probe_dense:
            stat["external_train_probe"] = dense_probe([selected[j]["token"] for j in sorted({0, len(selected) - 1})])
        json_write(temp / "complete.json", stat)
        temp.rename(root)
        print(json.dumps(stat))
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int, choices=range(1, 9), metavar="[1..8]")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--probe-dense", action="store_true")
    args = parser.parse_args()
    if not args.plan_only and args.root is None:
        parser.error("Use --root for catalog output or --plan-only for coverage")
    run(args)


if __name__ == "__main__":
    main()
