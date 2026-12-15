"""Replay and intervene on visual conditions in a frozen TUNE paired cohort."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
from time import monotonic
import uuid

import numpy as np
import torch

from features_data import NAVSIM_INDEX, TASK, read_json
from features_pack import receipt_ok, sha, write_json


PAIR_DATA = TASK / "results/command-swap-pilot/pair-data.npz"
PILOT_CORPUS = TASK / "runtime/corpus-pilot"
PILOT_RUNS = TASK / "runs/pilot-v1"
CONDITIONS = ("Is_es", "It_es", "It_et", "Is_et", "Is_mean", "It_mean")
MODES = ("factual", "vision_swap", "shared_ego")


def runtime_path(path):
    runtime = TASK / "runtime"
    path = Path(path).resolve()
    if path == runtime or not path.is_relative_to(runtime) or not path.relative_to(runtime).parts[0].startswith("vision_swap"):
        raise ValueError("Use a task-local runtime/vision_swap* path")
    return path


def path_ref(path):
    return {"path": str(path), "sha256": sha(path)}


class ObservationSource:
    def __init__(self, corpus, targets):
        self.corpus = corpus
        self.base = corpus / "TUNE"
        self.layout = self.base / "plan.json"
        self.locations = {}
        if self.layout.is_file():
            self.plan = read_json(self.layout)
            self.width = self.plan["width"]
            evidence = {}
            for item in self.plan["chunks"]:
                folder = self.base / item["name"]
                if not receipt_ok(folder, item):
                    continue
                tokens = np.load(folder / "token.npy", mmap_mode="r", allow_pickle=False).astype("U16")
                indices = np.load(folder / "index.npy", mmap_mode="r", allow_pickle=False)
                selected = np.flatnonzero(np.isin(tokens, targets))
                if len(selected):
                    evidence[str(folder / "complete.json")] = sha(folder / "complete.json")
                for offset in selected:
                    self.add(str(tokens[offset]), folder, int(offset), int(indices[offset]))
            self.proof, self.source_type = path_ref(self.layout), "feature_chunks"
            self.block_receipts = evidence
        else:
            manifest = self.base / "complete.json"
            self.plan = read_json(manifest)
            self.width = self.plan["width"]
            tokens = np.load(self.base / "token.npy", mmap_mode="r", allow_pickle=False).astype("U16")
            indices = np.load(self.base / "index.npy", mmap_mode="r", allow_pickle=False)
            self.rows = len(tokens)
            for offset in np.flatnonzero(np.isin(tokens, targets)):
                self.add(str(tokens[offset]), self.base, int(offset), int(indices[offset]))
            self.proof, self.source_type = path_ref(manifest), "corpus"
            self.block_receipts = {}
        if set(self.locations) != set(map(str, targets)) or self.width not in (384, 1536):
            raise ValueError("Missing requested frozen TUNE tokens or inconsistent feature width")
        metadata = read_json(NAVSIM_INDEX)
        for token, (_, _, index) in self.locations.items():
            row = metadata["rows"][index]
            if row["token"] != token or row["population"] != "TUNE":
                raise ValueError(f"TUNE feature identity mismatch for {token}")

    def add(self, token, folder, offset, index):
        if token in self.locations:
            raise ValueError(f"Duplicate TUNE token {token}")
        self.locations[token] = (folder, offset, index)

    def arrays(self, folder):
        packed, mask, aux = (np.load(folder / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                             for key in ("z", "mask", "aux"))
        if (packed.shape[1:] != (64, self.width) or packed.dtype != np.uint16
                or mask.shape != (len(packed), 64) or mask.dtype != np.bool_
                or aux.shape != (len(packed), 24) or aux.dtype != np.float32):
            raise ValueError(f"Invalid observation arrays at {folder}")
        return packed, mask, aux

    def gather(self, targets):
        result = [np.empty((len(targets), 64, self.width), dtype=np.uint16),
                  np.empty((len(targets), 64), dtype=np.bool_),
                  np.empty((len(targets), 24), dtype=np.float32)]
        by_file = defaultdict(list)
        for i, token in enumerate(targets):
            folder, offset, _ = self.locations[str(token)]
            by_file[folder].append((i, offset))
        for folder, wanted in by_file.items():
            out, loc = np.asarray(wanted).T
            for data, arr in zip(result, self.arrays(folder), strict=True):
                data[out] = arr[loc]
        return result

    def legacy_batches(self, targets, batch_size):
        if self.source_type != "corpus":
            return
        full = self.arrays(self.base)
        groups = defaultdict(list)
        for i, token in enumerate(targets):
            row = self.locations[str(token)][1]
            groups[row // batch_size].append((i, row % batch_size))
        for batch, mapping in sorted(groups.items()):
            sl = slice(batch * batch_size, (batch + 1) * batch_size)
            indices, offsets = np.asarray(mapping, dtype=np.int64).T
            yield [np.array(arr[sl], copy=True) for arr in full], indices, offsets

    def selected_batches(self, targets, batch_size, packed):
        for start in range(0, len(targets), batch_size):
            sl = slice(start, start + batch_size)
            inputs = [np.array(values[sl], copy=True) for values in packed]
            rows = np.arange(start, start + len(inputs[0]))
            yield inputs, rows, np.arange(len(rows))

    def metadata(self):
        return {"source": self.proof, "source_type": self.source_type, "width": self.width,
                "relevant_block_receipts": self.block_receipts}


def load_actor(path):
    package = torch.load(path, map_location="cpu", weights_only=True)
    spec = dict(package["spec"])
    if package["architecture"] == "direct_actor":
        from direct_actor import DirectActor

        if spec.get("input_width", 384) == 384:
            spec.pop("input_width", None)
            model = DirectActor(**spec)
        else:
            from torch import nn

            width = spec.pop("input_width")
            model = DirectActor(**spec)
            model.image = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, model.width))
    elif package["architecture"] == "clean_direct_actor":
        from clean_actor import CleanDirectActor

        model = CleanDirectActor(**spec)
    else:
        raise ValueError(f"Unknown direct-actor checkpoint type: {path}")
    model.load_state_dict(package["state_dict"], strict=True)
    return model, package


@torch.inference_mode()
def forward(model, inputs, device, use_amp):
    z, mask, aux = (torch.from_numpy(arr).to(device) for arr in inputs)
    with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.bfloat16):
        result = model(z.view(torch.bfloat16).float(), mask, aux)
    return result.float().cpu().numpy()


def predictions(model, source, targets, packed, device, amp, batch_size, legacy_batches):
    shape = (len(targets), 8, 3)
    all_poses = {mode: np.empty(shape, dtype=np.float32) for mode in MODES}
    batches = (source.legacy_batches(targets, batch_size)
               if legacy_batches else source.selected_batches(targets, batch_size, packed))
    for x, indices, rows in batches:
        all_poses["factual"][indices] = forward(model, x, device, amp)[rows]
        donor = indices ^ 1
        altered = [x[0].copy(), x[1].copy(), x[2]]
        altered[0][rows], altered[1][rows] = packed[0][donor], packed[1][donor]
        all_poses["vision_swap"][indices] = forward(model, altered, device, amp)[rows]
        mean_ego = x[2].copy()
        mean_ego[rows] = (packed[2][indices] + packed[2][donor]) * np.float32(.5)
        all_poses["shared_ego"][indices] = forward(model, [x[0], x[1], mean_ego], device, amp)[rows]
    p = all_poses
    return np.stack((p["factual"][::2], p["vision_swap"][::2], p["factual"][1::2],
                     p["vision_swap"][1::2], p["shared_ego"][::2], p["shared_ego"][1::2]), axis=1)


def factual_comparison(poses, targets, archived):
    factual = poses[:, [0, 2]].reshape(-1, 8, 3)
    prior = np.asarray([archived[str(token)] for token in targets], dtype=np.float32)
    if prior.shape != factual.shape:
        raise ValueError("Saved factual prediction shape mismatch")
    delta = factual.astype(np.float64) - prior
    yaw = abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2])))
    xy = np.linalg.norm(delta[..., :2], axis=-1)
    return [
        {"token": str(token), "max_waypoint_xy_m": float(distance.max()),
         "max_yaw_rad": float(angle.max()), "exact": bool(np.array_equal(first, second))}
        for token, distance, angle, first, second in zip(targets, xy, yaw, factual, prior, strict=True)
    ]


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    started = monotonic()
    with np.load(args.pairs, allow_pickle=False) as file:
        pairs = {key: file[key] for key in ("tokens", "aux", "sessions", "indices", "match_distance", "models")}
    models = list(map(str, pairs.pop("models"))) if not args.models else args.models
    subset = {key: array[:args.limit] for key, array in pairs.items()}
    targets = subset["tokens"].ravel()
    if (not len(targets) or len(targets) != len(set(targets)) or len(models) != len(set(models))
            or len(pairs["tokens"]) != 512 or not (subset["sessions"][:, 0] != subset["sessions"][:, 1]).all()):
        raise ValueError("Expected the frozen, unique 512-pair TUNE cohort")
    source = ObservationSource(args.corpus, targets)
    legacy = args.corpus == PILOT_CORPUS and not args.selected_batch_only
    if legacy and not np.array_equal([source.locations[token][1] for token in targets], subset["indices"].ravel()):
        raise ValueError("Pair-local corpus row indices changed")
    packed = source.gather(targets)
    if not np.array_equal(packed[2], subset["aux"].reshape(-1, 24)):
        raise ValueError("Matched pair observed ego states differ from the frozen record")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    info = {}
    by_model = []
    for label in models:
        path = args.runs / label
        checkpoint, archive = path / "weights.pt", path / "TUNE-plans.json"
        model, package = load_actor(checkpoint)
        expected_width = package["spec"].get("input_width", 384)
        if expected_width != source.width:
            raise ValueError(f"Checkpoint / visual width mismatch for {label}")
        config = read_json(path / "design.json")
        amp = package.get("inference_amp", not config.get("config", {}).get("no_amp", False))
        if args.no_amp:
            amp = False
        model.to(device).eval().requires_grad_(False)
        start = monotonic()
        values = predictions(model, source, targets, packed, device, amp, args.batch_size, legacy)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite pose for {label}")
        comparison = factual_comparison(values, targets, read_json(archive))
        maxima = {key: max(case[key] for case in comparison) for key in ("max_waypoint_xy_m", "max_yaw_rad")}
        ego_only = bool(package["spec"].get("ego_only", False))
        same = {key: bool(np.array_equal(values[:, left], values[:, right]))
                for key, left, right in (("es", 0, 1), ("et", 2, 3), ("mean", 4, 5))}
        if ego_only and not all(same.values()):
            raise ValueError(f"Ego-only strict invariance failed for {label}")
        info[label] = {**maxima, "factual_exact_rows": sum(item["exact"] for item in comparison),
                       "checkpoint": path_ref(checkpoint), "archived_factual": path_ref(archive),
                       "factual_per_scene": comparison, "inference_amp": amp, "ego_only": ego_only,
                       "same_ego_pose_exact": same, "seconds": monotonic() - start}
        by_model.append(values)
        print(label, maxima, "exact", info[label]["factual_exact_rows"], len(comparison), flush=True)

    values = np.stack(by_model, axis=1)
    diagnosed = all(arm["max_waypoint_xy_m"] <= args.xy_tolerance and arm["max_yaw_rad"] <= args.yaw_tolerance
                    for arm in info.values())
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_name(f".{args.out.name}-{uuid.uuid4().hex}")
    tmp.mkdir()
    try:
        menus = np.repeat(values.reshape(len(values), len(models) * len(CONDITIONS), 8, 3), 2, axis=0)
        ids = np.broadcast_to(np.arange(menus.shape[1], dtype=np.int64), menus.shape[:2])
        np.savez(tmp / "menus.npz", tokens=targets.astype("U16"), candidate_ids=ids, poses=menus)
        np.savez(tmp / "pair-data.npz", **subset, models=models, conditions=CONDITIONS)
        write_json(tmp / "prediction.json", {
            "status": "PASS_FACTUAL_PARITY" if diagnosed else "FACTUAL_PARITY_FAILED",
            "pair_count": len(values), "pair_input": path_ref(args.pairs), "observations": source.metadata(),
            "models": info, "model_order": models, "conditions": list(CONDITIONS), "legacy_batches": legacy,
            "torch": str(torch.__version__), "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
            "batch_size": args.batch_size, "xy_tolerance_m": args.xy_tolerance, "yaw_tolerance_rad": args.yaw_tolerance,
            "seconds": monotonic() - started, "menus_sha256": sha(tmp / "menus.npz"),
        })
        tmp.rename(args.out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    if not diagnosed:
        raise SystemExit("Factual trajectory parity failed. The diagnostic logs were saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PAIR_DATA)
    parser.add_argument("--corpus", type=Path, default=PILOT_CORPUS)
    parser.add_argument("--runs", type=Path, default=PILOT_RUNS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--selected-batch-only", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--xy-tolerance", type=float, default=1e-4)
    parser.add_argument("--yaw-tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    args.corpus, args.runs = args.corpus.resolve(), args.runs.resolve()
    args.out = runtime_path(args.out)
    if args.batch_size < 1 or (args.limit is not None and not 1 <= args.limit <= 512):
        parser.error("Invalid TUNE pair limit or inference batch")
    run(args)


if __name__ == "__main__":
    main()
