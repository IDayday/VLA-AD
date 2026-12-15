"""Compile and score frozen clean-bank commands under two actuator-delay shifts."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import fcntl
from itertools import islice
import multiprocessing
from pathlib import Path
from time import monotonic, sleep

import clean_bank as bank
import clean_bank_score as scorer
from clean_bank import score
from tracking_geometry import activate_runtime, NativeExecution, COARSE_STEPS
import numpy as np


ROOT = bank.TASK / "cache/control_shift"
EVIDENCE = bank.TASK / "evidence/control_shift"
DEFAULT = (0.20, 0.05)
SHIFTS = {"slow-steering": (0.20, 0.20), "slow-longitudinal": (0.50, 0.05)}
BASE_GEOMETRY = bank.TASK / "cache/clean-execution/geometry.npz"
BASE_LABELS = bank.ROOT / "v2.2-TUNE-dev"


def set_controller(simulator, constants):
    """Change only two existing attributes of one simulator's motion model."""
    model = simulator._motion_model
    observed = (model._accel_time_constant, model._steering_angle_time_constant)
    if observed != DEFAULT:
        raise ValueError(f"Native bicycle defaults changed: {observed}")
    model._accel_time_constant, model._steering_angle_time_constant = constants


def geometry():
    begin = monotonic()
    activate_runtime("v2.2", ROOT / "runtime")
    codebook = bank.ROOT / "BANK.npz"
    with np.load(codebook, allow_pickle=False) as archive:
        actions = archive["poses"]
    with np.load(BASE_GEOMETRY, allow_pickle=False) as original:
        np.testing.assert_array_equal(actions, original["poses"])
        speed, accel = original["speed"], original["accel"]
        expected = original["tracked"]
    summary = {"source_default": str(BASE_GEOMETRY), "source_default_sha256": score.digest(BASE_GEOMETRY),
               "codebook_sha256": score.digest(codebook), "native_tau_seconds": list(DEFAULT), "shift_outputs": {}}
    for name, constants in {"default": DEFAULT, **SHIFTS}.items():
        start = monotonic()
        executor = NativeExecution(actions, interval=bank.INTERVAL)
        set_controller(executor.simulator, constants)
        tracked = np.empty_like(expected)
        for i, v in enumerate(speed):
            for j, a in enumerate(accel):
                tracked[i, j] = executor.run(float(v), float(a))[:, COARSE_STEPS]
        if not np.isfinite(tracked).all():
            raise ValueError(f"Nonfinite executed geometry in {name}")
        if name == "default":
            np.testing.assert_array_equal(tracked, expected)
            summary["default_replay_bitwise_equal"] = True
            continue
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        path = folder / "geometry.npz"
        bank.save_npz(path, poses=actions, tracked=tracked, speed=speed, accel=accel)
        document = {"status": "PASS", "name": name, "accel_tau_seconds": constants[0], "steer_tau_seconds": constants[1],
                    "keys": ["poses", "tracked", "speed", "accel"], "tracked_shape": tracked.shape,
                    "interval": bank.INTERVAL, "command_codebook_sha256": summary["codebook_sha256"],
                    "default_geometry_sha256": summary["source_default_sha256"], "geometry_sha256": score.digest(path),
                    "elapsed_seconds": monotonic() - start, "control_shift_source_sha256": score.digest(Path(__file__))}
        score.dump(folder / "geometry.json", document)
        summary["shift_outputs"][name] = document
        print(f"{name}: verified physical grid, {tracked.shape}", flush=True)
    score.dump(EVIDENCE / "geometry.json", dict(summary, elapsed_seconds=monotonic() - begin))


def initialize(shift, split):
    score.initialize("v2.2", split, bank.INTERVAL, ROOT / "runtime")
    with np.load(bank.ROOT / "BANK.npz", allow_pickle=False) as source:
        scorer.poses = source["poses"].astype(np.float64)
    set_controller(score.simulator, SHIFTS[shift])


def checkpoint_blocks(args, order, split, seal):
    items = []
    records = []
    for offset in range(0, len(order), args.block):
        rows = order[offset:offset + args.block]
        tokens = [r[0] for r in rows]
        record = scorer.accepted(args.output, offset, tokens, seal)
        if record is None:
            items.append((offset, rows, tokens))
        else:
            records.append(record)

    def save(item, returned):
        offset, rows, tokens = item
        metrics, stats = returned
        archive, receipt = scorer.paths(args.output, offset)
        bank.save_npz(archive, token=tokens, candidate_ids=np.stack([r[2] for r in rows]), metrics=metrics,
                      metric_names=scorer.V2_FIELDS)
        result = {"tokens": tokens, "seal_sha256": seal, "sha256": score.digest(archive), **stats}
        score.dump(receipt, result)
        records.append(result)
        finished = sum(len(x["tokens"]) for x in records)
        score.dump(args.output / "progress.json", {"tokens": finished, "total": len(order), "shift": args.shift})
        if len(records) % 4 == 0 or finished == len(order):
            print(f"{args.shift} {split}: {finished}/{len(order)} scenes, {args.verify * finished} independent native audits", flush=True)

    if args.workers == 1:
        initialize(args.shift, split)
        for item in items:
            save(item, scorer.score_block(item[1], "v2.2", split, args.verify))
    elif items:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=(args.shift, split)) as pool:
            todo = iter(items)
            pending = {pool.submit(scorer.score_block, item[1], "v2.2", split, args.verify): item
                       for item in islice(todo, 2 * args.workers)}
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    save(pending.pop(future), future.result())
                    item = next(todo, None)
                    if item is not None:
                        pending[pool.submit(scorer.score_block, item[1], "v2.2", split, args.verify)] = item
    return records


def labels(args):
    start = monotonic()
    split = "TRAIN" if args.panel == "TRAIN-pilot" else "TUNE"
    if not 1 <= args.verify <= bank.K or args.workers < 1 or args.block < 1:
        raise ValueError("At least one independent control-shift audit required per scene")
    args.output = ROOT / args.shift / args.panel
    args.output.mkdir(parents=True, exist_ok=True)
    geometry_path = args.output.parent / "geometry.npz"
    geometry_proof = score.read(args.output.parent / "geometry.json")
    if geometry_proof["geometry_sha256"] != score.digest(geometry_path):
        raise ValueError("Changed control-shift geometry")
    panel_path = bank.ROOT / f"{args.panel}.json"
    panel = score.read(panel_path)
    cases, _, manifest = score.population(split, "v2.2")
    choice_file = bank.ROOT / f"{split}-candidates.npz"
    with np.load(choice_file, allow_pickle=False) as source:
        index = {t: i for i, t in enumerate(source["token"].tolist())}
        actions = source["candidate_ids"][[index[t] for t in panel["tokens"]]]
    if panel["split"] != split or len(set(panel["tokens"])) != len(panel["tokens"]) or set(panel["tokens"]) - cases.keys():
        raise ValueError("Changed TRAIN/TUNE control-shift panel")
    order = [(t, cases[t], ids) for t, ids in zip(panel["tokens"], actions, strict=True)]
    if split == "TUNE":
        original = np.load(BASE_LABELS / "candidate_ids.npy", mmap_mode="r", allow_pickle=False)
        token = np.load(BASE_LABELS / "token.npy", allow_pickle=False)
        np.testing.assert_array_equal(original, actions)
        if token.tolist() != panel["tokens"]:
            raise ValueError("Shift and default refer to different TUNE logger IDs")
    identity = {"shift": args.shift, "default_tau_seconds": list(DEFAULT), "new_tau_seconds": list(SHIFTS[args.shift]),
                "split": split, "panel_sha256": score.digest(panel_path), "choice_sha256": score.digest(choice_file),
                "geometry_sha256": geometry_proof["geometry_sha256"], "manifest_sha256": score.digest(manifest),
                "codebook_sha256": score.digest(bank.ROOT / "BANK.npz"), "verify": args.verify, "block": args.block,
                "sources": {p.name: score.digest(p) for p in (Path(__file__), Path(scorer.__file__), Path(score.__file__))}}
    lock_path = args.output / "run.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal_path = args.output / "seal.json"
        if seal_path.is_file() and score.read(seal_path) != identity:
            raise ValueError("Existing shift output binds another code or data identity")
        score.dump(seal_path, identity)
        seal_sha = score.digest(seal_path)
        for attempt in range(3):
            try:
                records = checkpoint_blocks(args, order, split, seal_sha)
                break
            except Exception as error:
                transient = isinstance(error, BrokenProcessPool) or (isinstance(error, OSError) and error.errno in score.IO_ERRORS)
                if not transient or attempt == 2:
                    raise
                print(f"Retrying control shift from accepted blocks after {type(error).__name__}", flush=True)
                sleep(1 + attempt)
        n = len(order)
        fields = scorer.index_output(args.output, order, args.block, "v2.2", seal_sha)
        complete = {"status": "PASS", "coverage": n, "version": "v2.2", "split": split, "shift": args.shift,
                    "candidate_count": bank.K, "metrics": scorer.V2_FIELDS, "files": fields, "seal_sha256": seal_sha,
                    "native_verified": sum(row["native_verified"] for row in records),
                    "max_native_error": max(row["max_abs_error"] for row in records), "elapsed_seconds": monotonic() - start}
        score.dump(args.output / "complete.json", complete)
        score.dump(EVIDENCE / f"{args.shift}-{args.panel}.json", complete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    sub.add_parser("geometry")
    labels_parser = sub.add_parser("labels")
    labels_parser.add_argument("--shift", required=True, choices=tuple(SHIFTS))
    labels_parser.add_argument("--panel", choices=("TRAIN-pilot", "TUNE-dev"), required=True)
    labels_parser.add_argument("--workers", type=int, default=1)
    labels_parser.add_argument("--block", type=int, default=16)
    labels_parser.add_argument("--verify", type=int, default=1)
    parsed = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    geometry() if parsed.phase == "geometry" else labels(parsed)
