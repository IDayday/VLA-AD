"""Exact published ChainFlow 85k inference on the complete local formal benchmarks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys

import chainflow_85k as runner
from chainflow_85k import as_json, atomic_npz, digest, published, read
from chainflow_85k_campaign import environment as runtime_environment, gate
from credit_inertia_formal_data import HARD, frame_window, hard_rows


TASK = runner.TASK
TARGET = runner.CACHE / "targets"
EVIDENCE = TASK / "evidence/chainflow-85k"
NATIVE = TASK / "evidence/native/chainflow-85k"
DEFINITION = {"TEST": (12146, 3, ("v1.1", "v2.2")), "NAVHARD": (5912, 2, ("v2.2",))}
WORLD = 16


def archive(scope):
    return TASK / "runs" / f"chainflow-85k-{scope.lower()}-v1"


def source(scope):
    if scope == "TEST":
        data = read(runner.DATA)
        return runner.DATA, [data["rows"][i] for i in data["indices"]["TEST"]]
    entries = hard_rows()
    return HARD, [entries[case["token"]] for case in read(HARD)["cases"]]


def provenance(scope, manifest, rows):
    train, left = runner.roster("train")
    tune, right = runner.roster("tune")
    authored = [row for row in (*train, *tune) if row["author_split"] == "train"]
    target_sessions = {r["session"] if scope == "TEST" else r["log_name"].rsplit("_", 2)[0] for r in rows}
    intersections = {
        "token": len({r["token"] for r in rows} & {r["token"] for r in authored}),
        "source_recording": len(target_sessions & {r["session"] for r in authored}),
        "log_segment": len({r["log_name"] for r in rows} & {r["log_name"] for r in authored}),
    }
    if len(authored) != 85109 or len(rows) != DEFINITION[scope][0] or any(intersections.values()):
        raise ValueError("Potential public checkpoint training overlap or incomplete target benchmark")
    return {"scope": scope, "author_train_tokens": len(authored), "target_rows": len(rows),
            "target_source_recordings": len(target_sessions), "intersections": intersections,
            "manifest_sha256": digest(manifest), "train_tune_source_sha256": [left, right],
            "source_commit": runner.SOURCE_COMMIT, "checkpoint_sha256": runner.WEIGHT_SHA,
            "internvl_revision": runner.VLM_REVISION, "policy_fixed": True,
            "forecast": {"interval": 0.5, "poses": 8, "seed": 0, "token_noise_seed": 27, "DDIM_steps": 12},
            "camera": list(runner.CAMERAS)}


def current_request(row):
    index, frames = frame_window(row)
    current = frames[-1]
    if index is None or len(frames) != 4:
        raise ValueError("The published agent needs exactly four observed ego frames")
    return index, current


def audit_log(rows):
    from PIL import Image
    import numpy as np

    result = []
    for row in rows:
        index, frame = current_request(row)
        root = Path(row["sensor_root"])
        media, missing = {}, []
        for view in runner.CAMERAS:
            camera = (frame.get("cams") or {}).get(view) or {}
            image = root / camera["data_path"] if camera.get("data_path") else None
            if image is None or not image.is_file():
                missing.append(view)
                continue
            padded = np.r_[np.asarray(camera["sensor2lidar_rotation"]).ravel(),
                           np.asarray(camera["sensor2lidar_translation"]).ravel(),
                           np.asarray(camera["cam_intrinsic"]).ravel()]
            with Image.open(image) as picture:
                if not np.isfinite(padded).all() or len(padded) != 21 or min(picture.size) < 100 or image.parent.name != view:
                    raise ValueError(f"Source camera calibration or channel mismatch at {row['token']}")
            media[view] = str(image)
        if len(media) != len(set(media.values())):
            raise ValueError("A published source camera aliases another view within the request")
        result.append({"token": row["token"], "session": row["session"], "raw_path": row["raw_path"],
                       "frame_index": index, "sensor_root": str(root), "log_name": frame["log_name"],
                       "official_log_name": row["log_name"], "original_or_synthetic": "synthetic" if row.get("synthetic") else "original",
                       "cameras": media, "missing": missing})
    return result


def write_catalog(directory, panel, rows, contract):
    path = directory / f"{panel}.json"
    published(path, as_json(rows))
    catalog = {"inputs": {str(runner.DATA): digest(runner.DATA), str(runner.STAGE2_CONFIG): digest(runner.STAGE2_CONFIG),
                          str(runner.VLM_CONFIG): digest(runner.VLM_CONFIG)}, "provenance": contract,
               "panels": {panel: {"sha256": digest(path), "rows": len(rows)}}}
    published(directory / "PROVENANCE.json", as_json(catalog))
    return catalog["panels"][panel]["sha256"]


def freeze(scope, workers, small=False):
    manifest, original = source(scope)
    contract = provenance(scope, manifest, original)
    if small:
        if scope == "NAVHARD":
            original = [r for kind in (False, True) for r in [x for x in original if x["synthetic"] == kind][:2]]
        else:
            original = original[:4]
    by_source = defaultdict(list)
    for row in original:
        by_source[row["raw_path"]].append(row)
    if workers == 1:
        audited = [row for items in by_source.values() for row in audit_log(items)]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            audited = [row for items in pool.map(audit_log, by_source.values(), chunksize=4) for row in items]
    matched = {row["token"]: row | {"split": scope} for row in audited}
    if len(matched) != len(original):
        raise ValueError("Each formal camera audit must cover one unique row per original request")
    order = [matched[row["token"]] for row in original]
    counts = {}
    for kind in sorted({row["original_or_synthetic"] for row in order}):
        filtered = [row for row in order if row["original_or_synthetic"] == kind]
        counts[kind] = {"rows": len(filtered), "all_four_views": sum(not row["missing"] for row in filtered),
                        "missing_views": dict(Counter(view for row in filtered for view in row["missing"]))}
    absent = [row["token"] for row in order if row["missing"]]
    local = TARGET / scope
    if small:
        if absent:
            raise RuntimeError(f"The small {scope} source camera check has missing required views")
        write_catalog(local / "smoke", scope, order, contract)
        print(f"{scope} audited four current camera inputs per smoke request", flush=True)
        return
    proof = EVIDENCE / f"target-{scope.lower()}-preflight.json"
    if absent:
        published(proof, as_json({"status": "BLOCKED", "provenance": contract, "coverage": counts, "missing_tokens": absent}))
        return
    full = write_catalog(local / "roster", scope, order, contract)
    waves = DEFINITION[scope][1]
    ordered = sorted(order, key=lambda row: (row["raw_path"], row["frame_index"]))
    seals = []
    for wave in range(waves):
        start = len(ordered) * wave // waves
        end = len(ordered) * (wave + 1) // waves
        batch = ordered[start:end]
        cuts = write_catalog(local / f"wave-{wave+1:02d}", scope, batch, contract)
        seals.append({"wave": wave + 1, "rows": len(batch), "roster_sha256": cuts})
    published(proof, as_json({"status": "PASS", "provenance": contract, "coverage": counts,
                               "roster_sha256": full, "waves": seals}))
    print(f"{scope} all {len(order)} original benchmark requests have the exact four required camera views", flush=True)


def phase_context(scope, wave, smoke=False):
    local = TARGET / scope
    if smoke:
        runner.OUTPUT_ROSTER = local / "smoke"
        return local / "smoke-prediction"
    proof = read(EVIDENCE / f"target-{scope.lower()}-preflight.json")
    if proof["status"] != "PASS" or proof["provenance"]["checkpoint_sha256"] != runner.WEIGHT_SHA:
        raise RuntimeError("The complete original four-camera population is required")
    runner.OUTPUT_ROSTER = local / f"wave-{wave:02d}"
    rows, roster_hash = runner.roster(scope)
    if proof["waves"][wave - 1] != {"wave": wave, "rows": len(rows), "roster_sha256": roster_hash}:
        raise ValueError("The fixed independent noise stream roster changed")
    return archive(scope) / f"wave-{wave:02d}"


def launch(scope, wave, smoke):
    gate()
    runner.verify_inputs()
    output = phase_context(scope, wave, smoke)
    command = [sys.executable, "-B"]
    if not smoke:
        command.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={WORLD}"])
    command.extend([str(Path(__file__).resolve()), "rank", "--scope", scope, "--wave", str(wave)])
    if smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=runner.SOURCE, env=runtime_environment(), check=True)
    runner.merge(scope, output, 1 if smoke else WORLD)


def combine(scope):
    import numpy as np

    path = archive(scope)
    runner.OUTPUT_ROSTER = TARGET / scope / "roster"
    source_rows, registered = runner.roster(scope)
    proof_path = EVIDENCE / f"target-{scope.lower()}-preflight.json"
    proof = read(proof_path)
    if proof["status"] != "PASS" or proof["roster_sha256"] != registered:
        raise ValueError("Formal source provenance changed")
    tokens = [row["token"] for row in source_rows]
    positions = {key: i for i, key in enumerate(tokens)}
    poses = np.full((len(tokens), 8, 3), np.nan, dtype=np.float32)
    seen = set()
    receipts = []
    for details in proof["waves"]:
        wave = details["wave"]
        run = path / f"wave-{wave:02d}"
        src = run / "PREDICTIONS.npz"
        record = read(run / "ACCEPTANCE.json")
        if (record["status"], record["tokens"], record["roster_sha256"], record["predictions_sha256"],
                record["source_checkpoint_sha256"], record["source_commit"], record["internvl_revision"]) != (
            "PASS", details["rows"], details["roster_sha256"], digest(src), runner.WEIGHT_SHA, runner.SOURCE_COMMIT,
            runner.VLM_REVISION,
        ):
            raise ValueError(f"Unexpected formal prediction coverage for {scope} wave {wave}")
        with np.load(src, allow_pickle=False) as value:
            native = value["token"].tolist()
            if len(set(native)) != details["rows"] or any(t in seen or t not in positions for t in native):
                raise ValueError("Mixed waves or wrong physical benchmark membership")
            poses[[positions[key] for key in native]] = value["poses"]
            seen.update(native)
        receipts.append(digest(run / "ACCEPTANCE.json"))
    if seen != positions.keys() or not np.isfinite(poses).all():
        raise ValueError("Missing registered benchmark observations")
    result = path / "PREDICTIONS.npz"
    atomic_npz(result, token=np.asarray(tokens), poses=poses, interval=0.5, coordinate_system="ego_relative_x_y_heading")
    published(path / "POLICIES.json", as_json({"policies": [{"name": "chainflow-vla-85k", "path": str(result), "interval": 0.5}]}))
    published(path / "ACCEPTANCE.json", as_json({"status": "PASS", "scope": scope, "rows": len(tokens),
             "predictions_sha256": digest(result), "preflight_sha256": digest(proof_path), "waves": receipts,
             "weights_sha256": runner.WEIGHT_SHA, "versions": list(DEFINITION[scope][2])}))


def native(scope, workers):
    path = archive(scope)
    record = read(path / "ACCEPTANCE.json")
    if (record["status"], record["scope"], record["rows"], record["predictions_sha256"]) != (
            "PASS", scope, DEFINITION[scope][0], digest(path / "PREDICTIONS.npz")):
        raise ValueError("Formal native evaluation requires complete fixed-source predictions")
    receipts = {}
    for version in DEFINITION[scope][2]:
        out = NATIVE / scope / version
        for step in ("seal", "score", "merge"):
            subprocess.run([sys.executable, "-B", str(TASK / "src/native/score_many.py"), step,
                            "--split", scope, "--version", version,
                            "--predictions", str(path / "POLICIES.json"), "--output", str(out),
                            "--workers", str(workers)], cwd=TASK, check=True)
        receipt = out / "summary.json"
        row = read(receipt)
        if row["tokens"] != DEFINITION[scope][0] or row["split"] != scope or row["seal_sha256"] != digest(out / "seal.json"):
            raise ValueError("Native formal scoring did not validate the registered population")
        receipts[version] = {"path": str(receipt), "sha256": digest(receipt)}
    published(NATIVE / scope / "COMPLETE.json", as_json({"status": "PASS", "scope": scope, "rows": record["rows"],
              "prediction_sha256": record["predictions_sha256"], "native": receipts, "weights_sha256": runner.WEIGHT_SHA}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "infer", "rank", "combine", "native"))
    parser.add_argument("--scope", choices=tuple(DEFINITION), required=True)
    parser.add_argument("--wave", type=int, default=1)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (not 1 <= args.wave <= DEFINITION[args.scope][1] or not 1 <= args.workers <= 55 or
            (args.smoke and args.phase not in {"preflight", "infer", "rank"})):
        parser.error("Invalid worker or wave count for a registered scope")
    if args.phase == "preflight":
        freeze(args.scope, args.workers, args.smoke)
    elif args.phase == "infer":
        launch(args.scope, args.wave, args.smoke)
    elif args.phase == "rank":
        if int(os.environ.get("WORLD_SIZE", "1")) != (1 if args.smoke else WORLD):
            raise ValueError("The original formal model requires one inference process per registered card")
        output = phase_context(args.scope, args.wave, args.smoke)
        runner.predict(args.scope, output)
    elif args.phase == "combine":
        combine(args.scope)
    elif args.phase == "native":
        native(args.scope, args.workers)


if __name__ == "__main__":
    main()
