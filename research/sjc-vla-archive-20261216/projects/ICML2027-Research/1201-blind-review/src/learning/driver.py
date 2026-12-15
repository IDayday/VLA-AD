"""Produce and freeze choices from public confirmation packets only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
import sys

import numpy as np

from packets import FRESH, IN, LOCK, OUT, ROOT, ROSTER, STUDY, digest, fresh_paths, fresh_public, load, old_pairs, require, save, valid_truth

sys.path.append(str(STUDY / "src"))
from model import BUDGETS, METHODS, SEEDS, labels_at, predict_student, prepared_test, prepared_train, progress_sets, randomized_orders, rank_slots, scene_order, standardization, stats

PROTOCOL = IN / "PROTOCOL_LOCK.json"
PREDICT = OUT / "blind-predictions.json"
COVERAGE = OUT / "training-coverage.json"
NUMERICAL = OUT / "blind-numerical.npz"
JOB_ID = "dlcapsaa397jh5ti"


def sources():
    return [IN / "PROTOCOL.md", IN / "old35/ACCEPTED.json", ROSTER,
            *(ROOT / "src/learning" / f for f in ["driver.py", "packets.py", "model.py", "evaluate.py", "endpoints.py", "reproduce.py"]),
            *(STUDY / "src" / f for f in ["acquisition.py", "acquisition_api.py", "hug_geometry.py", "dlc_scope.py"])]


def version():
    return {str(Path(os.path.relpath(p, ROOT))): digest(p) for p in sources()}


def runtime(stage):
    from dlc_scope import require as verify_node

    job, host = verify_node()
    require(job == JOB_ID, "Formal CPU job is confined to the exact admitted DLC JobId")
    expected = load(PROTOCOL)
    require(expected["status"] == "accepted" and expected["sources_sha256"] == version(), "Frozen protocol or code changed")
    return {"job": job, "host": host, "pool_task": os.environ.get("COMPUTE_POOL_TASK_ID"), "stage": stage,
            "protocol_sha256": digest(PROTOCOL)}


def save_npz(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".npz") as tmp:
        np.savez_compressed(tmp.name, **kwargs)
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            with np.load(path, allow_pickle=False) as old:
                require(set(old.files) == set(kwargs) and all(np.array_equal(old[k], v) for k, v in kwargs.items()),
                        f"Frozen array content differs: {path}")


def try_make_public_bundle():
    roster = load(ROSTER)
    train, tr_pub = fresh_public("train", roster)
    test, te_pub = fresh_public("test", roster)
    tr_targets, tr_truth = fresh_paths("truth", "train", roster)
    old = old_pairs()
    old.extend((p, valid_truth(load(tr_targets[p["id"]][0]), p, sha)) for p, sha in train)
    seen = {p["recording"] for p, y in old}
    held = {p["recording"] for p, sha in test}
    require(len(old) == 90 and len(test) == 67 and len(seen) == 13 and len(held) == 33 and not seen & held,
            "Train/confirmation recording separation or denominator failed")
    require(seen == set(roster["training_recordings"]) and not set(roster["old_reference_ids"]).intersection(p["id"] for p, _ in old + test),
            "The historical references have no place in training or testing")
    receipts = {str(p.relative_to(ROOT)): digest(p) for p in [tr_pub, te_pub, tr_truth, IN / "old35/ACCEPTED.json", ROSTER]}
    return sorted(old, key=lambda pair: pair[0]["id"]), [p for p, sha in test], te_pub, receipts


def compute(train, test, workers, smoke=False):
    start = monotonic()
    y = np.stack([ys for _, ys in train])
    recordings = [p["recording"] for p, _ in train]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        a = list(pool.map(prepared_train, train, chunksize=1))
        b = list(pool.map(prepared_test, test, chunksize=1))
    print(f"public geometry {len(a) + len(b)} cases in {monotonic()-start:.2f} s", flush=True)
    train_features = np.stack([r["feat"] for r in a])
    train_progress = np.stack([r["progress"] for r in a])
    train_mask = np.stack([r["mask"] for r in a])
    test_features, initial, progress, canonical = map(np.stack, zip(*b))
    center, scale = standardization(train_features, train_mask)
    x, test_x = (train_features - center) / scale, (test_features - center) / scale
    seeds = SEEDS[:2] if smoke else SEEDS
    budgets = (12, 24, 36) if smoke else BUDGETS
    mode = [f"{name}_{budget}" for budget in budgets for name in METHODS] + ["zero_paid", "full_supervision", "best_fixed"]
    predictions, risk_tables, audit = {}, {}, {}
    arrays = {"train_features": train_features, "train_progress": train_progress, "train_canonical": train_mask, "train_truth": y,
              "test_features": test_features, "test_progress": progress, "test_initial": initial, "test_canonical": canonical,
              "seeds": np.asarray(seeds), "budgets": np.asarray(budgets)}
    for name in mode:
        predictions[name], risk_tables[name], audit[name] = [], [], []
    order_rows = []
    for seed in seeds:
        order = scene_order(recordings, seed)
        order_rows.append(order)
        spread = randomized_orders(a, seed)
        for budget in budgets:
            for method in METHODS:
                key = f"{method}_{budget}"
                labels, origin = labels_at(a, y, order, method, budget, spread)
                picks, risks = predict_student(x, labels, test_x, initial, progress, canonical)
                predictions[key].append(picks)
                risk_tables[key].append(risks)
                audit[key].append(stats(labels, origin, y, train_mask))
                for typ, values in [("labels", labels), ("origins", origin)]:
                    arrays.setdefault(f"{typ}__{key}", []).append(values)
            key, match = f"joint_gbs_{budget}", f"joint_paid_only_{budget}"
            require(np.array_equal(arrays[f"origins__{key}"][-1] == 1, arrays[f"origins__{match}"][-1] == 1), "Matched paid-only purchase mask changed")
    for method in ["zero_paid", "full_supervision"]:
        labels, origin = labels_at(a, y, order_rows[0], method, 0)
        picks, risks = predict_student(x, labels, test_x, initial, progress, canonical)
        predictions[method].append(picks)
        risk_tables[method].append(risks)
        audit[method].append(stats(labels, origin, y, train_mask))
        arrays[f"labels__{method}"] = [labels]
        arrays[f"origins__{method}"] = [origin]
    fixed_order = np.lexsort((np.arange(10), -train_progress.mean(axis=0), y.mean(axis=(0, 1))))
    fixed = int(fixed_order[0])
    predictions["best_fixed"].append(np.repeat(fixed, len(test)))
    feasible, effective = progress_sets(progress, canonical)
    restricted = {key: [rank_slots(risk, progress, effective) for risk in risk_tables[key]] for key in mode if risk_tables[key]}
    restricted["best_fixed"] = [fixed_order[effective[:, fixed_order].argmax(axis=1)]]
    arrays["test_feasible"] = feasible
    arrays["fixed_order"] = fixed_order
    arrays["best_fixed"] = np.asarray(fixed)
    arrays["orders"] = np.stack(order_rows)
    # Numeric recording codes retain grouping but reveal no recording identifiers.
    for split, rows in [("train", [p for p, _ in train]), ("test", test)]:
        rec = {label: i for i, label in enumerate(dict.fromkeys(p["recording"] for p in rows))}
        arrays[f"{split}_recordings"] = np.asarray([rec[p["recording"]] for p in rows], dtype=np.int16)
        arrays[f"{split}_paths"] = np.asarray([p["local_paths"] for p in rows])
        arrays[f"{split}_disp"] = np.asarray([p["displacement"] for p in rows])
        arrays[f"{split}_eligible"] = np.asarray([p["eligible"] for p in rows])
        arrays[f"{split}_aliases"] = np.asarray([p["aliases"] for p in rows], dtype=np.int8)
    arrays.update({f"picks__{name}": np.stack(predictions[name]).astype(np.int8) for name in mode})
    arrays.update({f"restricted__{name}": np.stack(restricted[name]).astype(np.int8) for name in mode})
    info = {"modes": mode, "seeds": list(seeds), "budgets": list(budgets), "fixed_original_slot": fixed,
            "train_cases": len(train), "test_cases": len(test), "train_recordings": len(set(recordings)),
            "test_recordings": len(set(p["recording"] for p in test)), "method_audits": audit,
            "incompatible_training_public_support_ids": [p["id"] for (p, _), q in zip(train, a) if not q["consistent"]],
            "minimum_initial_certificates_train": int(min((q["initial"][:, q["mask"]] >= 0).sum() for q in a)),
            "initial_certificates_test": int(((initial >= 0) & canonical[:, None, :]).sum()),
            "geometry_shape_classes_train": [p["geometry_classes"] for p in a]}
    rows = []
    for i, p in enumerate(test):
        rows.append({"id": p["id"], "recording": p["recording"], "slot_names": p["slot_names"],
                     "choices": {key: [int(q[i]) for q in predictions[key]] for key in mode},
                     "progress_feasible_slots": np.flatnonzero(feasible[i]).tolist(),
                     "progress_restricted_choices": {key: [int(q[i]) for q in restricted[key]] for key in mode},
                     "mean_failure_probabilities": {key: [q[i].mean(axis=0).tolist() for q in risk_tables[key]] for key in mode if risk_tables[key]}})
    return arrays, info, rows


def main(options):
    if options.mode == "protocol-lock":
        save(PROTOCOL, {"status": "accepted", "sources_sha256": version(), "budget_main": 768, "fit_seeds": list(SEEDS)})
        return
    if options.mode == "smoke":
        train = old_pairs(smoke=True)
        data, audit, rows = compute(train, [p for p, _ in train], 1, smoke=True)
        save(ROOT / "logs/learning/dsw-smoke.json", {"status": "accepted", "sample_scope": "two old development packets",
                                                     "audit": audit, "prediction_rows": len(rows)})
        print("DSW smoke accepted on two old source anchors", flush=True)
        return
    run = runtime("fit-blind")
    train, test, receipt, hashes = try_make_public_bundle()
    print(f"fit-blind {run['job']} {len(train)} train, {len(test)} test-public", flush=True)
    arrays, info, rows = compute(train, test, options.workers)
    require(len(rows) == len({r["id"] for r in rows}) == 67
            and all(len(r["choices"]) == len(r["progress_restricted_choices"]) == 18 for r in rows), "Incomplete blind selections")
    save_npz(NUMERICAL, **arrays)
    save(COVERAGE, {**info, "inputs_sha256": hashes})
    save(PREDICT, {"schema_version": 1, "n": len(rows), "seeds": list(SEEDS), "methods": info["modes"],
                   "runtime": run, "inputs_sha256": hashes, "rows": rows})
    save(LOCK, {"status": "accepted", "fresh_test_public_sha256": digest(receipt),
                "fresh_test_prediction_file": str(PREDICT.relative_to(ROOT)), "fresh_test_prediction_sha256": digest(PREDICT),
                "n": 67, "recordings": 33, "protocol_sha256": digest(PROTOCOL),
                "frozen_arrays_sha256": digest(NUMERICAL), "training_coverage_sha256": digest(COVERAGE)})
    print("PREDICTIONS_LOCK accepted 67/67", digest(LOCK), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["protocol-lock", "smoke", "fit-blind"])
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args())
