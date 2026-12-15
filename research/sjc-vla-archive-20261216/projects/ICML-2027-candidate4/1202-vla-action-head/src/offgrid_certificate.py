"""Independently check saved TRAIN infeasibility certificates without an LP solver."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from alpasim_contract import digest, read, write
from clean_actor_data import LABELS, MENU, cohort
from direct_actor import coordinates as actor_coordinates
from features_data import NAVSIM_INDEX, TASK


CERTS = TASK / "results/physical-preference-feasibility"
THRESHOLD = .15
POSITIVE = 1e-5
MAX_SPEED = 38.0
ROUNDING_PAD = 2e-5


def offgrid_path(path, folder):
    path, root = Path(path).resolve(), TASK / folder
    if not path.is_relative_to(root) or path == root or not path.relative_to(root).parts[0].startswith("offgrid"):
        raise ValueError(f"Choose {folder}/offgrid* under this task")
    return path


def records(path):
    with path.open() as data:
        for line in data:
            yield json.loads(line)


def embed(poses):
    poses = np.asarray(poses, dtype=np.float64)
    x, y, heading = np.moveaxis(poses, -1, 0)
    xyh = np.stack((x * .2, y * .5, np.sin(heading) * 1.5, (np.cos(heading) - 1) * 1.5), axis=-1)
    return xyh.reshape(*poses.shape[:-2], 32) / np.sqrt(8)


def embed_actor(poses):
    with torch.inference_mode():
        values = actor_coordinates(torch.from_numpy(np.array(poses, copy=True)))
    return values.numpy().astype(np.float64)


def physical_limits():
    times = np.linspace(.5, 4., 8)
    xmax, ymax = MAX_SPEED * times / 5, MAX_SPEED * times / 2
    lower = np.concatenate([[-x, -y, -1.5, -3] for x, y in zip(xmax, ymax, strict=True)])
    upper = np.concatenate([[x, y, 1.5, 0] for x, y in zip(xmax, ymax, strict=True)])
    return lower / np.sqrt(8), upper / np.sqrt(8)


def normals_and_thresholds(points, a, b):
    upper, lower = points[a], points[b]
    relative = upper - lower
    length = np.linalg.norm(relative, axis=-1)
    if np.any(length <= 1e-9):
        raise ValueError("A certificate contains a degenerate geometric edge")
    normal = relative / length[:, None]
    # Squared-distance form of the divisor-normalized Voronoi comparison.
    limit = (np.einsum("ij,ij->i", upper, upper) - np.einsum("ij,ij->i", lower, lower)) / (2 * length)
    return normal, limit


def lower_bound(points, a, b, weight, limits):
    matrix, rhs = normals_and_thresholds(points, a, b)
    low, high = limits
    coefficients = matrix.T @ weight
    extreme = np.where(coefficients >= 0, high, low)
    return float(weight @ rhs - coefficients @ extreme)


def known_point(points, q, point, low, high, *, winner=None):
    a, b = np.triu_indices(len(q), 1)
    gap = q[a] - q[b]
    keep = np.abs(gap) >= THRESHOLD
    if winner is not None:
        keep &= (a == winner) | (b == winner)
    a, b, gap = a[keep], b[keep], gap[keep]
    oriented_a, oriented_b = np.where(gap > 0, a, b), np.where(gap > 0, b, a)
    valid = np.linalg.norm(points[oriented_a] - points[oriented_b], axis=1) > 1e-9
    matrix, bounds = normals_and_thresholds(points, oriented_a[valid], oriented_b[valid])
    in_box = bool(np.all((low <= point) & (point <= high)))
    min_margin = float(np.min(matrix @ point - bounds)) if len(matrix) else None
    return {"in_box": in_box, "edges": len(matrix), "min_margin": min_margin}


def quantiles(values):
    if not len(values):
        return None
    return dict(zip(("min", "p10", "median", "p90", "max"), np.quantile(values, [0, .1, .5, .9, 1]).tolist(), strict=True))


def main(args):
    start = monotonic()
    output = offgrid_path(args.output, "records")
    if output.exists():
        raise FileExistsError(output)
    root = args.input.resolve(strict=True)
    if not root.is_relative_to(TASK / "results"):
        raise ValueError("Use the existing TRAIN feasibility audit under this task")
    summary = read(root / "summary.json")
    if (summary["split"], summary["threshold"], summary["speed_ceiling_mps"]) != ("TRAIN", THRESHOLD, MAX_SPEED):
        raise ValueError("Unexpected source feasibility experiment")
    proofs_path = root / "certificates.jsonl"
    if digest(proofs_path) != summary["certificates_sha256"]:
        raise ValueError("Unregistered certificate bytes")
    plan = read(MENU / "complete.json")
    original = cohort("TRAIN", read(NAVSIM_INDEX), plan)
    bank_path = MENU / "BANK.npz"
    if digest(bank_path) != plan["files_sha256"][bank_path.name]:
        raise ValueError("Changed TRAIN action vocabulary")
    with np.load(bank_path, allow_pickle=False) as source:
        bank = source["poses"]
    key = "v1-TRAIN"
    source_scores = LABELS / f"{key}.npy"
    labels = read(LABELS / "complete.json")
    if (labels["menu_plan_sha256"] != digest(MENU / "complete.json")
            or labels["files_sha256"][source_scores.name] != digest(source_scores)
            or labels["cohorts"][key]["max_singleton_delta"] != 0):
        raise ValueError("Unexpected native TRAIN score source")
    pdms = np.load(source_scores, mmap_mode="r", allow_pickle=False)[:, :, labels["cohorts"][key]["metric_names"].index("score")]
    train_rows = {}
    for item in records(root / "per-scene.jsonl"):
        idx = item["row"]
        if (item["token"], item["session"], item["pair_id"]) != (original["tokens"][idx], original["sessions"][idx], original["pair_id"][idx]):
            raise ValueError("Saved scene does not identify the registered TRAIN source")
        label = (item["method"], item["size"])
        row = train_rows.setdefault(idx, {})
        if label in row:
            raise ValueError("Repeated source method within a TRAIN scene")
        row[label] = item
    if len(train_rows) != summary["scenes"] or any((idx ^ 1) not in train_rows for idx in train_rows):
        raise ValueError("Source feasibility experiment must retain both TRAIN endpoints")
    low, high = physical_limits()
    seed = summary["selection_seed"]
    expected_proofs = {idx for idx, row in train_rows.items() if row["v1_all", 64]["certified"]}
    passed, failures, visited, checks = [], [], set(), []
    actor_phi = embed_actor(bank)
    for proof in records(proofs_path):
        idx = proof["row"]
        if idx in visited or idx not in train_rows or (proof["token"], proof["session"]) != (original["tokens"][idx], original["sessions"][idx]):
            raise ValueError("Certificate row identity is malformed")
        visited.add(idx)
        take = np.asarray(proof["order"])
        a, b = np.asarray(proof["preferred"]), np.asarray(proof["other"])
        weight = np.asarray(proof["weight"], dtype=np.float64)
        if (not np.array_equal(take, np.random.default_rng(seed + idx).permutation(64))
                or weight.ndim != 1 or not len(weight) or a.shape != weight.shape or b.shape != weight.shape
                or any(v.dtype.kind not in "iu" or (v < 0).any() or (v >= 64).any() for v in (a, b))
                or len(set(zip(a, b, strict=True))) != len(a) or not np.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0):
            raise ValueError(f"Invalid saved action or dual weight in TRAIN row {idx}")
        utilities = pdms[idx, take]
        gap = utilities[a] - utilities[b]
        if np.any(gap < THRESHOLD):
            raise ValueError(f"Saved preference fails the native threshold in TRAIN row {idx}")
        ids = original["candidate_ids"][idx, take]
        true_value = lower_bound(embed(bank[ids]), a, b, weight, (low, high))
        conservative = lower_bound(actor_phi[ids], a, b, weight, (low-ROUNDING_PAD, high+ROUNDING_PAD))
        row = {"row": idx, "token": proof["token"], "session": proof["session"], "edges_in_proof": len(a),
               "weight_sum": float(weight.sum()), "minimum_native_gap": float(gap.min()),
               "raw_lower_recomputed": true_value, "normalized_lower_recomputed": true_value / float(weight.sum()),
               "actor_float32_wide_box_lower": conservative, "difference_from_reported_lower": true_value - proof["dual_lower"]}
        if true_value > POSITIVE:
            passed.append(row)
        else:
            failures.append(row)
        checks.append(row)
    if visited != expected_proofs:
        raise ValueError("Saved certificate coverage differs from the reported certified set")
    controls = {"top1": [], "ideal": []}
    for idx, row in train_rows.items():
        taking = np.random.default_rng(seed + idx).permutation(64)
        points = embed(bank[original["candidate_ids"][idx, taking]])
        true_q = pdms[idx, taking]
        winner = int(true_q.argmax())
        top = known_point(points, true_q, points[winner], low, high, winner=winner)
        controls["top1"].append({**top, "row": idx, "size": 64, "source_edges_match": top["edges"] == row["top1", 64]["edges"],
                                 "positive_claim_in_source": row["top1", 64]["certified"], "winner_ties": int((true_q == true_q.max()).sum())})
        observed_gt = embed(original["gt"][idx])
        synthetic = -np.sum((points - observed_gt)**2, axis=-1)
        synthetic = (synthetic-synthetic.min()) / max(1e-10, np.ptp(synthetic))
        for size in (8, 16, 32, 64):
            control = known_point(points[:size], synthetic[:size], observed_gt, low, high)
            controls["ideal"].append({**control, "row": idx, "size": size, "source_edges_match": control["edges"] == row["ideal", size]["edges"],
                                      "positive_claim_in_source": row["ideal", size]["certified"]})
    controls_summary = {}
    for method, items in controls.items():
        inside = [x for x in items if x["in_box"]]
        invalid = [x for x in inside if x["positive_claim_in_source"] or (x["min_margin"] is not None and x["min_margin"] < -1e-10)]
        controls_summary[method] = {"controls": len(items), "feasible_points_in_box": len(inside), "out_of_box": len(items)-len(inside),
                                    "verified_edges_in_box": sum(sample["edges"] for sample in inside),
                                    "row_matches_for_edge_counts": sum(x["source_edges_match"] for x in items),
                                    "violations_inside_box": invalid,
                                    "minimum_margins": quantiles([sample["min_margin"] for sample in inside if sample["min_margin"] is not None])}
        if method == "top1":
            controls_summary[method]["tied_oracle_controls"] = sum(x["winner_ties"] > 1 for x in items)
    status = not failures and not any(v["violations_inside_box"] for v in controls_summary.values()) and all(
        v["controls"] == v["row_matches_for_edge_counts"] for v in controls_summary.values())
    output.mkdir(parents=True)
    with (output / "certificates.jsonl").open("x") as f:
        for row in checks:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    with (output / "controls.jsonl").open("x") as f:
        for name, rows in controls.items():
            for row in rows:
                f.write(json.dumps({"method": name, **row}, allow_nan=False) + "\n")
    write(output / "summary.json", {"status": "pass" if status else "failed", "split": "TRAIN", "scenes": len(train_rows),
          "pairs": len(train_rows)//2, "certificate_source": str(root), "num_saved_proofs": len(visited),
          "positive_certificates_recomputed": len(passed), "failure_rows": failures, "proof_threshold": POSITIVE, "q_gap_threshold": THRESHOLD,
          "recomputed_lower": quantiles([row["raw_lower_recomputed"] for row in checks]),
          "actor_float32_extra_box_padding": ROUNDING_PAD, "actor_float32_wide_box_still_positive": sum(row["actor_float32_wide_box_lower"] > POSITIVE for row in checks),
          "actor_float32_wide_box_lower": quantiles([row["actor_float32_wide_box_lower"] for row in checks]),
          "weight_sum": quantiles([row["weight_sum"] for row in checks]),
          "max_reported_bound_difference": max(abs(row["difference_from_reported_lower"]) for row in checks),
          "controls": controls_summary, "solver_called": False, "formal_box_speed_m_s": MAX_SPEED,
          "input_hashes": {str(path): digest(path) for path in (proofs_path, root / "per-scene.jsonl", root / "summary.json", bank_path, source_scores,
                                                                    MENU / "TRAIN.npz", LABELS / "complete.json")},
          "output_hashes": {name: digest(output / name) for name in ("certificates.jsonl", "controls.jsonl")},
          "elapsed_s": monotonic()-start})
    print(f"TRAIN scenes={len(train_rows)} saved proofs verified={len(passed)}/{len(visited)} status={'pass' if status else 'failed'}")
    return 0 if status else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CERTS)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(main(parser.parse_args()))
