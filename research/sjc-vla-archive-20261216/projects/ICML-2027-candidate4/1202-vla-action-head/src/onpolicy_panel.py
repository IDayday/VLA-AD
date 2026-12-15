"""Prepare, score and pack same-state TRAIN continuous-policy feedback."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from features_data import TASK
from onpolicy_geometry import AXIS_NAMES, PHYSICAL_UNIT, RADII, ROLES, FrozenCenter, design, options
import score_candidates as candidates
import score_navsim as native
from score_pack import digest, encode, read, write_bytes


CORPUS = TASK / "runtime/corpus-raw/TRAIN"
CHECKPOINTS = {name: TASK / "runs/raw-mechanism-v1" / name / "weights.pt" for name in ("reversal-s1", "ordinary-s2")}
SEED = 270685
SHAPE = (85813, 64, 1536)
SCORE_FIELDS = {"v1": "score", "v2": "score_no_ec"}


def local(path):
    path = Path(path).resolve()
    for folder in ("runtime", "records"):
        parent = TASK / folder
        if path.is_relative_to(parent) and path != parent and path.relative_to(parent).parts[0].startswith("onpolicy"):
            return path
    raise ValueError("Choose a task-local runtime/onpolicy* or records/onpolicy* output")


def read_json(path):
    return json.loads(read(path))


def save(path, **payload):
    with path.open("xb") as handle:
        np.savez(handle, **payload)


def finish(out, result):
    write_bytes(out / "complete.json", encode(result))


def token_hash(tokens):
    return hashlib.sha256("\n".join(map(str, tokens)).encode()).hexdigest()


def corpus():
    doc = read_json(CORPUS / "complete.json")
    data = {key: np.load(CORPUS / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            for key in ("token", "session", "log", "index", "z", "mask", "aux", "gt")}
    n, slots, width = SHAPE
    if (doc["split"], doc["is_full"], doc["rows"], doc["native_tokens"], doc["width"]) != ("TRAIN", True, n, slots, width):
        raise ValueError("Raw VLM corpus is not the registered complete TRAIN population")
    if (data["z"].shape, data["z"].dtype, data["mask"].shape, data["aux"].shape, data["gt"].shape) != (
            SHAPE, np.dtype("uint16"), (n, slots), (n, 24), (n, 8, 3)) or token_hash(data["token"]) != doc["token_sha256"]:
        raise ValueError("Broken frozen raw feature or token shapes")
    if len(set(data["token"])) != n or len(set(data["index"])) != n or not np.isfinite(data["aux"]).all() or not np.isfinite(data["gt"]).all():
        raise ValueError("Invalid TRAIN indexing or eligibility data")
    return data, doc


def stable_sample(data):
    aux, sessions, logs = (data[key] for key in ("aux", "session", "log"))
    rng = np.random.default_rng(SEED)
    command = np.argmax(aux[:, 12:16], axis=1)
    speed = np.digitize(aux[:, 16], [1., 3., 7., 12., 18.])
    turn = np.digitize(np.abs(-2*aux[:, 8]), [.025, .09, .22])
    if not np.all((aux[:, 12:16] == 0) | (aux[:, 12:16] == 1)) or not np.all(aux[:, 12:16].sum(axis=1) == 1):
        raise ValueError("Unexpected four-way navigation command")
    rows = defaultdict(lambda: defaultdict(list))
    session_for_log = {}
    for i, (log, session) in enumerate(zip(logs, sessions, strict=True)):
        existing = session_for_log.setdefault(log, session)
        if existing != session:
            raise ValueError("A source log is assigned to more than one recording session")
        rows[log][int(24*command[i]+4*speed[i]+turn[i])].append(i)

    queues = {}
    per_session = defaultdict(list)
    for log in sorted(rows):
        buckets = [deque(rng.permutation(rows[log][key]).tolist()) for key in sorted(rows[log])]
        active = deque(buckets[i] for i in rng.permutation(len(buckets)))
        queue = deque()
        while active:
            item = active.popleft()
            queue.append(item.popleft())
            if item:
                active.append(item)
        queues[log] = queue
        per_session[session_for_log[log]].append(log)

    session_ids = sorted(per_session)
    session_order = [session_ids[i] for i in rng.permutation(len(session_ids))]
    log_order = {session: deque(per_session[session][i] for i in rng.permutation(len(per_session[session]))) for session in session_order}
    # First cover every recording log. Beyond this prefix rotate through sessions and their nonempty logs.
    answer = [queues[log].popleft() for log in rng.permutation(sorted(queues))]
    remaining = deque(session_order)
    while remaining:
        session = remaining.popleft()
        keep = log_order[session]
        while keep and not queues[keep[0]]:
            keep.popleft()
        if not keep:
            continue
        log = keep.popleft()
        answer.append(queues[log].popleft())
        if queues[log]:
            keep.append(log)
        if keep:
            remaining.append(session)
    if len(answer) != len(aux) or len(set(answer)) != len(aux) or len(set(logs[answer[:len(rows)]])) != len(rows):
        raise ValueError("Frozen nested sampler lost source rows or log coverage")
    random_sessions = np.random.default_rng(SEED + 1).permutation(session_ids)
    holdout = random_sessions[:max(1, len(random_sessions)//10)]
    return np.asarray(answer), holdout, np.column_stack((command, speed, turn))


def source_refs():
    files = ("onpolicy_panel.py", "onpolicy_geometry.py", "direct_actor.py", "continuous.py", "continuous_policy.py", "score_candidates.py")
    return {name: digest(TASK / "src" / name) for name in files}


def prepare(args):
    start = monotonic()
    dest = local(args.output)
    if dest.exists():
        raise FileExistsError(dest)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Assign a PPU explicitly for --device cuda; the default CPU needs no GPU")
    torch.set_num_threads(args.threads)
    data, meta = corpus()
    order, holdout, strata = stable_sample(data)
    if not 0 <= args.start < len(order) or not 1 <= args.rows <= len(order)-args.start:
        raise ValueError("Requested TRAIN row range lies outside the frozen nested panel")
    rows = order[args.start:args.start+args.rows]
    opts = design()
    registry = CHECKPOINTS[args.head]
    actor = FrozenCenter(registry, args.device)
    menu_dig = hashlib.sha256()
    poses, aliases, details, offsets = [], [], defaultdict(list), [0]
    exact = 0
    max_error = 0.
    try:
        for i, row in enumerate(rows):
            fields = (data[name][row] for name in ("z", "mask", "aux", "gt"))
            z, mask, aux, expert = fields
            for part in (np.int64(row), z, mask, aux, expert):
                menu_dig.update(np.ascontiguousarray(part).tobytes())
            p, raw, error, identical = actor.one(z, mask, aux)
            uniq, mapping, result = options(p, raw, aux, expert, opts, actor.device)
            poses.append(uniq)
            aliases.append(mapping.astype(np.int64) + offsets[-1])
            offsets.append(offsets[-1] + len(uniq))
            for name, value in result.items():
                details[name].append(value)
            max_error = max(max_error, error)
            exact += identical
            if (i+1) % 512 == 0:
                print(f"TRAIN control menus ready {i+1}/{len(rows)}", flush=True)
    finally:
        actor.close()
    active = "transfer_only" if args.head == "ordinary-s2" else "primary_generator"
    session = data["session"][rows]
    role = np.where(np.isin(session, holdout), "TRAIN_VALID", "TRAIN_FIT")
    episode_identity = {"tokens": data["token"][rows], "sessions": session, "logs": data["log"][rows],
                        "index": data["index"][rows], "corpus_row": rows, "row_strata": strata[rows],
                        "sample_rank": np.arange(args.start, args.start+len(rows)), "split": role, "aux": data["aux"][rows]}
    if active == "transfer_only":
        episode_identity["split"] = np.full(len(rows), "TRAIN_TRANSFER", dtype="U14")
    temp = dest.with_name(f"onpolicy-temp-{uuid4().hex}")
    temp.mkdir(parents=True)
    capture = {**episode_identity, **opts, **{name: np.stack(vals) for name, vals in details.items()},
               "unique_poses": np.concatenate(poses), "offsets": np.asarray(offsets, dtype=np.int64),
               "candidate_map": np.asarray(aliases, dtype=np.int64)}
    save(temp / "menu.npz", **capture)
    meta_record = {"status": "prepared_train", "population": "TRAIN", "generator": args.head, "purpose": active,
          "checkpoint_sha256": digest(registry), "checkpoint": str(registry), "device": args.device, "torch": torch.__version__,
          "source_receipt_sha256": digest(CORPUS / "complete.json"), "corpus_token_sha256": meta["token_sha256"],
          "sample_input_rows_sha256": menu_dig.hexdigest(), "source_sha256": source_refs(),
          "official_binding_sha256": digest(native.BINDING), "seed": SEED, "first_sample_rank": args.start,
          "scenes": len(rows), "max_train_population": len(order), "full_log_coverage_prefix_length": len(set(data["log"])),
          "sampled_logs": len(set(episode_identity["logs"])), "sampled_sessions": len(set(session)), "scene_splits": dict(Counter(map(str, episode_identity["split"]))),
          "training_internal_holdout_sessions": holdout.tolist(), "axes": AXIS_NAMES, "roles": ROLES, "physical_unit": PHYSICAL_UNIT.tolist(),
          "radii": RADII.tolist(), "logical_candidates": len(opts["axis_id"]), "unique_candidates": offsets[-1],
          "deduplicated_slots": len(rows)*len(opts["axis_id"]) - offsets[-1], "center_exact_queries": int(exact),
          "center_max_error": max_error, "menu_sha256": digest(temp / "menu.npz"), "elapsed_s": monotonic()-start}
    finish(temp, meta_record)
    temp.rename(dest)
    print(f"TRAIN scenes={len(rows)} head={args.head} distinct poses={offsets[-1]} center_exact={exact}/{len(rows)}")


def menu(folder):
    root = local(folder).resolve(strict=True)
    plan = read_json(root / "complete.json")
    if (plan["status"] != "prepared_train" or plan["population"] != "TRAIN" or plan["menu_sha256"] != digest(root / "menu.npz")
            or plan["official_binding_sha256"] != digest(native.BINDING) or plan["source_sha256"]["score_candidates.py"] != digest(TASK / "src/score_candidates.py")):
        raise ValueError("The prepared TRAIN action menu or scorer source changed")
    with np.load(root / "menu.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return root, plan, arrays


def score(args):
    start = monotonic()
    source, plan, arrays = menu(args.input)
    out = local(args.output)
    if out.exists() or not 1 <= args.workers <= len(os.sched_getaffinity(0)) or args.verify_per_scene < 1:
        raise ValueError("Use a fresh output, valid CPU count and nonempty singleton verification")
    cases = native.load_cohort(native.BINDING.read_bytes(), "TRAIN")
    tokens, offsets, poses = (arrays[key] for key in ("tokens", "offsets", "unique_poses"))
    if len(set(tokens)) != plan["scenes"] or set(tokens) - cases.keys() or len(poses) != plan["unique_candidates"]:
        raise ValueError("Refuse non-TRAIN or mismatching unique candidate geometry")
    out.mkdir(parents=True)
    scorer = candidates.CandidateScorer(native.VERSION[args.protocol], out)
    candidates.engine = scorer
    values = np.empty((len(poses), len(scorer.names)), dtype=np.float64)
    details = []

    def jobs():
        for i, token in enumerate(tokens):
            if arrays["logs"][i] != cases[str(token)]["log_name"]:
                raise ValueError(f"TRAIN scoring cache log mismatch for {token}")
            yield str(token), cases[str(token)], poses[offsets[i]:offsets[i+1]], 64, args.verify_per_scene

    def collect(results):
        for i, (chunk, result) in enumerate(results):
            values[offsets[i]:offsets[i+1]] = chunk
            details.append(result)
            if (i+1) % 512 == 0:
                print(f"{args.protocol} TRAIN scored={i+1}/{len(tokens)}", flush=True)

    if args.workers == 1:
        collect(map(candidates.run_scene, jobs()))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            collect(pool.map(candidates.run_scene, jobs(), chunksize=1))
    save(out / "scores.npz", tokens=tokens, offsets=offsets, values=values)
    write_bytes(out / "per-scene.jsonl", b"".join(encode(item) for item in details))
    finish(out, {"status": "scored_train", "protocol": args.protocol, "population": "TRAIN", "scenes": len(details),
          "scored_candidates": len(poses), "metric_names": scorer.names,
          "verified": sum(r["verified"] for r in details), "verify_per_scene": args.verify_per_scene,
          "max_error_by_metric": {name: max(row["max_error_by_metric"][name] for row in details) for name in scorer.names},
          "source_menu_sha256": plan["menu_sha256"], "source_plan_sha256": digest(source / "complete.json"),
          "scores_sha256": digest(out / "scores.npz"), "per_scene_sha256": digest(out / "per-scene.jsonl"),
          "worker_seconds": {key: sum(row[key] for row in details) for key in ("cache_s", "batch_s", "singleton_s")},
          "elapsed_s": monotonic()-start})
    print(f"{args.protocol} TRAIN scored {len(poses)} distinct frozen trajectories")


def pack(args):
    source, plan, arrays = menu(args.input)
    out = local(args.output)
    if out.exists():
        raise FileExistsError(out)
    labels, proofs = [], {}
    for protocol, folder in (("v1", args.v1), ("v2", args.v2)):
        folder = local(folder).resolve(strict=True)
        info = read_json(folder / "complete.json")
        if (info["status"], info["protocol"], info["source_menu_sha256"], info["source_plan_sha256"], info["scores_sha256"]) != (
                "scored_train", protocol, plan["menu_sha256"], digest(source / "complete.json"), digest(folder / "scores.npz")):
            raise ValueError("TRAIN singleton feedback does not bind the frozen menu")
        with np.load(folder / "scores.npz", allow_pickle=False) as archive:
            if not np.array_equal(archive["tokens"], arrays["tokens"]) or not np.array_equal(archive["offsets"], arrays["offsets"]):
                raise ValueError("Official score identities changed")
            values = archive["values"]
        if values.shape != (plan["unique_candidates"], len(info["metric_names"])) or not np.isfinite(values).all() or max(info["max_error_by_metric"].values()) >= 1e-6:
            raise ValueError("Invalid official feedback or verification")
        localized = values[arrays["candidate_map"]]
        arrays[f"{protocol}_components"] = localized
        labels.append(localized[..., info["metric_names"].index(SCORE_FIELDS[protocol])])
        proofs[protocol] = {"receipt_sha256": digest(folder / "complete.json"), "metric_names": info["metric_names"],
                            "individual_verifications": info["verified"], "max_error_by_metric": info["max_error_by_metric"]}
    arrays["returns_by_protocol"] = np.stack(labels, axis=-1)
    arrays["returns"] = arrays["returns_by_protocol"].mean(axis=-1)
    arrays["control_available"] = np.isfinite(arrays["control"]).all(axis=(-2,-1))
    active = arrays["canonical"] & arrays["geometry_nontrivial"]
    arrays["nontrivial_axis_mask"] = active & (arrays["role"][None] == 1)
    arrays["nontrivial_heldout_mask"] = active & (arrays["role"][None] == 2)
    arrays["symmetric_effective"] = active[:, 1:-1].reshape(len(active), len(AXIS_NAMES), len(RADII), 2).all(axis=-1)
    pairs = arrays["returns"][:, 1:-1].reshape(len(active), len(AXIS_NAMES), len(RADII), 2)
    radii = arrays["realized_radius"][:, 1:-1].reshape(pairs.shape)
    arrays["axis_pair_delta"] = pairs[..., 1]-pairs[..., 0]
    denom = radii[..., 1]+radii[..., 0]
    arrays["axis_pair_slope"] = np.divide(arrays["axis_pair_delta"], denom, where=(denom > 1e-8) & arrays["symmetric_effective"],
                                           out=np.full_like(denom, np.nan))
    arrays["control_targets"] = arrays["control"] - arrays["control"][:, :1]
    # Shared information subset for ES, reward-weighted distillation and best-action distillation.
    arrays["same_information_train_mask"] = np.zeros_like(active)
    arrays["same_information_train_mask"][:, 0] = True
    paired = np.repeat(arrays["symmetric_effective"][:, :-1, :, None], 2, axis=-1).reshape(len(active), -1)
    arrays["same_information_train_mask"][:, 1:1+paired.shape[1]] = paired
    arrays["same_information_train_mask"] &= arrays["split"][:, None] == "TRAIN_FIT"
    out.mkdir(parents=True)
    save(out / "panel.npz", **arrays)
    trainable_counts = arrays["same_information_train_mask"].sum(axis=1)
    finish(out, {"status": "complete_train_feedback", "population": "TRAIN", "scenes": plan["scenes"], "generator": plan["generator"],
          "purpose": plan["purpose"], "sources_sha256": {"menu_plan": digest(source / "complete.json"), "menu": plan["menu_sha256"]},
          "proof": proofs, "panel_sha256": digest(out / "panel.npz"), "axes": AXIS_NAMES, "roles": ROLES,
          "valid_sign_pairs_by_axis_radius": arrays["symmetric_effective"].sum(axis=0).tolist(),
          "scene_splits": plan["scene_splits"], "scenes_with_noncenter_shared_training_probe": int((trainable_counts > 1).sum()),
          "deduplicated_slots": plan["deduplicated_slots"], "valid_combo_slots": int(arrays["nontrivial_heldout_mask"].sum()),
          "control_target": "eight pre-tanh [acceleration, curvature] pairs relative to center"})
    print(f"Resolved both official protocols for {plan['scenes']} TRAIN scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--rows", type=int, default=16384)
    prep.add_argument("--start", type=int, default=0)
    prep.add_argument("--head", choices=CHECKPOINTS, default="reversal-s1")
    prep.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    prep.add_argument("--threads", type=int, default=1)
    run = modes.add_parser("score")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--protocol", choices=SCORE_FIELDS, required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--verify-per-scene", type=int, default=3)
    finish_ = modes.add_parser("pack")
    finish_.add_argument("--input", type=Path, required=True)
    finish_.add_argument("--v1", type=Path, required=True)
    finish_.add_argument("--v2", type=Path, required=True)
    finish_.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    {"prepare": prepare, "score": score, "pack": pack}[arguments.mode](arguments)
