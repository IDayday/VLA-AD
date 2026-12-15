"""Seal TUNE static-menu covariates before opening either study arm's outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from direct_actor import coordinates
from features_data import TASK
from features_pack import sha
from level_loss import level_objective
from matched_data import command_keys, eligible_actions
from score_pack import PackedDriveSuprim, label_proxy
from score_v1_pack import ARCHIVE_HASH, METRICS as V1_METRICS


CONTRACT = TASK / "research/conditional-supervision-contract.md"
LOCK = TASK / "records/conditional-supervision-lock.json"
CONFIG = TASK / "config/level-confirm.json"
CLEAN = TASK / "manifests/score-clean-4096-512"
NATIVE = TASK / "results/clean-labels"
CORPUS = TASK / "runtime/corpus-raw/TUNE"
WARM = TASK / "runs/raw-mechanism-v1"
V1 = TASK / "results/dawam-v1-pack"
V2 = TASK / "results/drivesuprim-pack"
SEED = 270643
SMOKE_TOKENS = ("643a73b92f7a5925", "a8b62c1d94485b15", "32f751b029e1504d", "0415c41e6ee154ec")
OUTPUTS = {"native48": (512, 48), "native64": (512, 64), "public48": (17475, 48)}
FEATURE_NAMES = ("q_max", "q_mean", "q_range", "q_std", "q_zero_fraction", "q_top005_fraction",
                 "q_entropy_10bin", "q_distinct_levels", "speed_mps", "nav_left", "nav_straight", "nav_right",
                 "nav_stopped", "warm_nearest_top005_phi_mean")
SOURCE_CODE = ("conditional_supervision_features.py", "level_loss.py", "direct_actor.py", "matched_data.py",
               "score_pack.py", "score_v1_pack.py", "score_training_labels.py", "train_data.py")
META = ("token", "session", "log", "index", "frame", "aux", "label_row")


class InputAudit:
    def __init__(self, output):
        self.allowed = set()
        self.opened = set()
        self.hashes = {}
        self.output = output

    def allow(self, *paths):
        self.allowed.update(path.absolute() for path in paths)

    def install(self):
        def check(event, args):
            if event != "open" or not isinstance(args[0], (str, bytes)):
                return
            path = Path(args[0] if isinstance(args[0], str) else args[0].decode()).absolute()
            if not path.is_relative_to(TASK):
                return
            rel = path.relative_to(TASK)
            if path in self.allowed:
                if path.resolve() != path:
                    raise PermissionError(f"Blind TUNE source cannot redirect through a link: {rel}")
                self.opened.add(str(rel))
                return
            if rel.parts[0] == "src" and path.suffix in (".py", ".pyc"):
                return
            if path.parent.parent == self.output.parent and path.parent.name.startswith("." + self.output.name + "-"):
                return
            raise PermissionError(f"Blind TUNE exporter cannot open {rel}")

        sys.addaudithook(check)

    def bind(self, path, expected=None):
        self.allow(path)
        key = str(path.relative_to(TASK))
        digest = self.hashes.get(key)
        if digest is None:
            digest = sha(path)
            self.hashes[key] = digest
        if expected is not None and digest != expected:
            raise ValueError(f"Changed source: {path}")
        return digest

    def json(self, path):
        self.bind(path)
        return json.loads(path.read_bytes())


def open_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def read_corpus(audit):
    receipt = audit.json(CORPUS / "complete.json")
    if (receipt["split"], receipt["rows"], receipt["split_size"], receipt["is_full"]) != ("TUNE", 17475, 17475, True):
        raise ValueError("Expected the complete TUNE observation roster")
    paths = {k: CORPUS / f"{k}.npy" for k in META}
    for path in paths.values():
        audit.bind(path)
    corpus = {k: open_array(path) for k, path in paths.items()}
    tokens = corpus["token"]
    token_hash = hashlib.sha256("\n".join(map(str, tokens)).encode()).hexdigest()
    if token_hash != receipt["token_sha256"] or tokens.shape != (17475,) or len(np.unique(tokens)) != len(tokens):
        raise ValueError("TUNE observation token identity changed")
    if (corpus["aux"].shape != (17475, 24) or not np.isfinite(corpus["aux"]).all()
            or not np.array_equal(corpus["aux"][:, 12:16], corpus["aux"][:, 20:24])
            or not (corpus["aux"][:, 12:16].sum(axis=1) == 1).all()):
        raise ValueError("Unexpected current TUNE ego/command layout")
    if any(corpus[k].shape != (17475,) for k in META if k != "aux"):
        raise ValueError("Invalid TUNE observation metadata")
    if len(np.unique(corpus["session"])) != 32 or len(np.unique(corpus["index"])) != len(tokens):
        raise ValueError("Changed recording coverage")
    return corpus, receipt


def unique_object(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Repeated key in warm-start predictions")
    return data


def warm_forecasts(audit, corpus, receipt, rows):
    spec = audit.json(CONFIG)
    forecasts = []
    all_tokens = set(map(str, corpus["token"]))
    for seed in (1, 2, 3):
        name = f"reversal-s{seed}"
        root = WARM / name
        selected = [arm for arm in spec["trials"] if arm["name"] in
                    (f"rank-levels-s{seed}", f"hard-regression-s{seed}")]
        if len(selected) != 2 or any(arm["init"] != str((root / "weights.pt").relative_to(TASK)) for arm in selected):
            raise ValueError("The three matched warm initializations changed")
        warm = audit.json(root / "complete.json")
        if warm["status"] != "complete" or warm["config"]["name"] != name or warm["tune"] != receipt:
            raise ValueError(f"Changed warm-start receipt: {name}")
        audit.bind(root / "weights.pt")
        path = root / "TUNE-plans.json"
        audit.bind(path)
        plans = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
        if plans.keys() != all_tokens:
            raise ValueError(f"Missing or additional warm-start scene keys: {name}")
        poses = np.asarray([plans[str(t)] for t in corpus["token"][rows]], dtype=np.float32)
        if poses.shape != (len(rows), 8, 3) or not np.isfinite(poses).all():
            raise ValueError(f"Invalid warm-start plans: {name}")
        forecasts.append(poses)
    return np.stack(forecasts, axis=1)


def native_panel(audit, corpus, mode):
    setup = audit.json(CLEAN / "complete.json")
    labels = audit.json(NATIVE / "complete.json")
    if (labels["status"] != "complete" or labels["menu_plan_sha256"] != audit.hashes[str((CLEAN / "complete.json").relative_to(TASK))]
            or (setup["tune_scenes"], setup["tune_sessions"]) != (512, 32)):
        raise ValueError("Expected both scored native TUNE64 protocols")
    for name in ("TUNE.npz", "BANK.npz", *(part["name"] for part in setup["score_shards"]["TUNE"])):
        audit.bind(CLEAN / name, setup["files_sha256"][name])
    with np.load(CLEAN / "TUNE.npz", allow_pickle=False) as data:
        native = {k: data[k] for k in ("tokens", "sessions", "logs", "indices", "aux", "candidate_ids", "menu_origin")}
    with np.load(CLEAN / "BANK.npz", allow_pickle=False) as bank:
        if bank["poses"].shape != (256, 8, 3) or bank["interval"].item() != .5:
            raise ValueError("Unexpected native 256-action bank")
        poses = np.asarray(bank["poses"], dtype=np.float32)
    ids, origin = native["candidate_ids"], native["menu_origin"]
    expected = np.repeat([0, 1, 4], (32, 16, 16))
    if (ids.shape != (512, 64) or (ids < 0).any() or (ids >= len(poses)).any()
            or not (origin == expected).all() or len(set(native["tokens"])) != 512
            or len(np.unique(native["sessions"])) != 32):
        raise ValueError("Changed native menu identities or origin mix")
    check_ids(ids)
    covered = np.zeros(512, dtype=bool)
    for part in setup["score_shards"]["TUNE"]:
        rr = slice(part["row_start"], part["row_stop"])
        with np.load(CLEAN / part["name"], allow_pickle=False) as shard:
            if (covered[rr].any() or not np.array_equal(shard["tokens"], native["tokens"][rr])
                    or not np.array_equal(shard["candidate_ids"], ids[rr])):
                raise ValueError("Native score-shard action identity changed")
        covered[rr] = True
    if not covered.all():
        raise ValueError("Native score shards do not cover all TUNE menu rows")
    lookup = {str(t): i for i, t in enumerate(corpus["token"])}
    positions = np.array([lookup[str(t)] for t in native["tokens"]], dtype=np.int64)
    for a, b in (("sessions", "session"), ("logs", "log"), ("indices", "index"), ("aux", "aux")):
        if not np.array_equal(native[a], corpus[b][positions]):
            raise ValueError(f"Native and public observation identities differ: {a}")
    rows = np.array([list(native["tokens"]).index(t) for t in SMOKE_TOKENS]) if mode == "smoke" else np.arange(512)
    returns = []
    for version, scalar in (("v1", "score"), ("v2", "score_no_ec")):
        meta = labels["cohorts"][f"{version}-TUNE"]
        path = NATIVE / f"{version}-TUNE.npy"
        audit.bind(path, labels["files_sha256"][path.name])
        array = open_array(path)
        if (meta["scenes"], meta["candidates_per_scene"], meta["max_singleton_delta"]) != (512, 64, 0):
            raise ValueError("Native scores must be singleton equivalent")
        if array.shape != (512, 64, len(meta["metric_names"])):
            raise ValueError("Changed native score shape")
        returns.append(np.ascontiguousarray(array[rows, :, meta["metric_names"].index(scalar)]))
    original_slots = np.broadcast_to(np.arange(64, dtype=np.int16), (len(rows), 64)).copy()
    return rows, positions[rows], ids[rows], origin[rows], original_slots, poses, returns


def check_ids(ids):
    ordered = np.sort(ids, axis=1)
    if (ordered[:, :-1] == ordered[:, 1:]).any():
        raise ValueError("Repeated action ID in a static menu")


def public_menus(aux, tokens, poses):
    local = eligible_actions(aux, poses, 256)
    check_ids(local)
    global_order = np.random.Generator(np.random.PCG64(SEED)).permutation(len(poses))
    global_rank = np.argsort(global_order)
    ids = np.empty((len(tokens), 48), dtype=np.int32)
    slots = np.empty((len(tokens), 48), dtype=np.int16)
    origin = np.broadcast_to(np.repeat([0, 1], (32, 16)).astype(np.int8), ids.shape).copy()
    for row, token in enumerate(tokens):
        token_key = f"{SEED}:{token}".encode("ascii")
        token_seed = int.from_bytes(hashlib.sha256(token_key).digest()[:8], "big")
        local_rank = np.random.Generator(np.random.PCG64(token_seed)).permutation(256)[:32]
        first = local[row, local_rank]
        second = global_order[~np.isin(global_order, first, assume_unique=True)][:16]
        ids[row] = np.r_[first, second]
        slots[row] = np.r_[local_rank, global_rank[second]]
    check_ids(ids)
    return ids, origin, slots, global_order


def public_panel(audit, corpus, rows, mode, threads):
    assert set(corpus) == set(META)
    v2_receipt = audit.json(V2 / "complete.json")
    audit.bind(V2 / "protocol.json", v2_receipt["protocol_sha256"])
    token_sha = audit.bind(V2 / "tokens.npy", v2_receipt["tokens_sha256"])
    audit.bind(V2 / "vocab_10hz.npy")
    v2 = PackedDriveSuprim(V2)
    v1_receipt = audit.json(V1 / "complete.json")
    v1_token = V1 / "tokens.npy"
    audit.bind(v1_token, v1_receipt["files_sha256"]["tokens.npy"])
    if (v1_receipt["status"] != "complete" or v1_receipt["archive_sha256"] != ARCHIVE_HASH
            or tuple(v1_receipt["metric_names"]) != V1_METRICS or v1_receipt["v2_index_sha256"] != token_sha
            or v1_receipt["split_rows"] != v2.split_rows or v1_receipt["vocabulary_sha256"] != v2.protocol["vocabulary_sha256"]):
        raise ValueError("The published score inputs do not use one TUNE roster and vocabulary")
    v1_tokens = open_array(v1_token)
    offset = v2.split_rows["TRAIN"]
    label_rows = corpus["label_row"]
    if (not np.array_equal(np.sort(label_rows), np.arange(17475))
            or not np.array_equal(v1_tokens[offset:], v2.tokens[offset:])
            or not np.array_equal(v2.tokens[offset + label_rows], corpus["token"])):
        raise ValueError("Exact public-label token join has missing rows")
    poses = np.ascontiguousarray(v2.poses_2hz, dtype=np.float32)
    if poses.shape != (8192, 8, 3) or not np.isfinite(poses).all():
        raise ValueError("Unexpected public 8192-action bank")
    ids, origins, slots, global_order = public_menus(corpus["aux"][rows], corpus["token"][rows], poses)
    label_rows = label_rows[rows]
    block_ids = label_rows // v2.block_size
    v1_path = V1 / "TUNE.npy"
    audit.allow(v1_path)
    to_verify = {}
    for block in np.unique(block_ids):
        name = f"TUNE.{block:06d}"
        to_verify[V2 / "blocks" / f"{name}.npy"] = v2.block_receipts[name]["data_sha256"]
    if mode == "full":
        to_verify[v1_path] = v1_receipt["files_sha256"]["TUNE.npy"]
    audit.allow(*to_verify)
    with ThreadPoolExecutor(max_workers=min(4, threads)) as pool:
        list(pool.map(lambda item: audit.bind(*item), to_verify.items()))
    raw_v1 = open_array(v1_path)
    if raw_v1.shape != (17475, 8192, len(V1_METRICS)) or raw_v1.dtype != np.float16:
        raise ValueError("Unexpected public v1 label shape")
    return1 = np.empty(ids.shape, dtype=np.float32)
    return2 = np.empty_like(return1)
    components1 = np.empty(ids.shape, dtype=np.float16)
    components2 = np.empty((*ids.shape, len(v2.metric_names)), dtype=np.float16)
    for block in np.unique(block_ids):
        select = np.flatnonzero(block_ids == block)
        source_rows = label_rows[select]
        labels = v2._block("TUNE", int(block))
        components1[select] = raw_v1[source_rows[:, None], ids[select], V1_METRICS.index("score")]
        components2[select] = labels[(source_rows % v2.block_size)[:, None], ids[select]]
    return1[:] = components1.astype(np.float32)
    return2[:] = label_proxy(components2)
    proof = dict(v1_source_declared_sha256=v1_receipt["files_sha256"]["TUNE.npy"],
                 v1_source_full_sha256_verified=mode == "full",
                 v1_selected_scalar_fp16_sha256=hashlib.sha256(components1.tobytes()).hexdigest(),
                 v2_selected_components_fp16_sha256=hashlib.sha256(components2.tobytes()).hexdigest(),
                 v2_verified_tune_blocks=len(to_verify) - int(mode == "full"),
                 public_global_order_sha256=hashlib.sha256(global_order.astype("<i4").tobytes()).hexdigest())
    return ids, origins, slots, poses, (return1, return2), proof


def hard_losses(bank, q):
    """All physical menu centers, using the same float32 16-edge rule as level_objective."""
    k = q.shape[1]
    i, j = torch.triu_indices(k, k, offset=1)
    delta = q[:, i] - q[:, j]
    geom = (bank[:, i] - bank[:, j]).norm(dim=-1).clamp_min(.03)
    chosen = (delta.abs() / (geom + .22)).topk(16, dim=1).indices
    left, right, delta = i[chosen], j[chosen], delta.gather(1, chosen)
    distances = .5 * (bank[:, :, None] - bank[:, None, :]).square().sum(-1)
    indices = lambda tensor: tensor[:, None, :].expand(-1, k, -1)
    signed = (distances.gather(2, indices(left)) - distances.gather(2, indices(right))) / geom.gather(1, chosen)[:, None]
    delta = indices(delta)
    l1 = F.smooth_l1_loss(-signed, .75 * delta, beta=.25, reduction="none")
    bce = F.binary_cross_entropy_with_logits(-signed / (.75 * .15), (delta / .15).sigmoid(), reduction="none")
    return (l1 + .25 * bce).mean(dim=-1), torch.stack((left, right), dim=-1)


def closest_warm(bank, warm, high):
    distance = (coordinates(warm)[:, :, None] - bank[:, None]).norm(dim=-1)
    return distance.masked_fill(~high[:, None], torch.inf).amin(dim=2)


def distributions(q, high):
    bins = np.minimum((q * 10).astype(np.int32), 9)
    hist = np.stack([(bins == i).mean(axis=1) for i in range(10)], axis=1)
    entropy = -(hist * np.log(hist, out=np.zeros_like(hist), where=hist > 0)).sum(axis=1)
    ordered = np.sort(q, axis=1)
    levels = 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(axis=1)
    return (q.max(axis=1), q.mean(axis=1), np.ptp(q, axis=1), q.std(axis=1),
            (q == 0).mean(axis=1), high.mean(axis=1), entropy, levels)


def reference_check(tokens, poses, q, losses):
    indices = [list(tokens).index(t) for t in SMOKE_TOKENS]
    worst = 0.0
    examples = 0
    for row in indices:
        actions = torch.from_numpy(poses[row])
        scores = torch.from_numpy(q[row].astype(np.float32))
        reference = torch.stack([level_objective(center[None], actions[None], scores[None], "hard_regression")[0]
                                 for center in actions])
        difference = abs(reference.numpy() - losses[row])
        worst = max(worst, float(difference.max()))
        examples += len(actions)
    if worst > 2e-6:
        raise ArithmeticError(f"Batched hard-regression loss diverged from level_objective: {worst}")
    return dict(tokens=list(SMOKE_TOKENS), reference_centers=examples, max_abs_delta=worst)


def build_panel(corpus, rows, warm, poses, ids, origins, slots, returns, source_rows, batch):
    r1, r2 = returns
    q = (r1 + r2) * .5
    if q.shape != ids.shape or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("The static-menu returns must be finite and on the 0–1 scale")
    candidate_poses = poses[ids]
    high = q >= q.max(axis=1, keepdims=True) - .05
    losses = np.empty(ids.shape, dtype=np.float32)
    hard_pairs = np.empty((len(rows), 16, 2), dtype=np.int16)
    warm_dist = np.empty((len(rows), 3), dtype=np.float32)
    for first in range(0, len(rows), batch):
        rr = slice(first, first + batch)
        bank = coordinates(torch.from_numpy(candidate_poses[rr]))
        loss, selected = hard_losses(bank, torch.from_numpy(q[rr].astype(np.float32)))
        losses[rr], hard_pairs[rr] = loss.numpy(), selected.numpy()
        warm_dist[rr] = closest_warm(bank, torch.from_numpy(warm[rr]), torch.from_numpy(high[rr])).numpy()
    loss_delta = losses.astype(np.float64) - losses.min(axis=1, keepdims=True)
    minimizers = loss_delta <= 1.e-5
    C = q.max(axis=1) - np.where(minimizers, q, -np.inf).max(axis=1)
    g = C > .05
    aux = corpus["aux"][rows]
    speed = np.linalg.norm(aux[:, 16:18].astype(np.float64), axis=1)
    command = aux[:, 12:16].astype(np.uint8)
    X = np.column_stack((*distributions(q, high), speed, command, warm_dist.mean(axis=1))).astype(np.float64)
    tokens = corpus["token"][rows]
    if not np.isfinite(X).all() or not np.isfinite(C).all() or not np.isfinite(candidate_poses).all():
        raise ValueError("Nonfinite blinded features")
    proof = reference_check(tokens, candidate_poses, q, losses)
    data = dict(tokens=tokens, sessions=corpus["session"][rows], C=C, g=g, X=X, feature_names=np.asarray(FEATURE_NAMES),
                candidate_ids=ids, menu_origin=origins, candidate_source_slots=slots, candidate_poses=candidate_poses,
                returns_v1=r1, returns_v2=r2, q=q, hard_regression_losses=losses, hard_pair_positions=hard_pairs,
                near_min_loss_mask=minimizers, qualified_return_mask=high, warm_phi_distance=warm_dist,
                speed_mps=speed, command=command, command_key=command_keys(aux), aux=aux,
                corpus_rows=rows, source_rows=source_rows, source_indices=corpus["index"][rows],
                frames=corpus["frame"][rows], logs=corpus["log"][rows])
    return data, proof


def write_panel(staging, name, data, proof, mode):
    n, k = OUTPUTS[name]
    if mode == "smoke":
        n = 4
    tokens, sessions = data["tokens"], data["sessions"]
    if (len(tokens), len(np.unique(tokens)), data["candidate_ids"].shape, data["X"].shape) != (n, n, (n, k), (n, len(FEATURE_NAMES))):
        raise ValueError(f"Missing or duplicate rows for {name}")
    path = staging / f"{name}.npz"
    np.savez(path, **data)
    origins, counts = np.unique(data["menu_origin"], return_counts=True)
    return dict(file=path.name, sha256=sha(path), rows=n, candidates=k, sessions=len(np.unique(sessions)),
                candidate_origin_counts={str(int(key)): int(count) for key, count in zip(origins, counts, strict=True)},
                token_roster_sha256=hashlib.sha256("\n".join(map(str, tokens)).encode()).hexdigest(),
                level_objective_parity=proof)


@torch.inference_mode()
def run(args):
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    out = TASK / "runtime" / ("conditional-supervision-features-smoke" if args.mode == "smoke"
                              else "conditional-supervision-features")
    if out.exists():
        raise FileExistsError(out)
    audit = InputAudit(out)
    audit.install()
    lock = audit.json(LOCK)
    if lock["status"] != "frozen_before_conditional_outcomes" or lock["outcome_sources_opened_for_joint_analysis"]:
        raise ValueError("Expected the blind conditional-supervision contract lock")
    contract_hash = audit.bind(CONTRACT, lock["contract_sha256"])
    for name in SOURCE_CODE:
        audit.bind(TASK / "src" / name)
    corpus, corpus_receipt = read_corpus(audit)
    native_rows, native_idx, native_ids, native_orig, native_slots, clean_poses, native_returns = native_panel(audit, corpus, args.mode)
    needed = native_idx if args.mode == "smoke" else np.arange(len(corpus["token"]))
    public_rows = np.sort(needed)
    forecasts = warm_forecasts(audit, corpus, corpus_receipt, public_rows)
    forecast_index = {int(row): i for i, row in enumerate(public_rows)}
    native_warm = forecasts[[forecast_index[int(row)] for row in native_idx]]
    panels = {}
    timings = {}
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as folder:
        staging = Path(folder)
        for name, k in (("native48", 48), ("native64", 64)):
            tick = time.perf_counter()
            data, proof = build_panel(corpus, native_idx, native_warm, clean_poses,
                                      native_ids[:, :k], native_orig[:, :k], native_slots[:, :k],
                                      tuple(q[:, :k] for q in native_returns), native_rows, args.batch_size)
            panels[name] = write_panel(staging, name, data, proof, args.mode)
            timings[name] = time.perf_counter() - tick
        tick = time.perf_counter()
        ids, origins, slots, poses, returns, public_proof = public_panel(audit, corpus, public_rows, args.mode, args.threads)
        data, proof = build_panel(corpus, public_rows, forecasts, poses, ids, origins, slots, returns,
                                  corpus["label_row"][public_rows], args.batch_size)
        panels["public48"] = write_panel(staging, "public48", data, proof, args.mode)
        timings["public48"] = time.perf_counter() - tick
        if set(panels) != set(OUTPUTS) or not set(corpus["token"][native_idx]).issubset(data["tokens"]):
            raise ValueError("Three complete panels with the native/public token intersection are required")
        seal = dict(status="sealed", split="TUNE", mode=args.mode, contract_sha256=contract_hash,
                    sources_sha256=audit.hashes, panels=panels, feature_names=FEATURE_NAMES,
                    public_recipe=dict(global_seed=SEED, token_seed="SHA256 ASCII seed:token prefix8 big-endian",
                                       prng="NumPy PCG64", local_pool=256, local_slots=32, global_slots=16, **public_proof),
                    audit=dict(level_confirm_outcome_predictions_opened=False, level_confirm_outcome_scores_opened=False,
                               test_inputs_opened=False, expert_gt_opened=False,
                               input_open_whitelist_enforced=True, opened_input_paths=sorted(audit.opened)),
                    elapsed_s=time.perf_counter() - start, panel_seconds=timings,
                    threads=args.threads, batch_size=args.batch_size, torch=str(torch.__version__), numpy=np.__version__)
        (staging / "SEALED.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
        staging.rename(out)
    print(json.dumps({"out": str(out), "panels": panels, "elapsed_s": seal["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", required=True, choices=("smoke", "full"))
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--batch-size", type=int, default=64)
    options = cli.parse_args()
    if not 1 <= options.threads <= 32 or not 1 <= options.batch_size <= 128:
        cli.error("threads must be 1–32 and batch size 1–128")
    run(options)
