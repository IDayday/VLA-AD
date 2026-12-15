"""Fit a NAVTRAIN-only expert codebook and freeze policy-visible candidate sets."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "src/native"))
import score


ROOT = TASK / "cache/clean_bank"
EVIDENCE = TASK / "evidence/clean_bank"
DATA = score.V2 / "resources/DATA.json"
TRAIN_FEATURES = TASK / "cache/vlm-full-v1/TRAIN"
DEV_PANEL = TASK / "evidence/native/tune-panels/dev.json"
SEED = 20261202
K = 64
CLUSTERS = 1024
INTERVAL = 0.5


def hash_key(text, seed=SEED):
    return score.sha256(f"{seed}:{text}".encode()).digest()


def save_npz(path, **arrays):
    buf = BytesIO()
    np.savez(buf, **arrays)
    score.atomic(path, buf.getvalue())


def load_inputs():
    data = score.read(DATA)
    train = [data["rows"][i] for i in data["indices"]["TRAIN"]]
    tune = {data["rows"][i]["token"]: data["rows"][i] for i in data["indices"]["TUNE"]}
    if len(train) != score.COUNTS["TRAIN"] or len(tune) != score.COUNTS["TUNE"]:
        raise ValueError("Unexpected source population")
    if {r["session"] for r in train} & {r["session"] for r in tune.values()}:
        raise ValueError("TUNE source sessions overlap TRAIN")
    panel = score.read(DEV_PANEL)
    if panel["source_sha256"] != score.digest(DATA) or panel["split"] != "TUNE":
        raise ValueError("Unexpected TUNE development manifest")
    return train, [tune[t] for t in panel["tokens"]]


def experts(train):
    index_path = TRAIN_FEATURES / "INDEX.json"
    index = score.read(index_path)
    target_manifest = TASK / "cache/vlm-manifests/TRAIN.json"
    if (index["status"] != "PASS" or index["identity"]["split"] != "TRAIN" or index["identity"]["limit"] is not None
            or index["identity"]["manifest_sha256"] != score.digest(target_manifest)):
        raise ValueError("Require the complete frozen TRAIN expert label export")
    locations = {row["token"]: i for i, row in enumerate(train)}
    shards = defaultdict(list)
    for row in index["rows"]:
        i = locations[row["token"]]
        if row["log_id"] != train[i]["log_name"] or row["split"] != "TRAIN":
            raise ValueError(f"Training label row identity mismatch for {row['token']}")
        shards[row["shard"]].append((i, row["offset"]))
    if len(index["rows"]) != len(train) or len({row["token"] for row in index["rows"]}) != len(train):
        raise ValueError("Incomplete or non-unique expert coverage")
    expert = np.empty((len(train), 8, 3), dtype=np.float32)
    state = np.empty((len(train), 6), dtype=np.float32)
    checksums = {}

    def chunk(item):
        folder, mappings = item
        directory = TRAIN_FEATURES / folder
        label_file = directory / "labels.npy"
        aux_file = directory / "aux.npy"
        label, aux = [score.retry(path.read_bytes) for path in (label_file, aux_file)]
        incoming, offsets = zip(*mappings, strict=True)
        x = np.load(BytesIO(label), allow_pickle=False)
        a = np.load(BytesIO(aux), allow_pickle=False)
        if x.shape != (len(a), 8, 3) or a.ndim != 2 or a.shape[1] != 24:
            raise ValueError(f"Unexpected TRAIN label shape at {folder}")
        return incoming, x[list(offsets)], a[list(offsets)][:, [16, 18, 12, 13, 14, 15]], (folder, score.sha256(label).hexdigest(), score.sha256(aux).hexdigest())

    with ThreadPoolExecutor(max_workers=8) as pool:
        for indices, poses, causal, binding in pool.map(chunk, shards.items()):
            expert[list(indices)] = poses
            state[list(indices)] = causal
            checksums[binding[0]] = binding[1:]
    if not np.isfinite(expert).all() or not np.isfinite(state).all():
        raise ValueError("Non-finite physical TRAIN expert or state")
    return expert, state, checksums, score.digest(index_path)


def fit(expert, states, train):
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits

    # Use an explicit metric in physical units, treating heading periodically.
    features = np.stack((expert[..., 0], expert[..., 1], 3 * np.sin(expert[..., 2]),
                         3 * (np.cos(expert[..., 2]) - 1)), axis=-1).reshape(len(expert), -1)
    choice = MiniBatchKMeans(n_clusters=CLUSTERS, random_state=SEED, n_init=3, batch_size=2048, max_iter=100)
    with threadpool_limits(limits=2):
        assigned = choice.fit_predict(features)
    distance = np.square(features - choice.cluster_centers_[assigned]).sum(axis=-1)
    bins = defaultdict(list)
    for i, category in enumerate(assigned):
        bins[int(category)].append(i)
    if len(bins) != CLUSTERS:
        raise ValueError(f"Expected nonempty {CLUSTERS} TRAIN clusters, obtained {len(bins)}")
    indices = [min(bins[i], key=lambda j: (float(distance[j]), train[j]["token"])) for i in range(CLUSTERS)]
    result = expert[indices]
    if len(np.unique(result.reshape(CLUSTERS, -1), axis=0)) != CLUSTERS:
        raise ValueError("Duplicated physical representative")
    error = np.linalg.norm(expert[..., :2] - result[assigned, ..., :2], axis=-1).mean(axis=-1)
    return result, states[indices], indices, np.bincount(assigned, minlength=CLUSTERS), error


def tune_state(tune):
    by_log = defaultdict(list)
    for i, row in enumerate(tune):
        by_log[row["raw_path"]].append((i, row))
    states = np.empty((len(tune), 6), dtype=np.float32)

    def read_log(pair):
        path, rows = pair
        with Path(path).open("rb") as stream:
            frames = score.MetricCacheUnpickler(stream).load()
        result = []
        for i, row in rows:
            frame = frames[row["frame_index"]]
            if frame["token"] != row["token"]:
                raise ValueError("TUNE observed state anchor mismatch")
            dynamic = frame["ego_dynamic_state"]
            result.append((i, [dynamic[0], dynamic[2], *frame["driving_command"]]))
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(read_log, by_log.items()):
            for i, state in rows:
                states[i] = state
    return states


def select_candidates(token, observed, medoid_states):
    if not np.isfinite(observed).all() or observed.shape != (6,):
        raise ValueError(f"Invalid observed state for {token}")
    delta = (medoid_states[:, :2] - observed[:2]) / np.array([2.0, 1.5])
    mismatch = np.abs(medoid_states[:, 2:] - observed[2:]).sum(axis=1)
    rank = np.argsort(np.square(delta).sum(axis=1) + 2.0 * mismatch, kind="stable")
    rng = np.random.default_rng(int.from_bytes(hash_key(token)[:8], "little"))
    explore = rng.choice(rank[40:], K - 40, replace=False)
    return np.concatenate((rank[:40], explore)).astype(np.int16)


def stratified(rows, count):
    by_session = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)
    sessions = sorted(by_session, key=hash_key)
    for data in by_session.values():
        data.sort(key=lambda r: hash_key(r["token"]))
    return [by_session[s][i] for i in range(max(map(len, by_session.values())))
            for s in sessions if i < len(by_session[s])][:count]


def main():
    start = monotonic()
    ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    train, tune = load_inputs()
    expert, state, checksums, index_sha = experts(train)
    poses, medoid_states, medoids, counts, error = fit(expert, state, train)
    bank = ROOT / "BANK.npz"
    save_npz(bank, poses=poses, observed_state=medoid_states,
             expert_token=[train[i]["token"] for i in medoids], cluster_count=counts, interval=np.array(INTERVAL))
    state_arrays = {"TRAIN": (train, state), "TUNE": (tune, tune_state(tune))}
    for label, (rows, states) in state_arrays.items():
        tokens = [r["token"] for r in rows]
        ids = np.stack([select_candidates(t, x, medoid_states) for t, x in zip(tokens, states, strict=True)])
        save_npz(ROOT / f"{label}-candidates.npz", token=tokens, session=[r["session"] for r in rows],
                 log_name=[r["log_name"] for r in rows], candidate_ids=ids, observed_state=states)
    initial = {"TRAIN-pilot": [r["token"] for r in stratified(train, 20)],
               "TRAIN-4k": [r["token"] for r in stratified(train, 4000)],
               "TUNE-dev": [r["token"] for r in tune]}
    for label, tokens in initial.items():
        score.dump(ROOT / f"{label}.json", {"split": label.split("-")[0], "seed": SEED, "tokens": tokens})
    score.dump(EVIDENCE / "expert-source-shards.json", {"files": checksums, "training_index_sha256": index_sha})
    receipt = {"fit_scenes": len(train), "fit_sessions": len({r["session"] for r in train}), "seed": SEED,
               "bank_sha256": score.digest(bank), "manifest_sha256": score.digest(DATA), "dev_panel_sha256": score.digest(DEV_PANEL),
               "bank_size": CLUSTERS, "candidate_count": K, "interval": INTERVAL,
               "membership_sizes": {label: len(rows) for label, rows in initial.items()},
               "candidate_files": {label: score.digest(ROOT / f"{label}-candidates.npz") for label in state_arrays},
               "fit_assigned_medoid_xy_ADE_m": dict(zip(("p50", "p95", "p99"), np.quantile(error, [.5, .95, .99]).tolist())),
               "source_code_sha256": score.digest(Path(__file__)), "elapsed_seconds": monotonic() - start}
    score.dump(EVIDENCE / "BANK.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
